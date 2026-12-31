"""
combo_corridor.py — Combination Corridor: a SCALABLE-MEMORY POMDP where the optimal
controller needs a k-bit register (not just 1 bit).  Generalises Heaven-Hell from 1 hidden bit to k.

State  s=(x, b):  position x∈[-1,1] (OBSERVED), hidden pattern b∈{-1,+1}^k fixed for
the episode.  Action a∈[-A_MAX,A_MAX];  single-integrator plant  x' = clip(x+a).

There are k signposts at fixed, well-separated locations c_1<...<c_k along the
corridor.  The observation carries ONE beacon channel that shows the i-th bit only
while the agent is near c_i:
    o = (x,  Σ_i b_i·exp(-(x-c_i)²/2·BW²))  + N(0,σ² I).
So sweeping left→right the agent reads b_1, b_2, …, b_k IN SEQUENCE and must
REMEMBER all of them: the reward is a bump at a target g(b) that depends on the
whole pattern (a distinct location per pattern),
    g(b) = 0.8 · Σ_i w_i b_i / Σ_i w_i ,   w_i = 2^{-i}  (injective in b).
The agent can only reach g(b) after it has read every bit, so the optimal memory is
the full k-bit register ⇒ the distilled FSC has O(2^k) STRUCTURED states.

Scales memory by k (default 2).  Lipschitz: single-integrator ⇒ L_P=1 (γ·L_P<1);
constant σ ⇒ finite L_O (k smooth Gaussians); smooth reward ⇒ finite L_R.
"""
import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# Memory-size knob (set COMBO_BITS before import): number of signposts / memory bits.
N_BITS = int(os.environ.get("COMBO_BITS", "2"))
A_MAX  = 0.20
SIGMA  = 0.06
BW     = 0.13         # signpost width: bits legible only near their own location
ELL    = 0.22         # reward-bump width at the target g(b)
GAMMA  = 0.97
H      = 100


def signpost_locs(k):
    return np.linspace(-0.6, 0.6, k)


def bit_weights(k):
    return np.array([2.0 ** (-i) for i in range(k)])


def target(pattern):
    """g(b): a distinct target location per k-bit pattern (injective)."""
    b = np.asarray(pattern, float); w = bit_weights(len(b))
    return 0.8 * float(np.dot(w, b) / w.sum())


def beacon(x, pattern):
    c = signpost_locs(len(pattern)); b = np.asarray(pattern, float)
    return float(np.dot(b, np.exp(-((x - c) ** 2) / (2 * BW ** 2))))


def reward(x, pattern):
    g = target(pattern)
    return float(np.exp(-((x - g) ** 2) / (2 * ELL ** 2)))


def step_dynamics(x, a):
    a = float(np.clip(a, -A_MAX, A_MAX))
    return float(np.clip(x + a, -1.0, 1.0))


class ComboCorridorEnv(gym.Env):
    """k-bit combination corridor; position observed, k-bit pattern hidden & read in
    sequence from the beacon channel."""
    def __init__(self, max_steps=H, sigma=SIGMA, n_bits=N_BITS):
        super().__init__()
        self.max_steps = max_steps; self.sigma = sigma; self.k = n_bits
        self.action_space = spaces.Box(-A_MAX, A_MAX, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-3.0, 3.0, shape=(2,), dtype=np.float32)
        self._rng = np.random.default_rng()

    def _obs(self):
        x, b = self._s
        mu = np.array([x, beacon(x, b)], dtype=np.float32)
        return mu + self._rng.normal(0, self.sigma, size=2).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        x = float(self._rng.uniform(-1.0, -0.8))     # start at the left → sweep right
        b = tuple(self._rng.choice([-1.0, 1.0], size=self.k))
        self._s = (x, b); self._t = 0
        return self._obs(), {"true_state": (x, b)}

    def step(self, action):
        a = float(np.asarray(action, float).flatten()[0])
        x, b = self._s
        x = step_dynamics(x, a)
        self._s = (x, b); self._t += 1
        r = reward(x, b); trunc = self._t >= self.max_steps
        return self._obs(), r, False, trunc, {"true_state": (x, b)}


def evaluate_random(n=200, gamma=GAMMA, max_steps=H, seed=1, n_bits=N_BITS):
    env = ComboCorridorEnv(max_steps=max_steps, n_bits=n_bits)
    rng = np.random.default_rng(seed); R = []
    for _ in range(n):
        env.reset(seed=int(rng.integers(0, 1_000_000))); g, d = 0.0, 1.0
        for _ in range(max_steps):
            _, r, term, trunc, _ = env.step(env.action_space.sample()); g += d * r; d *= gamma
            if term or trunc: break
        R.append(g)
    return float(np.mean(R)), float(np.std(R))


if __name__ == "__main__":
    import argparse, os
    from stable_baselines3.common.vec_env import DummyVecEnv
    from sb3_contrib import RecurrentPPO
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    p.add_argument("--timesteps", type=int, default=600_000)
    p.add_argument("--bits", type=int, default=N_BITS)
    p.add_argument("--model", default=None)
    p.add_argument("--seed", type=int, default=0, help="teacher seed (model saved as ..._s<seed>)")
    args = p.parse_args()
    model = args.model or f"rppo_combo_corridor_k{args.bits}_s{args.seed}"
    mk = lambda: ComboCorridorEnv(n_bits=args.bits)
    if args.train or not os.path.exists(model + ".zip"):
        vec = DummyVecEnv([mk] * 8)
        m = RecurrentPPO("MlpLstmPolicy", vec, verbose=0, seed=args.seed, gamma=GAMMA, n_steps=1024,
                         batch_size=256, n_epochs=10, ent_coef=0.01, learning_rate=3e-4,
                         device="cpu", policy_kwargs=dict(lstm_hidden_size=64, n_lstm_layers=1))
        m.learn(total_timesteps=args.timesteps); m.save(model)
        print(f"trained -> {model}.zip")
    m = RecurrentPPO.load(model, device="cpu")
    env = mk(); rng = np.random.default_rng(0); R = []; hit = 0
    for _ in range(200):
        obs, _ = env.reset(seed=int(rng.integers(0, 1e6))); lstm = None; es = True; g = 0.0; d = 1.0
        for _ in range(H):
            a, lstm = m.predict(obs.reshape(1, -1), state=lstm, episode_start=np.array([es]),
                                deterministic=True); es = False
            obs, r, term, trunc, _ = env.step(a); g += d * r; d *= GAMMA
            if term or trunc: break
        x, b = env._s
        hit += abs(x - target(b)) < 0.15
        R.append(g)
    rr, rs = evaluate_random(n_bits=args.bits)
    print(f"teacher(k={args.bits}): return={np.mean(R):.3f} ± {np.std(R):.3f}  "
          f"on-target={100*hit/200:.0f}%  (random {rr:.3f} ± {rs:.3f})")
