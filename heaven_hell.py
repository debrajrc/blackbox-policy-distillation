"""
heaven_hell.py — continuous Heaven-Hell / T-maze, the canonical 1-bit memory POMDP
(Bakker 2001; Wierstra et al. 2007), POMDP-ified with continuous state/obs/action.

State  s=(x, m):  position x∈[-1,1] (OBSERVED), hidden bit m∈{-1,+1} = which end is
"heaven".  Action a∈[-A_MAX, A_MAX];  single-integrator plant  x' = clip(x+a).

Observation  o = (x, beacon) + N(0, σ² I),  beacon = m·exp(-x²/2·BW²)  — the sign of
the hidden bit is only legible near the centre (|x|≲BW); away from the centre the
beacon vanishes and the agent must RELY ON MEMORY.  Optional n_distractor extra pure-
noise dims make the observation high-dimensional without changing the task.

Reward  r = exp(-(x-m)²/2·ELL²)  — a bounded bump at the heaven end x=m.

Why it is the "big black-box → tiny FSC" showcase:
  * The optimal memory is exactly ONE BIT for every horizon/obs-dim, so a 2–3 state
    FSC with a threshold-on-x action map suffices; nothing continuous must
    be integrated ⇒ no partition fragmentation.
  * The RNN problem scales arbitrarily: shrink A_MAX / grow H (longer corridor, harder
    credit assignment) and/or grow n_distractor (bigger observation) — |Q| stays 2.
  * Lipschitz: single-integrator ⇒ L_P=1 (γ·L_P=γ<1, non-vacuous ε); constant σ ⇒
    finite L_O; smooth Gaussian beacon+reward ⇒ finite L_R.
"""
import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# World-size knob (set HH_LEN before import): corridor length N in steps to cross
# [-1,1].  Bigger N ⇒ longer horizon / harder credit assignment; memory stays 1 bit.
LEN = int(os.environ.get("HH_LEN", "10"))

# Constants chosen so the Lipschitz constants are SMALL (not just finite).  With these values:
#   L_f = L_P = 1  (single-integrator clip)              γ·L_P = 0.95 < 1
#   L_R = (1/ELL)·e^-0.5 ≈ 1.0     (wide reward bump → corridor-wide gradient →
#                                    bang-bang optimal action → CONSTANT action map)
#   L_O = (1 + (1/BW)e^-0.5)/(σ√2π) ≈ 17   (was ≈40; smoother beacon vs larger noise)
A_MAX = 2.0 / LEN     # ~LEN steps to cross [-1,1]  (world-size knob)
SIGMA = 0.08          # obs noise — larger σ lowers L_O (smoother obs channel)
BW    = 0.25          # beacon width: bit legible only for |x| ≲ BW (memory still needed)
ELL   = 0.60          # reward-bump width: wide ⇒ gradient across the whole corridor
GAMMA = 0.95          #                    ⇒ teacher pushes full-throttle to the wall
H     = max(60, 6 * LEN)   # horizon grows with the corridor length
START = 0.10          # start x ~ U(-START, START), near the beacon


def beacon(x, m):
    """Signpost channel: reveals the hidden bit only near the centre."""
    return m * float(np.exp(-(x ** 2) / (2 * BW ** 2)))


def reward(x, m):
    return float(np.exp(-((x - m) ** 2) / (2 * ELL ** 2)))


def step_dynamics(x, a):
    a = float(np.clip(a, -A_MAX, A_MAX))
    return float(np.clip(x + a, -1.0, 1.0))


class HeavenHellEnv(gym.Env):
    """Continuous T-maze; position observed, heaven-side bit hidden (legible at centre)."""
    def __init__(self, max_steps=H, sigma=SIGMA, n_distractor=0):
        super().__init__()
        self.max_steps = max_steps; self.sigma = sigma; self.n_distractor = n_distractor
        self.action_space = spaces.Box(-A_MAX, A_MAX, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-2.0, 2.0, shape=(2 + n_distractor,), dtype=np.float32)
        self._rng = np.random.default_rng()

    def _obs(self):
        x, m = self._s
        base = np.array([x, beacon(x, m)], dtype=np.float32)
        if self.n_distractor:
            base = np.concatenate([base, np.zeros(self.n_distractor, np.float32)])
        return base + self._rng.normal(0, self.sigma, size=base.shape).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        x = float(self._rng.uniform(-START, START))
        m = float(self._rng.choice([-1.0, 1.0]))
        self._s = (x, m); self._t = 0
        return self._obs(), {"true_state": (x, m)}

    def step(self, action):
        a = float(np.asarray(action, float).flatten()[0])
        x, m = self._s
        x = step_dynamics(x, a)
        self._s = (x, m); self._t += 1
        r = reward(x, m); trunc = self._t >= self.max_steps
        return self._obs(), r, False, trunc, {"true_state": (x, m)}


def evaluate_random(n=200, gamma=GAMMA, max_steps=H, seed=1):
    env = HeavenHellEnv(max_steps=max_steps); rng = np.random.default_rng(seed); R = []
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
    p.add_argument("--timesteps", type=int, default=400_000)
    p.add_argument("--model", default=f"rppo_heaven_hell_L{LEN}")
    p.add_argument("--distractors", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    mk = lambda: HeavenHellEnv(n_distractor=args.distractors)
    if args.train or not os.path.exists(args.model + ".zip"):
        vec = DummyVecEnv([mk] * 8)
        m = RecurrentPPO("MlpLstmPolicy", vec, verbose=0, seed=args.seed, gamma=GAMMA, n_steps=512,
                         batch_size=256, n_epochs=10, ent_coef=0.01, learning_rate=3e-4,
                         policy_kwargs=dict(lstm_hidden_size=64, n_lstm_layers=1))
        import time as _t; _t0=_t.time(); m.learn(total_timesteps=args.timesteps); print(f'  [train] {args.timesteps} steps in {_t.time()-_t0:.1f}s ({args.timesteps/max(_t.time()-_t0,1e-9):.0f} steps/s)'); m.save(args.model)
        print(f"trained -> {args.model}.zip")
    m = RecurrentPPO.load(args.model)
    env = mk(); rng = np.random.default_rng(0); R = []; correct = 0
    for _ in range(200):
        obs, _ = env.reset(seed=int(rng.integers(0, 1e6))); lstm = None; es = True; g = 0.0; d = 1.0
        for _ in range(H):
            a, lstm = m.predict(obs.reshape(1, -1), state=lstm, episode_start=np.array([es]),
                                deterministic=True); es = False
            obs, r, term, trunc, _ = env.step(a); g += d * r; d *= GAMMA
            if term or trunc: break
        x, mm = env._s
        correct += (np.sign(x) == np.sign(mm)) and abs(x) > 0.5
        R.append(g)
    rr, rs = evaluate_random()
    print(f"teacher: return={np.mean(R):.3f} ± {np.std(R):.3f}  reached-heaven={100*correct/200:.0f}%  "
          f"(random {rr:.3f} ± {rs:.3f})")
