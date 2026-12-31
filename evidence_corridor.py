"""
evidence_corridor.py — Evidence-Accumulation Corridor: a POMDP where FINITE memory is
provably NOT enough for OPTIMALITY (the optimal controller is a sequential probability
ratio test — Wald 1945 — whose sufficient statistic is a CONTINUOUS running log-
likelihood ratio), yet a small "sample-a-few-then-commit" FSC is NEAR-optimal.  This is
the drift-diffusion / evidence-accumulation decision task (Ratcliff 1978; Gold & Shadlen
2007) cast as a continuous, globally-Lipschitz control POMDP.

State  s=(x, m):  position x∈[-1,1] (OBSERVED), hidden STATIC goal side m∈{-1,+1}.
Plant  x' = clip(x+a),  a∈[-A_MAX,A_MAX].  Observation:
    o = (x,  m·β + N(0,σ²))   with the noisy EVIDENCE channel present EVERY step.
Because β≈σ (low SNR), a single reading barely disambiguates m — the optimal policy
integrates ALL readings (running sum ⇒ unbounded memory) and commits when confident.
Reward is a bump at the goal wall:  r = exp(-(x-m)²/2·ELL²)  (near-0 at the wrong wall).

Why it fits the "finite-not-enough-but-good-enough" story:
  * OPTIMAL memory is the continuous evidence integral (SPRT threshold) ⇒ no finite FSC
    is exactly optimal; more memory states = finer commit thresholds = closer to SPRT.
  * A FEW iterations already give a good policy: value is FLAT around the commit
    threshold, so a coarse "count k votes then go to the majority wall" FSC is near-opt.
  * The controller stays small: the ACTION is ~ternary (go +1 / go -1 / keep sampling), so
    despite continuous belief there are few action-equivalence classes to split on.
Globally Lipschitz (STATIC mode): the evidence mean β·m is CONSTANT in x (contributes 0
to state-Lipschitz), L_P=1, L_R finite, L_O=1/(σ√2π) finite — clean theorem applies.
NB the evidence sign flips sample-to-sample (noise), so the guard uses position
continuity ONLY (no mode-sign consistency).
"""
import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces

A_MAX = 0.20
BETA  = float(os.environ.get("EV_BETA", "0.30"))   # evidence strength (per-step SNR ≈ β/σ ≈ 1.5)
# non-default BETA -> separate teacher / log names (the default keeps the original names)
TAG   = "" if abs(BETA - 0.30) < 1e-12 else f"_beta{BETA:g}".replace(".", "p")   # no '.' (SB3 would
                                                                                 # drop the .zip)
SIGMA = 0.20          # isotropic obs noise (position AND evidence channels)
ELL   = 0.50          # reward-bump width at the goal wall
GAMMA = 0.95
H     = 40       # was 80; the SPRT only needs a handful of samples to commit + a short drive,
                # and H=80 made the teacher baseline + every CE rollout very slow (as on corridor).


def reward(x, m):
    return float(np.exp(-((x - m) ** 2) / (2 * ELL ** 2)))


def step_dynamics(x, a):
    a = float(np.clip(a, -A_MAX, A_MAX))
    return float(np.clip(x + a, -1.0, 1.0))


class EvidenceCorridorEnv(gym.Env):
    """Drift-diffusion decision corridor; position observed, goal side hidden and only
    revealed through a persistent low-SNR evidence channel."""
    def __init__(self, max_steps=H, sigma=SIGMA):
        super().__init__()
        self.max_steps = max_steps; self.sigma = sigma
        self.action_space = spaces.Box(-A_MAX, A_MAX, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-3.0, 3.0, shape=(2,), dtype=np.float32)
        self._rng = np.random.default_rng()

    def _obs(self):
        x, m = self._s
        mu = np.array([x, BETA * m], dtype=np.float32)
        return mu + self._rng.normal(0, self.sigma, size=2).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        x = float(self._rng.uniform(-0.1, 0.1)); m = float(self._rng.choice([-1.0, 1.0]))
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
    env = EvidenceCorridorEnv(max_steps=max_steps); rng = np.random.default_rng(seed); R = []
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
    p.add_argument("--model", default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.model = args.model or (f"rppo_evidence_corridor{TAG}_s{args.seed}" if TAG
                                else "rppo_evidence_corridor")
    if args.train or not os.path.exists(args.model + ".zip"):
        vec = DummyVecEnv([EvidenceCorridorEnv] * 8)
        m = RecurrentPPO("MlpLstmPolicy", vec, verbose=0, seed=args.seed, gamma=GAMMA, n_steps=1024,
                         batch_size=256, n_epochs=10, ent_coef=0.02, learning_rate=3e-4,
                         device="cpu", policy_kwargs=dict(lstm_hidden_size=64, n_lstm_layers=1))
        import time as _t; _t0=_t.time(); m.learn(total_timesteps=args.timesteps); print(f'  [train] {args.timesteps} steps in {_t.time()-_t0:.1f}s ({args.timesteps/max(_t.time()-_t0,1e-9):.0f} steps/s)'); m.save(args.model)
        print(f"trained -> {args.model}.zip")
    m = RecurrentPPO.load(args.model, device="cpu")
    env = EvidenceCorridorEnv(); rng = np.random.default_rng(0); R = []; correct = 0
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
    print(f"teacher: return={np.mean(R):.3f} ± {np.std(R):.3f}  correct-wall={100*correct/200:.0f}%  "
          f"(random {rr:.3f} ± {rs:.3f})")
