"""
lightdark.py — the LIGHT-DARK domain (Platt, Tedrake, Kaelbling, Lozano-Pérez 2010,
"Belief Space Planning Assuming Maximum Likelihood Observations"), from scratch.

A point robot in the plane must reach a goal at the ORIGIN, but its position is HIDDEN and
observed only through a noisy position sensor whose noise depends on where it is: accurate
near the "light" at x0 = LIGHT_X, quadratically noisier into the "dark".  So the information-
optimal behaviour is to DETOUR to the light to localise, then navigate to the goal — and
because observations are useless in the dark, the controller must REMEMBER its localised
position and dead-reckon.  A genuine information-gathering + memory POMDP.

  state        x = (x0, x1) ∈ R²        (HIDDEN)
  dynamics     x' = clip(x + u)          u ∈ [-A_MAX, A_MAX]²   (Platt: f(x,u)=x+u)
  observation  o = x + N(0, w(x) I),  w(x) = ½(LIGHT_X - x0)² + W_MIN   (state-dependent)
  reward       exp(-‖x‖² / 2ℓ²)          smooth bump at the origin goal

Smooth / globally-Lipschitz (unlike Roomba): no discontinuity, no terminal region — the only
new ingredient for the certificate is the STATE-DEPENDENT observation noise w(x).
"""
import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces

LIGHT_X = 5.0                 # the light: observations are accurate here
W_MIN   = 0.10                # minimum observation variance (at the light)
A_MAX   = 1.0                 # max velocity per axis
ELL     = 0.5                 # goal-bump width (reward)
GAMMA   = 0.95
H       = 40
X0_LO, X0_HI = -1.0, 7.0      # domain (matches the paper's figure)
X1_LO, X1_HI = -2.0, 4.0

# ── Terminal goal ball (reach objective) ─────────────────────────────────────────
# The episode ENDS (true-state absorbing) when ‖x‖ <= R_GOAL, and the agent gets a
# terminal BONUS so entering the ball dominates hovering just outside it (any bonus
# > max discounted bump tail 1/(1-γ)=20 makes immediate termination strictly optimal;
# 30 leaves margin).  The agent cannot OBSERVE it is at the origin (σ≈3.5 there), so
# the stop is env-enforced on true-state, as in a standard reach-POMDP.  Both knobs
# are env-var overridable so the retrain/certify sweeps can vary them without touching
# call sites (the env is instantiated argument-free by the pipeline).
R_GOAL     = float(os.environ.get("LD_RGOAL", "0.5"))    # terminal ball radius (1.6% of the 8x6 grid)
GOAL_BONUS = float(os.environ.get("LD_BONUS", "30.0"))   # terminal bonus on entering


def obs_var(x0):
    """State-dependent observation VARIANCE w(x) = ½(LIGHT_X - x0)² + W_MIN."""
    return 0.5 * (LIGHT_X - x0) ** 2 + W_MIN


def obs_sigma(x0):
    return float(np.sqrt(obs_var(x0)))


def reward(x0, x1):
    """Smooth Gaussian bump at the origin goal."""
    return float(np.exp(-(x0 * x0 + x1 * x1) / (2 * ELL ** 2)))


def step_dynamics(x0, x1, u0, u1):
    u0 = float(np.clip(u0, -A_MAX, A_MAX)); u1 = float(np.clip(u1, -A_MAX, A_MAX))
    return (float(np.clip(x0 + u0, X0_LO, X0_HI)),
            float(np.clip(x1 + u1, X1_LO, X1_HI)))


class LightDarkEnv(gym.Env):
    """Light-dark: reach the origin; position hidden, sensed with state-dependent noise."""
    def __init__(self, max_steps=H, goal_radius=R_GOAL, goal_bonus=GOAL_BONUS):
        super().__init__()
        self.max_steps = max_steps
        self.goal_radius = float(goal_radius); self.goal_bonus = float(goal_bonus)
        self.action_space = spaces.Box(-A_MAX, A_MAX, shape=(2,), dtype=np.float32)
        # observation is a (noisy) position; range a bit beyond the domain for the noise tails
        self.observation_space = spaces.Box(np.array([X0_LO - 5, X1_LO - 5], np.float32),
                                            np.array([X0_HI + 5, X1_HI + 5], np.float32),
                                            dtype=np.float32)
        self._rng = np.random.default_rng()

    def _obs(self):
        x0, x1 = self._s
        s = obs_sigma(x0)
        return np.array([x0 + self._rng.normal(0, s), x1 + self._rng.normal(0, s)],
                        dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        # uncertain start in the dark, between the goal (origin) and the light (x0=5)
        x0 = float(self._rng.uniform(1.0, 3.0)); x1 = float(self._rng.uniform(1.0, 3.0))
        self._s = (x0, x1); self._t = 0
        return self._obs(), {"true_state": (x0, x1)}

    def step(self, action):
        a = np.asarray(action, float).flatten()
        x0, x1 = step_dynamics(*self._s, float(a[0]), float(a[1]))
        self._s = (x0, x1); self._t += 1
        in_goal = (x0 * x0 + x1 * x1) <= self.goal_radius ** 2
        r = reward(x0, x1) + (self.goal_bonus if in_goal else 0.0)
        term = bool(in_goal); trunc = self._t >= self.max_steps
        return self._obs(), r, term, trunc, {"true_state": (x0, x1)}


def evaluate_random(n=200, gamma=GAMMA, max_steps=H, seed=1):
    env = LightDarkEnv(max_steps=max_steps); rng = np.random.default_rng(seed); R = []
    for _ in range(n):
        env.reset(seed=int(rng.integers(0, 1_000_000))); g, d = 0.0, 1.0
        for _ in range(max_steps):
            _, r, term, trunc, _ = env.step(env.action_space.sample()); g += d * r; d *= gamma
            if term or trunc: break
        R.append(g)
    return float(np.mean(R)), float(np.std(R))


if __name__ == "__main__":
    import argparse, os, time
    from stable_baselines3.common.vec_env import DummyVecEnv
    from sb3_contrib import RecurrentPPO
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    p.add_argument("--timesteps", type=int, default=600_000)
    p.add_argument("--model", default="rppo_lightdark")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.train or not os.path.exists(args.model + ".zip"):
        vec = DummyVecEnv([LightDarkEnv] * 8)
        m = RecurrentPPO("MlpLstmPolicy", vec, verbose=0, seed=args.seed, gamma=GAMMA, n_steps=512,
                         batch_size=256, n_epochs=10, ent_coef=0.01, learning_rate=3e-4,
                         policy_kwargs=dict(lstm_hidden_size=64, n_lstm_layers=1))
        t0 = time.time(); m.learn(total_timesteps=args.timesteps)
        print(f"  [train] {args.timesteps} steps in {time.time()-t0:.1f}s"); m.save(args.model)
    m = RecurrentPPO.load(args.model)
    env = LightDarkEnv(); rng = np.random.default_rng(0); R = []; reached = 0; maxx = []
    for _ in range(200):
        obs, _ = env.reset(seed=int(rng.integers(0, 1e6))); lstm = None; es = True; g = 0.0; d = 1.0; mx = -9
        for _ in range(H):
            a, lstm = m.predict(obs.reshape(1, -1), state=lstm, episode_start=np.array([es]),
                                deterministic=True); es = False
            obs, r, term, trunc, _ = env.step(a); g += d * r; d *= GAMMA
            mx = max(mx, env._s[0])                          # did it detour toward the light?
            if term or trunc: break
        reached += bool(term)                                # terminated ⇒ entered the goal ball
        R.append(g); maxx.append(mx)
    rr, rs = evaluate_random()
    print(f"teacher: return={np.mean(R):.3f} ± {np.std(R):.3f}  reached-ball(R={R_GOAL})={100*reached/200:.0f}%  "
          f"mean-max-x0={np.mean(maxx):.2f} (light at {LIGHT_X})  (random {rr:.3f} ± {rs:.3f})")
