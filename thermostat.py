"""
thermostat.py — POMDP thermostat: regulate room temperature into a comfort band with a HIDDEN,
static ambient mode (cold vs mild outside), inferred from the temperature response.

The canonical stochastic-verification safety benchmark (Abate; Cauchi & Abate, HSCC 2019),
POMDP-ified: the outside temperature is one of two hidden values and the heater must apply a
DIFFERENT steady power in each to hold the setpoint, so the controller has to INFER the ambient
from how the room responds (no cue channel) — aliased memory, inferred from the agent's own actions.
This is the SAFETY companion to the reach-avoid case studies: the certified property is a barrier
P(never leave the safe band), which the interval-MDP handles because the safe band is an
invariant the regulator maintains (a forgiving attractor, not a momentum swing or precise
terminal condition — the structure that our other results show does certify).

  state        s=(T, mode):  T∈[0,1] temperature (OBSERVED, noisily),
                             mode∈{0=cold, 1=mild} HIDDEN, STATIC (the outside condition).
  action       u∈[0,1] heater throttle (heater-only: can warm, cannot actively cool).
  dynamics     T' = clip(T + (LEAK·(TENV[mode] − T) + HEAT·u)·dt, 0, 1)     (Newton cooling+heater)
                 TENV = [0.0 (cold), 0.30 (mild)];  LEAK=HEAT=1, dt=0.1.
                 To HOLD the setpoint 0.5: u=0.5 in cold, u=0.2 in mild — different powers, so the
                 agent must know the ambient; the WRONG power drifts T out of the band.
  observation  o = T + N(0,σ²),  σ=0.03  — temperature only; the ambient is NOT observed.
  reward       r = exp(−(T−0.5)²/2·ℓ²), ℓ=0.15   (comfort bump at the setpoint; bounded).
  safety       SAFE band [0.30, 0.70]; UNSAFE = leaving it.  COMFORT/goal band [0.40, 0.60].
  γ=0.95, H=60.  Affine (Lipschitz) dynamics, 1-D state + 1 hidden static mode.

Memory is necessary: with a fixed nominal power the room DRIFTS in a mode-dependent direction
(cools in cold, warms in mild), so the agent reads the drift over a step or two, identifies the
ambient, and regulates — a memoryless policy applying one power leaves the band on the other mode.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

LEAK, HEAT, DT = 1.0, 1.0, 0.10
TENV   = [0.0, 0.30]            # hidden ambient: [cold, mild]
T_SET  = 0.50                  # setpoint
SIGMA  = 0.03                  # observation noise on temperature
ELL    = 0.15                  # comfort-bump reward width
GAMMA  = 0.95
H      = 60
SAFE_LO, SAFE_HI       = 0.30, 0.70    # UNSAFE = leaving [SAFE_LO, SAFE_HI]
COMFORT_LO, COMFORT_HI = 0.40, 0.60    # goal / comfort band


def step_dynamics(T, mode, u):
    u = float(np.clip(u, 0.0, 1.0))
    dT = (LEAK * (TENV[int(mode)] - T) + HEAT * u) * DT
    return float(np.clip(T + dT, 0.0, 1.0))


def reward(T):
    return float(np.exp(-((T - T_SET) ** 2) / (2 * ELL ** 2)))


def in_comfort(T):  return COMFORT_LO <= T <= COMFORT_HI
def in_unsafe(T):   return T < SAFE_LO or T > SAFE_HI


class ThermostatEnv(gym.Env):
    """Temperature regulation; T observed (noisy), ambient mode hidden+static; heater-only action."""
    def __init__(self, max_steps=H, sigma=SIGMA):
        super().__init__()
        self.max_steps = max_steps; self.sigma = sigma
        self.action_space = spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-0.5, 1.5, shape=(1,), dtype=np.float32)
        self._rng = np.random.default_rng()

    def _obs(self):
        T, _ = self._s
        return np.array([T + self._rng.normal(0, self.sigma)], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        T = float(self._rng.uniform(0.45, 0.55))          # start in comfort, ambient unknown
        m = 0 if self._rng.random() < 0.5 else 1
        self._s = (T, m); self._t = 0
        return self._obs(), {"true_state": self._s}

    def step(self, action):
        u = float(np.asarray(action, float).flatten()[0])
        T, m = self._s
        nT = step_dynamics(T, m, u)
        self._s = (nT, m); self._t += 1
        term = in_unsafe(nT)                               # left the safe band -> episode ends
        r = 0.0 if term else reward(nT)
        trunc = self._t >= self.max_steps
        return self._obs(), r, bool(term), bool(trunc), {"true_state": self._s}


def make_guard(slack_sigmas=3.0):
    """On-policy guard: temperature continuity |Δ obs| ≤ max per-step |ΔT| + noise slack."""
    md = LEAK * 1.0 * DT + HEAT * 1.0 * DT + slack_sigmas * SIGMA * np.sqrt(2.0)
    def realizable(seq):
        for k in range(1, len(seq)):
            if abs(float(seq[k][0]) - float(seq[k - 1][0])) > md:
                return False
        return True
    return realizable


def evaluate_random(n=500, gamma=GAMMA, max_steps=H, seed=1):
    env = ThermostatEnv(max_steps=max_steps); rng = np.random.default_rng(seed); R = []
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
    p.add_argument("--timesteps", type=int, default=400_000)
    p.add_argument("--model", default="rppo_thermostat")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ent", type=float, default=0.01)
    args = p.parse_args()
    if args.train or not os.path.exists(args.model + ".zip"):
        vec = DummyVecEnv([ThermostatEnv] * 8)
        m = RecurrentPPO("MlpLstmPolicy", vec, verbose=0, seed=args.seed, gamma=GAMMA, n_steps=1024,
                         batch_size=256, n_epochs=10, ent_coef=args.ent, learning_rate=3e-4,
                         device="cpu", policy_kwargs=dict(lstm_hidden_size=64, n_lstm_layers=1))
        t0 = time.time(); m.learn(total_timesteps=args.timesteps)
        print(f"  [train] {args.timesteps} steps in {time.time()-t0:.1f}s"); m.save(args.model)
        print(f"trained -> {args.model}.zip")
    m = RecurrentPPO.load(args.model)
    env = ThermostatEnv(); rng = np.random.default_rng(0); R = []; safe = 0; comf = 0
    for _ in range(500):
        obs, _ = env.reset(seed=int(rng.integers(0, 1e6))); lstm = None; es = True
        g = 0.0; d = 1.0; left = False; nsteps = 0; ncomf = 0
        for _ in range(H):
            a, lstm = m.predict(obs.reshape(1, -1), state=lstm, episode_start=np.array([es]),
                                deterministic=True); es = False
            obs, r, term, trunc, _ = env.step(a); g += d * r; d *= GAMMA
            nsteps += 1; ncomf += in_comfort(env._s[0])
            if term: left = True; break
            if trunc: break
        safe += (not left); comf += (ncomf / max(nsteps, 1)); R.append(g)
    rr, rs = evaluate_random()
    print(f"teacher: return={np.mean(R):.3f} ± {np.std(R):.3f}  stayed-safe={100*safe/500:.0f}%  "
          f"in-comfort={100*comf/500:.0f}%  (random {rr:.3f} ± {rs:.3f})")
