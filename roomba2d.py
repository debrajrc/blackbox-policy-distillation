"""
roomba2d.py — a 2-D HOLONOMIC adaptation of the SISL Roomba POMDP (RoombaPOMDPs.jl), for
the discontinuous-setting study.

Faithful to SISL in semantics, simplified in two stated ways so the interval-MDP certificate
stays tractable:
  * HEADING DROPPED — state is (x,y) only (SISL is (x,y,θ)); the action is a bounded velocity
    VECTOR (holonomic), so the robot moves in any direction and slides along walls.  This
    keeps the state 2-D, which the grid verifier supports.
  * SIMPLE RECTANGULAR ROOM — one box with a goal corner and a stairwell corner (SISL has a
    multi-wall floor plan).  Dynamics / reward / sensor SEMANTICS match SISL.

The POMDP: the position (x,y) is HIDDEN.  The robot only senses (bumper OR lidar) and must
localise from the sensor+action history to reach the goal while avoiding the stairwell — a
2-D localisation POMDP with DISCONTINUOUS observations (bumper) and DISCONTINUOUS, TERMINAL
reward (goal/stairs).

Two sensor variants (SISL Bumper / Lidar):
  sensor="bumper" : obs = 1 iff in contact with a wall this step        (binary, discontinuous)
  sensor="lidar"  : obs = distance to the nearest wall + N(0,σ²)        (continuous, Lipschitz)

Reward (SISL numbers): -0.1 / step, +10 goal (terminal), -10 stairs (terminal), -1 in contact.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# ─── room geometry (metres) ───────────────────────────────────────────────────
W, H = 10.0, 6.0                       # room is [0,W] × [0,H]
GOAL  = (8.5, 10.0, 4.5, 6.0)          # goal   rectangle (x_lo,x_hi,y_lo,y_hi)  — top-right
STAIRS = (0.0, 1.5, 4.5, 6.0)          # stairs rectangle                         — top-left
CONTACT_EPS = 0.3                      # within this of a wall ⇒ in contact (bumper=1)

# ─── dynamics / episode ───────────────────────────────────────────────────────
STEP  = 0.5                            # max displacement per axis per step (holonomic)
SIGMA = 0.20                           # lidar observation noise std
GAMMA = 0.95
H_EP  = 60                             # horizon

# ─── reward constants (SISL) ──────────────────────────────────────────────────
TIME_PEN, GOAL_R, STAIRS_R, CONTACT_PEN = -0.1, 10.0, -10.0, -1.0


def _in_rect(x, y, rect):
    xl, xh, yl, yh = rect
    return (xl <= x <= xh) and (yl <= y <= yh)


def in_goal(x, y):   return _in_rect(x, y, GOAL)
def in_stairs(x, y): return _in_rect(x, y, STAIRS)


def in_contact(x, y):
    """Within CONTACT_EPS of any of the four room walls (the bumper predicate)."""
    return (x <= CONTACT_EPS or x >= W - CONTACT_EPS
            or y <= CONTACT_EPS or y >= H - CONTACT_EPS)


def nearest_wall_dist(x, y):
    """Distance to the nearest room wall — the (noiseless) lidar reading.  Piecewise-linear
    (1-Lipschitz) in (x,y) with a kink on the medial axis."""
    return float(min(x, W - x, y, H - y))


def step_dynamics(x, y, ax, ay):
    """Holonomic move with per-axis slide-clip at the room walls."""
    nx = float(np.clip(x + STEP * ax, 0.0, W))
    ny = float(np.clip(y + STEP * ay, 0.0, H))
    return nx, ny


def reward(x, y):
    """Reward at the state reached (checked AFTER the move).  Terminal regions dominate."""
    if in_goal(x, y):   return GOAL_R
    if in_stairs(x, y): return STAIRS_R
    r = TIME_PEN
    if in_contact(x, y):
        r += CONTACT_PEN
    return r


class Roomba2DEnv(gym.Env):
    """2-D holonomic Roomba; position hidden, only a bumper OR lidar reading observed."""
    def __init__(self, sensor="bumper", max_steps=H_EP, sigma=SIGMA):
        super().__init__()
        assert sensor in ("bumper", "lidar")
        self.sensor = sensor
        self.max_steps = max_steps
        self.sigma = sigma
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        # obs is 1-D either way: a bumper bit, or a (noisy) distance.
        lo, hi = (-1.0, 2.0) if sensor == "bumper" else (-1.0, float(max(W, H)))
        self.observation_space = spaces.Box(lo, hi, shape=(1,), dtype=np.float32)
        self._rng = np.random.default_rng()

    def _obs(self):
        x, y = self._s
        if self.sensor == "bumper":
            return np.array([1.0 if in_contact(x, y) else 0.0], dtype=np.float32)
        d = nearest_wall_dist(x, y) + float(self._rng.normal(0, self.sigma))
        return np.array([d], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        # initial position: unknown x along a bottom band (must localise to reach the RIGHT
        # goal and avoid the LEFT stairs); y just inside the room.
        x = float(self._rng.uniform(0.0, W))
        y = float(self._rng.uniform(0.3, 1.5))
        self._s = (x, y); self._t = 0
        return self._obs(), {"true_state": (x, y)}

    def step(self, action):
        a = np.asarray(action, float).flatten()
        ax, ay = float(np.clip(a[0], -1, 1)), float(np.clip(a[1], -1, 1))
        x, y = step_dynamics(*self._s, ax, ay)
        self._s = (x, y); self._t += 1
        r = reward(x, y)
        term = in_goal(x, y) or in_stairs(x, y)
        trunc = self._t >= self.max_steps
        return self._obs(), r, bool(term), bool(trunc), {"true_state": (x, y)}


def evaluate_random(n=200, gamma=GAMMA, max_steps=H_EP, seed=1, sensor="bumper"):
    env = Roomba2DEnv(sensor=sensor, max_steps=max_steps)
    rng = np.random.default_rng(seed); R = []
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
    p.add_argument("--sensor", default="bumper", choices=["bumper", "lidar"])
    p.add_argument("--train", action="store_true")
    p.add_argument("--timesteps", type=int, default=600_000)
    p.add_argument("--model", default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    model_name = args.model or f"rppo_roomba2d_{args.sensor}"
    mk = lambda: Roomba2DEnv(sensor=args.sensor)
    if args.train or not os.path.exists(model_name + ".zip"):
        vec = DummyVecEnv([mk] * 8)
        m = RecurrentPPO("MlpLstmPolicy", vec, verbose=0, seed=args.seed, gamma=GAMMA, n_steps=512,
                         batch_size=256, n_epochs=10, ent_coef=0.01, learning_rate=3e-4,
                         device="cpu",                       # force CPU (no GPU)
                         policy_kwargs=dict(lstm_hidden_size=64, n_lstm_layers=1))
        t0 = time.time(); m.learn(total_timesteps=args.timesteps)
        print(f"  [train] {args.timesteps} steps in {time.time()-t0:.1f}s"); m.save(model_name)
    m = RecurrentPPO.load(model_name)
    env = Roomba2DEnv(sensor=args.sensor); rng = np.random.default_rng(0); R = []; goals = stairs = 0
    for _ in range(200):
        obs, _ = env.reset(seed=int(rng.integers(0, 1e6))); lstm = None; es = True; g = 0.0; d = 1.0
        for _ in range(H_EP):
            a, lstm = m.predict(obs.reshape(1, -1), state=lstm, episode_start=np.array([es]),
                                deterministic=True); es = False
            obs, r, term, trunc, _ = env.step(a); g += d * r; d *= GAMMA
            if term or trunc: break
        x, y = env._s
        goals += in_goal(x, y); stairs += in_stairs(x, y); R.append(g)
    rr, rs = evaluate_random(sensor=args.sensor)
    print(f"teacher [{args.sensor}]: return={np.mean(R):.3f} ± {np.std(R):.3f}  "
          f"goal={100*goals/200:.0f}%  stairs={100*stairs/200:.0f}%  (random {rr:.3f} ± {rs:.3f})")
