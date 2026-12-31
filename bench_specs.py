"""
bench_specs.py — EnvSpec instances for the three continuous memory benchmarks,
feeding the generic verifier fsc_verify_grid.formal_verify_grid.
"""
import numpy as np
from fsc_verify_grid import EnvSpec
import thermostat as TH
import heaven_hell as HH
import combo_corridor as CC
import evidence_corridor as EC
import roomba2d as RB
import roomba_bumper as RBB
import lightdark as LD
import itertools


# ─── Thermostat: 1-D temperature T + hidden static ambient mode∈{0,1}, obs = T only ──
# Safety benchmark (Abate; Cauchi-Abate HSCC'19) POMDP-ified: the ambient is hidden and must be
# inferred from the temperature RESPONSE (no cue) — aliased memory.  Certified property = barrier
# P(stay in the safe band) — a forgiving invariant, the structure that certifies.
def _th_dyn(cont, mode, act):
    return np.array([TH.step_dynamics(float(cont[0]), int(mode), float(act[0]))])

thermostat_spec = EnvSpec(
    name="Thermostat",
    cont_bounds=[(0.0, 1.0)],
    modes=[0, 1],                                          # cold / mild ambient (static hidden)
    obs_dim=1, obs_sigma=TH.SIGMA, action_dim=1, gamma=TH.GAMMA,
    obs_mean=lambda c, m: np.array([float(c[0])]),        # T only — ambient NOT observed (no cue)
    obs_special=[[]],
    dyn_special=[[]],                                     # affine dynamics
    dyn_pad=[0.005],
    dynamics=_th_dyn,
    reward=lambda c, m: TH.reward(float(c[0])),           # mode-independent comfort bump
    init_weight=lambda box, mode: 0.5 * max(0.0, min(box[1], 0.55) - max(box[0], 0.45)),  # T~U(.45,.55)×Unif(mode)
    obs_range=[(-0.5, 1.5)],
    default_cw=[0.01],
)
thermostat_spec.goal_cell   = lambda box: (box[0] >= TH.COMFORT_LO and box[1] <= TH.COMFORT_HI)  # comfort (under-approx)
thermostat_spec.unsafe_cell = lambda box: (box[0] < TH.SAFE_LO or box[1] > TH.SAFE_HI)           # left safe band (over-approx)
thermostat_spec.pos_obs_dim = 0
thermostat_spec.max_dx = (TH.LEAK + TH.HEAT) * TH.DT     # max per-step |ΔT|


# ─── Heaven-Hell / T-maze: 1-D state x + hidden bit m∈{-1,+1}, obs = (x, beacon) ──
# beacon = m·exp(-x²/2·BW²) legible only near the centre; heaven at x=m.

def _hh_dyn(cont, mode, act):
    return np.array([HH.step_dynamics(float(cont[0]), float(act[0]))])

heaven_hell_spec = EnvSpec(
    name="HeavenHell",
    cont_bounds=[(-1.0, 1.0)],
    modes=[-1.0, 1.0],
    obs_dim=2, obs_sigma=HH.SIGMA, action_dim=1, gamma=HH.GAMMA,
    obs_mean=lambda cont, mode: np.array([float(cont[0]), HH.beacon(float(cont[0]), mode)]),
    obs_special=[[-HH.BW, 0.0, HH.BW]],           # beacon peak/kink around the centre
    dynamics=_hh_dyn,
    reward=lambda cont, mode: HH.reward(float(cont[0]), mode),
    init_weight=lambda box, mode: (0.5 *          # x~U(-START,START) × Unif(m)
        max(0.0, min(box[1], HH.START) - max(box[0], -HH.START))),
    obs_range=[(-2.0, 2.0), (-1.5, 1.5)],
    default_cw=0.01,          # uniform fine grid for verification
)


# ─── Combination Corridor: 1-D x + hidden k-bit pattern, obs=(x, Σ b_i·bump(x-c_i)) ─
# The hidden "mode" is the whole k-bit pattern (2^k static values).

_CC_K = CC.N_BITS

def _cc_dyn(cont, mode, act):
    return np.array([CC.step_dynamics(float(cont[0]), float(act[0]))])

combo_corridor_spec = EnvSpec(
    name=f"ComboCorridor(k={_CC_K})",
    cont_bounds=[(-1.0, 1.0)],
    modes=[tuple(p) for p in itertools.product([-1.0, 1.0], repeat=_CC_K)],  # 2^k patterns
    obs_dim=2, obs_sigma=CC.SIGMA, action_dim=1, gamma=CC.GAMMA,
    obs_mean=lambda cont, mode: np.array([float(cont[0]), CC.beacon(float(cont[0]), mode)]),
    obs_special=[list(CC.signpost_locs(_CC_K))],       # beacon peaks at the signposts
    dynamics=_cc_dyn,
    reward=lambda cont, mode: CC.reward(float(cont[0]), mode),
    init_weight=lambda box, mode: ((2.0 ** -_CC_K) *   # Unif(pattern) × x~U(-1,-0.8)
        max(0.0, min(box[1], -0.8) - max(box[0], -1.0))),
    obs_range=[(-2.0, 2.0), (-2.0, 2.0)],
    default_cw=0.05,
)


# ─── Evidence Corridor: 1-D x + hidden static m∈{-1,+1}, obs=(x, β·m + noise) ─────
# Finite memory is NOT optimal (SPRT ⇒ continuous belief) but a small FSC is near-opt.

def _ec_dyn(cont, mode, act):
    return np.array([EC.step_dynamics(float(cont[0]), float(act[0]))])

evidence_corridor_spec = EnvSpec(
    name="EvidenceCorridor",
    cont_bounds=[(-1.0, 1.0)],
    modes=[-1.0, 1.0],
    obs_dim=2, obs_sigma=EC.SIGMA, action_dim=1, gamma=EC.GAMMA,
    obs_mean=lambda cont, mode: np.array([float(cont[0]), EC.BETA * mode]),  # evidence mean β·m (const in x)
    obs_special=[[-1.0, 0.0, 1.0]],
    dynamics=_ec_dyn,
    reward=lambda cont, mode: EC.reward(float(cont[0]), mode),
    init_weight=lambda box, mode: (0.5 *        # x~U(-0.1,0.1) × Unif(m)
        max(0.0, min(box[1], 0.1) - max(box[0], -0.1))),
    obs_range=[(-2.0, 2.0), (-1.5, 1.5)],
    default_cw=0.01,          # uniform fine grid for verification
)


# ─── Roomba-2D (holonomic): 2-D hidden position (x,y), discontinuous obs/reward ────
# Discrete BUMPER (binary contact).  Goal/stairs
# are TERMINAL regions with discontinuous reward.  Uses the verifier's discrete-obs channel,
# reward_lb_box and terminal_value hooks (all opt-in; see fsc_verify_grid.py).

def _rb_dyn(cont, mode, act):
    # the env clips the action to [-1,1]^2 in step() before step_dynamics; the verifier must model the
    # SAME projection, else an action interval lying outside [-1,1] moves the robot too far (unsound)
    ax = float(np.clip(act[0], -1.0, 1.0)); ay = float(np.clip(act[1], -1.0, 1.0))
    return np.array(RB.step_dynamics(float(cont[0]), float(cont[1]), ax, ay))

def _rb_terminal(box):
    xl, xh, yl, yh = box
    g, s = RB.GOAL, RB.STAIRS
    if xl >= g[0] and xh <= g[1] and yl >= g[2] and yh <= g[3]: return RB.GOAL_R
    if xl >= s[0] and xh <= s[1] and yl >= s[2] and yh <= s[3]: return RB.STAIRS_R
    return None

def _rb_goal_cell(box):        # reach-avoid: cell ENTIRELY inside the goal rectangle (under-approx)
    xl, xh, yl, yh = box; g = RB.GOAL
    return xl >= g[0] and xh <= g[1] and yl >= g[2] and yh <= g[3]

def _rb_unsafe_cell(box):      # reach-avoid: cell OVERLAPS the stairs rectangle (over-approx)
    xl, xh, yl, yh = box; s = RB.STAIRS
    return (xl < s[1]) and (xh > s[0]) and (yl < s[3]) and (yh > s[2])

def _rb_reward_lb(box):
    xl, xh, yl, yh = box; E = RB.CONTACT_EPS
    anyc = (xl <= E) or (xh >= RB.W - E) or (yl <= E) or (yh >= RB.H - E)
    return RB.TIME_PEN + (RB.CONTACT_PEN if anyc else 0.0)

def _rb_bumper_values(box):
    xl, xh, yl, yh = box; E = RB.CONTACT_EPS
    anyc = (xl <= E) or (xh >= RB.W - E) or (yl <= E) or (yh >= RB.H - E)
    allc = (xh <= E) or (xl >= RB.W - E) or (yh <= E) or (yl >= RB.H - E)
    if allc: return (1.0,)
    if not anyc: return (0.0,)
    return (0.0, 1.0)

def _rb_init_w(box, mode):                       # x~U(0,W), y~U(0.3,1.5)
    xl, xh, yl, yh = box
    xov = max(0.0, min(xh, RB.W) - max(xl, 0.0))
    yov = max(0.0, min(yh, 1.5) - max(yl, 0.3))
    return xov * yov

roomba_bumper_spec = EnvSpec(
    name="Roomba2D-Bumper",
    cont_bounds=[(0.0, RB.W), (0.0, RB.H)],
    modes=None,
    obs_dim=1, obs_sigma=0.0, action_dim=2, gamma=RB.GAMMA,
    obs_mean=lambda c, m: np.array([1.0 if RB.in_contact(c[0], c[1]) else 0.0]),  # discrete → unused
    obs_special=[[], []],
    dyn_special=[[], []], dyn_pad=[1e-6, 1e-6],
    dynamics=_rb_dyn,
    reward=lambda c, m: RB.reward(float(c[0]), float(c[1])),
    init_weight=_rb_init_w,
    obs_range=[(-0.5, 1.5)],
    default_cw=0.5,
)
roomba_bumper_spec.discrete_obs = True
roomba_bumper_spec.obs_values_box = _rb_bumper_values
roomba_bumper_spec.reward_lb_box  = _rb_reward_lb
roomba_bumper_spec.terminal_value = _rb_terminal
roomba_bumper_spec.goal_cell      = _rb_goal_cell     # opt-in reach-avoid hooks
roomba_bumper_spec.unsafe_cell    = _rb_unsafe_cell

# ── sound UPPER-bound hooks (fsc_verify_grid upper=True): the mirror images of the lower-bound hooks ──
def _rect_overlap(box, r):
    xl, xh, yl, yh = box
    return xl <= r[1] and xh >= r[0] and yl <= r[3] and yh >= r[2]
def _rect_inside(box, r):
    xl, xh, yl, yh = box
    return xl >= r[0] and xh <= r[1] and yl >= r[2] and yh <= r[3]
def _rb_reward_ub(box):        # max NON-terminal landing reward: -0.1 unless every point is in wall contact
    xl, xh, yl, yh = box; E = RB.CONTACT_EPS
    allc = (xh <= E) or (xl >= RB.W - E) or (yh <= E) or (yl >= RB.H - E)
    return RB.TIME_PEN + (RB.CONTACT_PEN if allc else 0.0)
def _rb_terminal_may(box):     # a cell that MAY end the episode: the best terminal value it can give
    if _rect_overlap(box, RB.GOAL):   return RB.GOAL_R
    if _rect_overlap(box, RB.STAIRS): return RB.STAIRS_R
    return None
for _sp in (roomba_bumper_spec,):
    _sp.reward_ub_box     = _rb_reward_ub
    _sp.terminal_value_ub = _rb_terminal                      # certainly-terminal cells: exact value
    _sp.terminal_value_may = _rb_terminal_may
    _sp.goal_cell_ub      = lambda box: _rect_overlap(box, RB.GOAL)     # MAY be in the goal (over-approx)
    _sp.unsafe_cell_ub    = lambda box: _rect_inside(box, RB.STAIRS)    # CERTAINLY on the stairs (under)


# ─── Light-Dark (Platt et al. 2010): 2-D hidden position, STATE-DEPENDENT obs noise ──
# Smooth/Lipschitz; the only new certificate ingredient is σ(x)=obs_sigma_fn (see the
# obs_sigma_fn / sigma_special hooks in fsc_verify_grid.py).

def _ld_dyn(cont, mode, act):
    return np.array(LD.step_dynamics(float(cont[0]), float(cont[1]),
                                     float(act[0]), float(act[1])))

def _ld_init_w(box, mode):                        # x0~U(1,3), x1~U(1,3)
    xl, xh, yl, yh = box
    return (max(0.0, min(xh, 3.0) - max(xl, 1.0)) *
            max(0.0, min(yh, 3.0) - max(yl, 1.0)))

lightdark_spec = EnvSpec(
    name="LightDark",
    cont_bounds=[(LD.X0_LO, LD.X0_HI), (LD.X1_LO, LD.X1_HI)],
    modes=None,
    obs_dim=2, obs_sigma=float(np.sqrt(LD.W_MIN)), action_dim=2, gamma=LD.GAMMA,
    obs_mean=lambda c, m: np.array([float(c[0]), float(c[1])]),   # noisy full position
    obs_special=[[], []],                          # identity mean → no interior extrema
    dyn_special=[[], []], dyn_pad=[1e-6, 1e-6],
    dynamics=_ld_dyn,
    reward=lambda c, m: LD.reward(float(c[0]), float(c[1])),
    init_weight=_ld_init_w,
    obs_range=[(LD.X0_LO - 8, LD.X0_HI + 8), (LD.X1_LO - 8, LD.X1_HI + 8)],
    default_cw=0.25,
)
lightdark_spec.obs_sigma_fn  = lambda c: LD.obs_sigma(float(c[0]))
lightdark_spec.sigma_special = [[LD.LIGHT_X], []]   # noise minimum at the light x0=5

# ── PROBABILISTIC (reach-avoid) certificate hooks — a sound lower bound on P(reach GOAL ∧ avoid
#    UNSAFE), used where the expected-return bound V_cert is loose.  getattr-guarded (only
#    formal_verify_reach_avoid reads them), so nothing else changes.  goal = cell ENTIRELY inside
#    the goal set (under-approx); unsafe = any overlap (over-approx) -> the P bound stays sound.
def _ball_goal_cell(R):                     # cell entirely within radius R of the origin
    def g(box):
        x0l, x0h, x1l, x1h = box
        return (max(x0l * x0l, x0h * x0h) + max(x1l * x1l, x1h * x1h)) <= R * R
    return g
_never_unsafe = lambda box: False
lightdark_spec.goal_cell   = _ball_goal_cell(LD.R_GOAL) # reach the terminal goal ball (radius R_GOAL)
lightdark_spec.unsafe_cell = _never_unsafe
# value-cert consistency with the env's terminal ball: the goal is absorbing, its value is the
# one-time terminal reward = bump + GOAL_BONUS; pinning at GOAL_BONUS alone is a sound LOWER bound
# (the bump is >=0).  Uses the live goal_cell so a --goal-radius override stays consistent.
lightdark_spec.terminal_value = lambda box: (LD.GOAL_BONUS if lightdark_spec.goal_cell(box) else None)
# upper-bound hooks: the reward is one bump at the origin; entering the ball ||x|| <= R_GOAL ends the episode
# paying bump + GOAL_BONUS (the env adds the bonus to the bump on the landing step)
def _box_dist2(box):                         # squared distance from the origin to the nearest point of the box
    x0l, x0h, x1l, x1h = box
    return float(np.clip(0.0, x0l, x0h) ** 2 + np.clip(0.0, x1l, x1h) ** 2)
def _ball_overlap_cell(R):                   # cell MAY be within radius R of the origin (over-approx)
    return lambda box: _box_dist2(box) <= R * R
def _ld_bump_max(box):
    return float(np.exp(-_box_dist2(box) / (2 * LD.ELL ** 2)))
lightdark_spec.reward_peaks = lambda m: [[0.0, 0.0]]
lightdark_spec.terminal_value_ub = lambda box: (LD.GOAL_BONUS + _ld_bump_max(box)
                                                if _ball_goal_cell(LD.R_GOAL)(box) else None)
lightdark_spec.terminal_value_may = lambda box: (LD.GOAL_BONUS + _ld_bump_max(box)
                                                 if _ball_overlap_cell(LD.R_GOAL)(box) else None)
lightdark_spec.goal_cell_ub = _ball_overlap_cell(LD.R_GOAL)
heaven_hell_spec.pos_obs_dim = 0; heaven_hell_spec.max_dx = HH.A_MAX
heaven_hell_spec.mode_obs_dim = 1; heaven_hell_spec.mode_thresh = 0.30
combo_corridor_spec.pos_obs_dim = 0; combo_corridor_spec.max_dx = CC.A_MAX
evidence_corridor_spec.pos_obs_dim = 0; evidence_corridor_spec.max_dx = EC.A_MAX  # evidence sign flips w/ noise → NO mode guard


def make_spec_guard(spec, slack_sigmas=3.0):
    """Build a realizability_fn(history)->bool from an EnvSpec, or None if the spec
    carries no guard info.  slack_sigmas widens the position-continuity threshold to
    absorb the observation noise (two noisy reads differ with std σ√2).
    pos_obs_dim may be an int or a tuple of dims (continuity checked on each);
    obs_valid_fn(o)->bool is an optional per-symbol test (e.g. a validity band on the observation)."""
    pos = getattr(spec, "pos_obs_dim", None)
    ovf = getattr(spec, "obs_valid_fn", None)
    if pos is None and ovf is None:
        return None
    dims = tuple(pos) if isinstance(pos, (list, tuple)) else \
           ((pos,) if pos is not None else ())
    md = spec.max_dx + slack_sigmas * spec.obs_sigma * np.sqrt(2.0) if dims else None
    mdim = getattr(spec, "mode_obs_dim", None)
    mthr = getattr(spec, "mode_thresh", None)

    def realizable(seq):
        if ovf is not None:
            for o in seq:
                if not ovf(o):
                    return False
        if len(seq) < 2:
            return True
        # (a) position continuity (each guarded dim)
        for pd in dims:
            for k in range(1, len(seq)):
                if abs(float(seq[k][pd]) - float(seq[k - 1][pd])) > md:
                    return False
        # (b) single consistent hidden mode
        if mdim is not None:
            sign = 0
            for o in seq:
                v = float(o[mdim])
                if abs(v) >= mthr:
                    s = 1 if v > 0 else -1
                    if sign and s != sign:
                        return False
                    sign = s
        return True

    return realizable

SPECS = {
    "tmaze":    (heaven_hell_spec,       HH,  f"rppo_heaven_hell_L{HH.LEN}", HH.H),
    "combo":    (combo_corridor_spec,    CC,  f"rppo_combo_corridor_k{_CC_K}", CC.H),
    "evidence": (evidence_corridor_spec, EC,  f"rppo_evidence_corridor{EC.TAG}", EC.H),
    "roomba_bumper": (roomba_bumper_spec, RBB, "rppo_roomba2d_bumper",  RB.H_EP),
    "lightdark":     (lightdark_spec,     LD,  "rppo_lightdark",        LD.H),
    "thermostat":     (thermostat_spec,     TH, "rppo_thermostat",      TH.H),
}


# ─── Probabilistic-certificate hooks for the small 1-D benchmarks (fsc_verify_grid reach-avoid) ──
# The natural reach-avoid property of a hidden-mode corridor: reach the CORRECT goal (ball of
# radius R around it) without ever touching its MIRROR — the goal the aliased/hidden mode makes
# confusable (hell in the T-maze).  Hooks
# take (box, mode); called with the box only they take the union
# over modes.  GOAL = cell entirely inside the ball (under-approx), UNSAFE = any overlap (over).
_ANY = object()

def _attach_reach_hooks(spec, centre, mirror=True, R=0.1):
    def goal(box, mode=_ANY):
        if mode is _ANY:
            return False                                  # mode unknown -> never certainly in goal
        c = centre(mode)
        return box[0] >= c - spec.reach_radius and box[1] <= c + spec.reach_radius
    def unsafe(box, mode=_ANY):
        if not mirror:
            return False
        ms = spec.modes if mode is _ANY else [mode]
        return any(box[0] < -centre(m) + spec.reach_radius and box[1] > -centre(m) - spec.reach_radius
                   for m in ms)
    # mirror-image hooks for the sound UPPER bound: goal = cell MAY touch the ball (over-approx),
    # unsafe = cell lies ENTIRELY inside the mirror ball (under-approx)
    def goal_ub(box, mode=_ANY):
        ms = spec.modes if mode is _ANY else [mode]
        return any(box[0] <= centre(m) + spec.reach_radius and box[1] >= centre(m) - spec.reach_radius
                   for m in ms)
    def unsafe_ub(box, mode=_ANY):
        if not mirror or mode is _ANY:
            return False
        c = -centre(mode)
        return box[0] >= c - spec.reach_radius and box[1] <= c + spec.reach_radius
    spec.goal_cell_ub, spec.unsafe_cell_ub = goal_ub, unsafe_ub
    spec.reach_radius = R
    spec.goal_cell, spec.unsafe_cell = goal, unsafe
    spec.set_reach_radius = lambda r: setattr(spec, "reach_radius", float(r))
_attach_reach_hooks(heaven_hell_spec,        lambda m: float(m))           # heaven vs hell (walls)
_attach_reach_hooks(evidence_corridor_spec,  lambda m: float(m))
heaven_hell_spec.reward_peaks       = lambda m: [[float(m)]]
evidence_corridor_spec.reward_peaks = lambda m: [[float(m)]]

# Thermostat ENDS the episode (reward 0 from then on) when T leaves [SAFE_LO, SAFE_HI]; the value
# certificate must model that: landing in a cell that may be unsafe is worth 0 (rewards are >= 0,
# so 0 is a sound lower bound for a straddling cell too).
thermostat_spec.terminal_value = lambda box: (0.0 if (box[0] < TH.SAFE_LO or box[1] > TH.SAFE_HI) else None)
# upper bound: a cell is certainly terminal only if it lies ENTIRELY outside the safe band
thermostat_spec.terminal_value_ub = lambda box: (0.0 if (box[1] < TH.SAFE_LO or box[0] > TH.SAFE_HI) else None)
thermostat_spec.reward_peaks = lambda m: [[TH.T_SET]]
# Combination corridor: one bump at the pattern's target g(b), no terminal states (mode m = the k-bit pattern)
combo_corridor_spec.reward_peaks = lambda m: [[CC.target(m)]]
