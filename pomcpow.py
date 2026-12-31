"""
pomcpow.py
==========
POMCPOW (Sunberg & Kochenderfer, 2018) — an online POMDP planner with DOUBLE
progressive widening, for POMDPs that are continuous in state, observation, AND
action.  We use it as a *non-RNN, weights-free* teacher oracle for distillation:
it maps an observation history to an action with no hidden network state — exactly
the black-box interface our learner needs, and a case where white-box hidden-state
clustering has nothing to cluster.

A generative model must provide:
    sample_initial() -> s
    transition(s, a) -> s'
    sample_obs(s')   -> o
    obs_logpdf(o, s')-> log Z(o | s')
    reward(s, a, s') -> r
    is_terminal(s)   -> bool
    sample_action()  -> a            (continuous action proposal)
    rollout_action(s)-> a            (heuristic/random rollout policy)

The planner is made deterministic for a fixed seed so that, replayed on the same
observation history, it returns the same action (the membership-query contract).
"""
import math
import numpy as np


class _ObsNode:
    __slots__ = ("N", "children", "particles", "weights", "o")
    def __init__(self, o=None):
        self.N = 0
        self.children = []      # list[_ActNode]
        self.particles = []     # belief particles at this node
        self.weights = []       # importance weights
        self.o = o

class _ActNode:
    __slots__ = ("a", "N", "Q", "children")
    def __init__(self, a):
        self.a = a
        self.N = 0
        self.Q = 0.0
        self.children = []      # list[_ObsNode]


class POMCPOW:
    def __init__(self, model, *, n_sims=200, max_depth=30, gamma=0.95,
                 c=3.0, k_a=4.0, alpha_a=0.30, k_o=4.0, alpha_o=0.20,
                 n_particles=100, seed=0):
        self.m = model
        self.n_sims = n_sims; self.max_depth = max_depth; self.gamma = gamma
        self.c = c; self.k_a = k_a; self.alpha_a = alpha_a
        self.k_o = k_o; self.alpha_o = alpha_o; self.n_particles = n_particles
        self.rng = np.random.default_rng(seed)
        self._seed = seed

    # ---- belief ----------------------------------------------------------
    def initial_belief(self):
        return [self.m.sample_initial(self.rng) for _ in range(self.n_particles)]

    def update_belief(self, belief, a, o):
        """Particle filter: propagate by a, reweight by Z(o|s'), resample."""
        props = [self.m.transition(s, a) for s in belief]
        logw = np.array([self.m.obs_logpdf(o, s2) for s2 in props])
        logw -= logw.max()
        w = np.exp(logw); tot = w.sum()
        if tot <= 1e-300:
            return [self.m.sample_initial(self.rng) for _ in range(self.n_particles)]
        w /= tot
        idx = self.rng.choice(len(props), size=self.n_particles, p=w)
        return [props[i] for i in idx]

    # ---- planning --------------------------------------------------------
    def plan(self, belief):
        root = _ObsNode()
        root.particles = list(belief)
        for _ in range(self.n_sims):
            s = belief[self.rng.integers(len(belief))]
            self._simulate(s, root, self.max_depth)
        if not root.children:
            # every sampled particle was terminal (belief past a terminal state — e.g. a
            # query on a history that extends beyond a crash/goal), so no action was expanded.
            # Return a default action rather than crashing; the episode is already over.
            acts = getattr(self.m, "actions", None)
            a0 = acts()[0] if acts is not None else self.m.sample_action(self.rng)
            return np.asarray(a0, dtype=np.float32)
        # choose action with the most visits (robust), tie-break by Q
        best = max(root.children, key=lambda a: (a.N, a.Q))
        return np.asarray(best.a, dtype=np.float32)

    def _action_prog_widen(self, node):
        # DISCRETE actions: if the model exposes a finite actions() list, enumerate ALL of
        # them once (no progressive widening) — this is what the POMCPOW paper does for
        # discrete-action problems.  CONTINUOUS actions: progressive widening as before.
        acts = getattr(self.m, "actions", None)
        if acts is not None:
            if not node.children:
                for a in acts():
                    node.children.append(_ActNode(a))
        elif len(node.children) <= self.k_a * (node.N ** self.alpha_a):
            node.children.append(_ActNode(self.m.sample_action(self.rng)))
        logN = math.log(node.N + 1.0)
        def ucb(a):
            if a.N == 0:
                return float("inf")
            return a.Q + self.c * math.sqrt(logN / a.N)
        return max(node.children, key=ucb)

    def _simulate(self, s, node, d):
        if d == 0 or self.m.is_terminal(s):
            return 0.0
        a = self._action_prog_widen(node)
        s2 = self.m.transition(s, a.a)
        r = self.m.reward(s, a.a, s2)
        o = self.m.sample_obs(s2, self.rng)
        # observation progressive widening
        if len(a.children) <= self.k_o * (a.N ** self.alpha_o):
            child = _ObsNode(o); a.children.append(child); new = True
        else:
            child = a.children[self.rng.integers(len(a.children))]; new = False
            o = child.o
        child.particles.append(s2)
        child.weights.append(math.exp(min(0.0, self.m.obs_logpdf(o, s2))))
        if new:
            total = r + self.gamma * self._rollout(s2, d - 1)
        else:
            w = np.asarray(child.weights)
            s2 = child.particles[self.rng.integers(len(child.particles))] if w.sum() <= 0 \
                 else child.particles[self.rng.choice(len(child.particles), p=w / w.sum())]
            r = self.m.reward(s, a.a, s2)
            total = r + self.gamma * self._simulate(s2, child, d - 1)
        node.N += 1; a.N += 1; a.Q += (total - a.Q) / a.N
        return total

    def _rollout(self, s, d):
        total, disc = 0.0, 1.0
        if hasattr(self.m, "rollout_reset"):
            self.m.rollout_reset()          # per-rollout state (e.g. a two-phase localize flag)
        for _ in range(d):
            if self.m.is_terminal(s):
                break
            a = self.m.rollout_action(s, self.rng)
            s2 = self.m.transition(s, a)
            total += disc * self.m.reward(s, a, s2)
            disc *= self.gamma; s = s2
        return total


# ─── sb3-style teacher wrapper (the oracle interface) ─────────────────────────

class POMCPOWTeacher:
    """Exposes .predict(obs, state, episode_start, deterministic) -> (action, state)
    so a POMCPOW planner is a drop-in replacement for a RecurrentPPO teacher.
    `state` carries (belief, last_action); reset on episode_start."""
    def __init__(self, model, **kw):
        self.planner = POMCPOW(model, **kw)

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        obs = np.asarray(obs, dtype=np.float32).flatten()
        start = state is None or (episode_start is not None and bool(np.asarray(episode_start).flat[0]))
        if start:
            belief = self.planner.initial_belief()
        else:
            belief, last_a = state
            belief = self.planner.update_belief(belief, last_a, obs)
        a = self.planner.plan(belief)
        return a.reshape(1, -1), (belief, a)


# ─── oracle adapter (history-query interface) ─────────

class _ReplayTeacher:
    """A `.predict`-compatible view whose action is a DETERMINISTIC FUNCTION OF THE
    OBSERVATION HISTORY.

    Why this is needed: distillation requires the teacher to be a function of the history.
    POMCPOWTeacher.predict plans with the planner's live, evolving RNG, so rolling the
    teacher out (as find_counterexample does) can return a different action than a
    membership query on the SAME history — the learner would then chase counterexamples
    it can never reproduce.  This view accumulates the history in `state` and delegates
    to PlannerOracle.get_actions, which replays from a fixed seed (and caches), so the
    CE rollouts and the table queries are consistent.

    Cost: replaying a length-t prefix each step makes an episode O(T^2) plans — keep
    max_ce_trajectories small for a planner oracle.
    """
    def __init__(self, oracle):
        self.oracle = oracle

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        o = tuple(float(x) for x in np.asarray(obs, dtype=float).ravel())
        start = state is None or (episode_start is not None
                                  and bool(np.asarray(episode_start).flat[0]))
        hist = (o,) if start else tuple(state) + (o,)
        a = self.oracle.get_actions([hist])[0]
        return np.asarray(a, dtype=np.float32).reshape(1, -1), hist


class PlannerOracle:
    """Mimics teacher.RNNOracle for a POMCPOW planner: get_actions(histories) and a
    .model exposing .predict(...).  Deterministic per history: the planner RNG is
    reset to a fixed seed before replaying each history, so OQ(w) is a function.
    `.model` is a replay view so that rollouts agree with queries (see _ReplayTeacher)."""
    def __init__(self, teacher: POMCPOWTeacher, obs_dim, act_dim, seed=0):
        self.teacher = teacher
        self._od, self._ad, self._seed = obs_dim, act_dim, seed
        self._cache = {}
        self.model = _ReplayTeacher(self)    # find_counterexample uses teacher.model.predict

    def get_actions(self, trajectories):
        out = np.zeros((len(trajectories), self._ad), dtype=np.float32)
        for i, traj in enumerate(trajectories):
            key = tuple(tuple(round(float(x), 4) for x in o) for o in traj)
            if key in self._cache:
                out[i] = self._cache[key]; continue
            self.teacher.planner.rng = np.random.default_rng(self._seed)  # determinism
            st, es = None, True
            a = np.zeros(self._ad, dtype=np.float32)
            seq = traj if len(traj) > 0 else [tuple([0.0] * self._od)]
            for o in seq:
                a, st = self.teacher.predict(np.asarray(o, np.float32), st, np.array([es]))
                es = False
            out[i] = np.asarray(a).flatten()
            self._cache[key] = out[i]
        return out
