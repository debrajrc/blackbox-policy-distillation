"""
statemachine.py — STATE-MACHINE SYNTHESIS baseline (Inala, Bastani, Tavares, Solar-Lezama,
"Synthesizing Programmatic Policies that Inductively Generalize", ICLR 2020), variant V1:
the paper's EM STUDENT applied to BLACK-BOX TEACHER ROLLOUTS.

Policy class (paper Sec. 3): K modes; mode m acts with an ACTION FUNCTION H_m from a grammar
  constant      o -> alpha
  proportional  o -> alpha0 * (o[i] - alpha1)        (= w*o[i] + b, one obs component i)
and leaves mode m1 for m2 when the SWITCHING CONDITION G_{m1}^{m2}(o) fires: a Boolean tree
over axis-aligned tests o[i] <= alpha / o[i] >= alpha (depth <= 2).  Action and switch are
both read off the CURRENT observation (paper Eq. 2).  This is an s-MA, so the verifier
certifies it exactly (the guards are axis-aligned boxes).

What is taken from the paper vs. what V1 adds:
  * PAPER: EM over the latent mode of each trajectory SEGMENT (Appendix A.2): the E-step
    weights a segment's mode by how well that mode's action function explains it AND by the
    probability that the mode's switching conditions fire exactly when the segment ends
    (Eq. 10); the M-step refits the action functions (Eq. 11) and, once per outer
    iteration, the switching conditions (Eq. 12) with the greedy tree search of Algorithm 1.
    Switching thresholds are probabilistic during learning (paper: Gaussian thresholds) and
    deterministic in the output policy.
  * V1 ADDS a SEGMENTATION FRONT-END.  The paper's teacher is a model-based trajectory
    optimiser that emits loop-free policies, i.e. trajectories that are ALREADY segmented.
    Our teacher is a black-box policy that emits one action per step, so we first split each
    rollout into segments that one grammar action function fits (optimal change-point DP,
    penalty beta per segment), then run the paper's student on those segments.

Simplifications (state them when reporting):
  1. Action-function likelihood = Gaussian residual of the segment's (obs, action) pairs under
     the mode's action function (a mixture of regressions), rather than a Gaussian over the
     segment's fitted parameters — per-segment parameter fits are ill-posed on short segments.
  2. Probabilistic thresholds use a logistic (not Gaussian-CDF) soft step of width tau, taken
     from the observation noise; AND/OR of tree leaves combine the soft tests as in a soft tree.
  3. Algorithm 1 keeps the best tree seen (and also scores the always-/never-fire trees), so a
     condition that never helps is dropped ("False edges are dropped", Fig. 1e).
  4. The start mode m_s is kept (its conditions G_s^m read the first observation and are learnt
     like any other, Alg. 1); it is compiled as the FSC's initial state, which acts as the
     dispatched mode at t=0 (Eq. 2).  There is no end mode m_e: episodes end with the env.

Black-box and query-free: only plain teacher rollouts (same data budget as QRC), so it
also runs on the POMCPOW planner.  Emits LEARN_STATS (status=statemachine, queries=0).
"""
import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier

from hidden_state_cluster import collect_rollouts, ClusteredFSC

_EPS = 1e-6


# ═══ 1. segmentation front-end (V1 only; the paper's teacher emits segments directly) ═══

def _segment_episode(O, A, grammar, beta, smax):
    """Optimal segmentation of one episode into at most `smax` segments (the paper's
    "maximum number of segments in a loop-free policy", App. B.2).  A segment's cost is the SSE
    of its best grammar fit — a constant, or (proportional grammar) an affine map of ANY single
    obs component, chosen per segment (the grammar's discrete parameter i).  The number of
    segments minimises  total SSE + beta * #segments.  Returns [(s, e)] half-open ranges."""
    T, adim = A.shape
    n = np.arange(T + 1)[None, :] - np.arange(T + 1)[:, None]          # n[s, e] = e - s
    valid = n > 0
    nn = np.where(valid, n, 1).astype(float)
    cy = np.vstack([np.zeros(adim), np.cumsum(A, 0)])
    cyy = np.vstack([np.zeros(adim), np.cumsum(A * A, 0)])
    Y = cy[None, :, :] - cy[:, None, :]; YY = cyy[None, :, :] - cyy[:, None, :]
    base = YY - Y * Y / nn[:, :, None]                                   # (T+1, T+1, adim)
    C = base.sum(2)
    if grammar == "proportional":
        for i in range(O.shape[1]):
            x = O[:, i]
            cx = np.concatenate([[0.0], np.cumsum(x)]); cxx = np.concatenate([[0.0], np.cumsum(x * x)])
            cxy = np.vstack([np.zeros(adim), np.cumsum(A * x[:, None], 0)])
            X = cx[None, :] - cx[:, None]; XX = cxx[None, :] - cxx[:, None]
            XY = cxy[None, :, :] - cxy[:, None, :]
            vx = XX - X * X / nn
            ok = (vx > 1e-12) & (n >= 2)
            cov = XY - X[:, :, None] * Y / nn[:, :, None]
            red = np.where(ok[:, :, None], cov * cov / np.where(ok, vx, 1.0)[:, :, None], 0.0)
            C = np.minimum(C, (base - red).sum(2))
    elif grammar == "affine":                    # UNRESTRICTED: affine in the FULL observation
        Z = np.hstack([O, np.ones((T, 1))]); p_ = Z.shape[1]
        czz = np.concatenate([np.zeros((1, p_, p_)), np.cumsum(Z[:, :, None] * Z[:, None, :], 0)])
        czy = np.concatenate([np.zeros((1, p_, adim)), np.cumsum(Z[:, :, None] * A[:, None, :], 0)])
        si, ei = np.nonzero(n >= p_ + 1)          # enough points to fit (otherwise: constant cost)
        ZZ = czz[ei] - czz[si]; ZY = czy[ei] - czy[si]
        lam = 1e-9 * (np.trace(ZZ, axis1=1, axis2=2) + 1.0)
        sol = np.linalg.solve(ZZ + lam[:, None, None] * np.eye(p_), ZY)
        red = (ZY * sol).sum((1, 2))             # explained SS of the fit (intercept column incl.)
        tot = (YY[si, ei]).sum(1)
        C[si, ei] = np.minimum(C[si, ei], tot - red)
    C = np.where(valid, np.maximum(C, 0.0), np.inf)
    # DP over the number of segments k = 1..smax
    best = C[0].copy(); args = []
    bestk = [best[T]]
    for _k in range(2, smax + 1):
        tot = best[:, None] + C                                           # (s, e)
        arg = tot.argmin(0); best = tot[arg, np.arange(T + 1)]
        args.append(arg); bestk.append(best[T])
    k_star = int(np.argmin(np.array(bestk) + beta * np.arange(1, smax + 1))) + 1
    segs, e = [], T
    for k in range(k_star, 1, -1):
        s_ = int(args[k - 2][e]); segs.append((s_, e)); e = s_
    segs.append((0, e))
    return segs[::-1], float(bestk[k_star - 1] + beta * k_star)


# ═══ 2. soft switching-condition trees (paper Sec. 3 grammar + Algorithm 1) ═══════════════

class _Tree:
    """Boolean tree: a leaf (bool) or a test (i, op, alpha) with a true- and a false-subtree."""
    def __init__(self, leaf=None, i=None, op=None, alpha=None, t=None, f=None, w=1.0):
        self.leaf, self.i, self.op, self.alpha, self.t, self.f = leaf, i, op, alpha, t, f
        self.w = w      # learnt threshold-width multiplier (the paper's per-threshold std, App. A)

    def psoft(self, O, tau):
        """soft() with this condition's LEARNT threshold width (tau * w)."""
        return self.soft(O, tau * self.w)

    def n_tests(self):
        return 0 if self.leaf is not None else 1 + self.t.n_tests() + self.f.n_tests()

    def soft(self, O, tau):
        """P(fire) per row of O, thresholds blurred by a logistic of width tau[i]."""
        if self.leaf is not None:
            return np.full(len(O), 1.0 if self.leaf else 0.0)
        z = (O[:, self.i] - self.alpha) / tau[self.i]
        s = 1.0 / (1.0 + np.exp(np.clip(z if self.op == "<=" else -z, -50, 50)))
        return s * self.t.soft(O, tau) + (1.0 - s) * self.f.soft(O, tau)

    def hard(self, O):
        if self.leaf is not None:
            return np.full(len(O), bool(self.leaf))
        m = O[:, self.i] <= self.alpha if self.op == "<=" else O[:, self.i] >= self.alpha
        return np.where(m, self.t.hard(O), self.f.hard(O))

    def leaves(self):
        if self.leaf is not None:
            return [self]
        return self.t.leaves() + self.f.leaves()

    def leaf_boxes(self, lo, hi):
        """(leaf, lo, hi) for every leaf, in leaves() order: the box of obs reaching it."""
        if self.leaf is not None:
            return [(self, lo, hi)]
        lt, ht, lf, hf = lo.copy(), hi.copy(), lo.copy(), hi.copy()
        if self.op == "<=":
            ht[self.i] = min(ht[self.i], self.alpha); lf[self.i] = max(lf[self.i], self.alpha)
        else:
            lt[self.i] = max(lt[self.i], self.alpha); hf[self.i] = min(hf[self.i], self.alpha)
        return self.t.leaf_boxes(lt, ht) + self.f.leaf_boxes(lf, hf)

    def copy(self):
        if self.leaf is not None:
            return _Tree(leaf=self.leaf)
        return _Tree(i=self.i, op=self.op, alpha=self.alpha, t=self.t.copy(), f=self.f.copy(),
                     w=self.w)

    def thresholds(self):
        if self.leaf is not None:
            return []
        return [(self.i, self.alpha)] + self.t.thresholds() + self.f.thresholds()

    def __repr__(self):
        if self.leaf is not None:
            return "Switch" if self.leaf else "Stay"
        return f"(o[{self.i}]{self.op}{self.alpha:.3f} ? {self.t} : {self.f})"


def _switch_weights(fw, nw, step_seg, is_end, seg_last):
    """Per-step weights for paper Eq. (12), so each candidate tree is scored by a dot product:
         objective = sum_t A_t log(1-g_t) + B_t log g_t
    A segment that switches FIRES at its last step (weight fw on log g there, on log(1-g)
    before); every segment must NOT fire within it (weight nw on log(1-g)), a censored
    (episode-final) segment excluding its final step."""
    f = fw[step_seg]; n = nw[step_seg]; last = seg_last[step_seg]
    A = f * (~is_end) + n * ~(is_end & last)
    B = f * is_end
    return A, B


def _switch_objective(g, A, B):
    return float(A @ np.log(np.clip(1 - g, _EPS, 1 - _EPS)) + B @ np.log(np.clip(g, _EPS, 1 - _EPS)))


WIDTHS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)   # candidate threshold widths, x the base tau


def _refine(tree, s0, score, cand, passes=2):
    """Re-optimise EVERY threshold of the tree, one coordinate at a time (the paper computes the
    thresholds by numerical optimisation).  Greedy growth alone freezes the first threshold where the
    depth-1 step left it — e.g. a switch that needs 'omega<=-0.6 AND theta>=3' gets stuck at a
    degenerate omega<=-6 because neither test is good on its own."""
    best = s0
    for _ in range(passes):
        improved = False
        nodes = []
        stack = [tree]
        while stack:
            n = stack.pop()
            if n.leaf is None:
                nodes.append(n); stack += [n.t, n.f]
        for n in nodes:
            a0, w0 = n.alpha, tree.w
            for a in cand[n.i]:
                n.alpha = float(a)
                sc = score(tree)
                if sc > best + 1e-9:
                    best, a0, w0, improved = sc, n.alpha, tree.w, True
            n.alpha = a0; tree.w = w0
        if not improved:
            break
    return tree, best


def _learn_switch(O, tau, A, B, max_tests, cand):
    """Algorithm 1: grow the tree greedily, one leaf -> test replacement at a time, keeping the
    best tree (by Eq. 12) seen; the always-fire and never-fire trees are scored too.
    Each candidate's threshold WIDTH is fitted too (the paper fits a mean AND a std per threshold,
    App. A): with a fixed sharp width, a slightly mistimed but consistent condition loses to
    'never switch', because every premature step costs as much as one missed switch."""
    def score(tree):
        if tree.leaf is not None:
            return _switch_objective(tree.soft(O, tau), A, B)
        best_s, best_w = -np.inf, 1.0
        for w in WIDTHS:
            s_ = _switch_objective(tree.soft(O, tau * w), A, B)
            if s_ > best_s:
                best_s, best_w = s_, w
        tree.w = best_w
        return best_s
    # the paper fits threshold MEANS continuously; a fixed quantile grid can miss the true
    # boundary (e.g. omega = 0 on a range of +-8), so also offer the obs values at the steps
    # where the switch is observed to fire (weight B) — the exact data-supported boundaries
    fire = B > 0.5 * B.max() if B.size and B.max() > 0 else np.zeros(len(B), bool)
    if fire.any():
        cand = [np.unique(np.concatenate([cand[i], np.quantile(O[fire, i], np.linspace(0, 1, 9))]))
                for i in range(O.shape[1])]
    pen = float(np.log(max(len(O), 2)))
    best_tree = _Tree(leaf=False); best = score(best_tree)
    cur = _Tree(leaf=True); cur_s = score(cur)
    if cur_s > best:
        best_tree, best = cur, cur_s
    stale = 0
    while cur.n_tests() < max_tests and stale < 2:   # stop after 2 steps without a BIC gain
        step_best, step_tree = -np.inf, None
        boxes = cur.leaf_boxes(np.full(O.shape[1], -np.inf), np.full(O.shape[1], np.inf))
        for li, (_leaf, lo, hi) in enumerate(boxes):
            for i in range(O.shape[1]):
                # a new test must genuinely split this leaf's interval (no empty/redundant bands)
                ci = cand[i][(cand[i] > lo[i] + 2 * tau[i]) & (cand[i] < hi[i] - 2 * tau[i])]
                for op in ("<=", ">="):
                    for a in ci:
                        tree = cur.copy()
                        tgt = tree.leaves()[li]
                        tgt.leaf, tgt.i, tgt.op, tgt.alpha = None, i, op, float(a)
                        tgt.t, tgt.f = _Tree(leaf=True), _Tree(leaf=False)
                        s = score(tree)
                        if s > step_best:
                            step_best, step_tree = s, tree
        if step_tree is None:
            break
        step_tree, step_best = _refine(step_tree, step_best, score, cand)
        cur, cur_s = step_tree, step_best
        # keep a deeper tree only if it pays for its parameters: BIC, log N per test (a threshold
        # mean and std, 2 params x 0.5 log N).  Without it a spurious 2nd test that shaves ~0.01
        # off the soft objective of a perfectly separable switch is kept and breaks generalisation
        if cur_s - pen * cur.n_tests() > best - pen * best_tree.n_tests():
            best_tree, best = cur, cur_s; stale = 0
        else:
            stale += 1
    return best_tree


# ═══ 3. action functions (paper grammar) ════════════════════════════════════════════════

def _fit_action(O, A, w, grammar, gvar=None, ridge=0.01):
    """Weighted fit of one mode's action function from the grammar.  Returns (i, coef, intercept)
    with a = coef*o[i] + intercept; 'constant' has coef = 0.  For 'proportional' the component i
    is the grammar's discrete parameter: pick the one with the smallest weighted SSE.  The gain is
    ridge-shrunk (penalty ridge * weight * global variance of o[i]) so a mode that saw almost no
    spread in o[i] cannot fit an exploding gain."""
    sw = w.sum(); adim = A.shape[1]
    if sw < 1e-12:
        return (-1, np.zeros((adim, O.shape[1])), A.mean(0)) if grammar == "affine" else \
               (0, np.zeros(adim), A.mean(0))
    my = (w[:, None] * A).sum(0) / sw
    if grammar == "affine":                       # UNRESTRICTED: a = W o + b (all components)
        mx = (w[:, None] * O).sum(0) / sw
        Xc = O - mx; Yc = A - my
        gv = gvar if gvar is not None else O.var(0)
        M = (Xc * w[:, None]).T @ Xc + np.diag(ridge * sw * gv + 1e-12)
        Wt = np.linalg.solve(M, (Xc * w[:, None]).T @ Yc)          # (odim, adim)
        return -1, Wt.T, my - mx @ Wt
    best = (float((w[:, None] * (A - my) ** 2).sum()), 0, np.zeros(adim), my)
    if grammar == "proportional":
        for i in range(O.shape[1]):
            x = O[:, i]; mx = (w * x).sum() / sw
            vx = (w * (x - mx) ** 2).sum()
            if vx < 1e-12:
                continue
            reg = ridge * sw * (gvar[i] if gvar is not None else x.var())
            k = (w[:, None] * (x - mx)[:, None] * (A - my)).sum(0) / (vx + reg)
            b = my - k * mx
            sse = float((w[:, None] * (A - (x[:, None] * k + b)) ** 2).sum())
            if sse < best[0]:
                best = (sse, i, k, b)
    return best[1], best[2], best[3]


def _predict(O, i, c, b):
    """Action of one mode on rows O: proportional (component i) or full affine (i = -1)."""
    if i < 0:
        return O @ np.asarray(c).T + b
    return O[:, i][:, None] * c + b


def _affine_regressor(coef, intercept, i, odim):
    """An sklearn LinearRegression that computes a = coef*o[i] + intercept exactly, so the
    shared FSC container, the verifier (corner bounds are exact for affine maps) and the
    --print-fsc pretty-printer all treat it like any other linear action map."""
    r = LinearRegression()
    if i < 0:                                     # full affine map (affine grammar)
        W = np.asarray(coef, float).reshape(-1, odim)
        r.coef_ = W if W.shape[0] > 1 else W[0]
        r.intercept_ = intercept if W.shape[0] > 1 else float(np.ravel(intercept)[0])
        r.n_features_in_ = odim
        return r
    W = np.zeros((len(coef), odim)); W[:, i] = coef
    r.coef_ = W if len(coef) > 1 else W[0]
    r.intercept_ = intercept if len(coef) > 1 else float(intercept[0])
    r.n_features_in_ = odim
    return r


# ═══ 4. the distiller ═══════════════════════════════════════════════════════════════════

class DistillTimeout(Exception):
    """Raised when state-machine distillation exceeds its wall-clock budget."""


def _check(deadline):
    if deadline is not None and time.time() > deadline:
        raise DistillTimeout


def fit_state_machine(OBS, ACT, SEGS, K, grammar, tau, arange, gvar, rng, max_tests=2,
                      em_inner=15, em_outer=4, restarts=4, n_cand=24, deadline=None):
    """The paper's STUDENT (Sec. 4.3 + App. A): EM over the latent mode of each trajectory
    segment.  OBS/ACT: stacked per-step data; SEGS: [(s, e, is_first, is_last)] global half-open
    ranges (consecutive segments of an episode are adjacent).  Returns the learnt machine as a
    dict (modes, action functions, switching conditions, start dispatch)."""
    Tn, odim = OBS.shape; adim = ACT.shape[1]
    nS = len(SEGS)
    step_seg = np.empty(Tn, int)
    for k, (s, e, _, _) in enumerate(SEGS):
        step_seg[s:e] = k
    nxt = np.array([k + 1 if not SEGS[k][3] else -1 for k in range(nS)])   # successor in episode
    # per-step flags for Eq. (10)/(12): a segment that switches fires at its LAST step; a
    # segment that ends with the episode is censored (never observed to switch)
    is_end = np.zeros(Tn, bool)
    for (s, e, _, _) in SEGS:
        is_end[e - 1] = True
    seg_last = np.array([last for (_, _, _, last) in SEGS])
    Kc = int(min(K, nS))
    # start mode m_s (paper Fig. 1e): its switching conditions G_s^m read the FIRST observation
    # of an episode and dispatch to the first real mode
    first_seg = np.array([k for k, (_, _, is_first, _) in enumerate(SEGS) if is_first])
    O0 = OBS[[SEGS[k][0] for k in first_seg]]
    # candidate thresholds for Algorithm 1: quantiles of each obs component
    cand = [np.unique(np.quantile(OBS[:, i], np.linspace(0.02, 0.98, n_cand))) for i in range(odim)]

    def run(restart_seed):
        # init: k-means on each segment's own best fit
        feat = []
        for (s, e, _, _) in SEGS:
            i_, k_, b_ = _fit_action(OBS[s:e], ACT[s:e], np.ones(e - s), grammar, gvar=gvar)
            feat.append(np.concatenate([ACT[s:e].mean(0), np.ravel(k_)]))
        feat = np.asarray(feat)
        lab = KMeans(n_clusters=Kc, n_init=5, random_state=restart_seed).fit(
            (feat - feat.mean(0)) / (feat.std(0) + 1e-9)).labels_
        post = np.eye(Kc)[lab]
        G = [[None] * Kc for _ in range(Kc)]                  # switching conditions, per (m1, m2)
        Gs = [None] * Kc                                      # start-mode conditions G_s^m
        coefs = intercepts = sig2 = comps = None
        ll_total = -np.inf
        for outer in range(em_outer):
            for _inner in range(em_inner):
                _check(deadline)
                # ---- M-step, Eq. (11): action functions (weighted by segment posteriors)
                coefs, intercepts, sig2, comps = [], [], [], []
                for m in range(Kc):
                    w = post[step_seg, m]
                    i_, c_, b_ = _fit_action(OBS, ACT, w, grammar, gvar=gvar)
                    comps.append(i_)
                    res = ACT - _predict(OBS, i_, c_, b_)
                    s2 = (w[:, None] * res ** 2).sum() / max(w.sum() * adim, 1e-9)
                    coefs.append(c_); intercepts.append(b_)
                    sig2.append(max(s2, (0.05 * arange.mean()) ** 2))
                # ---- E-step, Eq. (10): action likelihood x switch-timing likelihood
                ll = np.zeros((nS, Kc))
                for m in range(Kc):
                    res = ACT - _predict(OBS, comps[m], coefs[m], intercepts[m])
                    lstep = -0.5 * (res ** 2).sum(1) / sig2[m] - 0.5 * adim * np.log(2 * np.pi * sig2[m])
                    ll[:, m] = np.bincount(step_seg, weights=lstep, minlength=nS)
                    if outer > 0:                              # conditions exist after 1st outer pass
                        h = 1.0 - np.prod([1.0 - G[m][m2].psoft(OBS, tau)
                                           for m2 in range(Kc) if m2 != m and G[m][m2] is not None]
                                          or [np.ones(Tn)], axis=0)
                        lh = np.log(np.clip(h, _EPS, 1 - _EPS)); l1h = np.log(np.clip(1 - h, _EPS, 1 - _EPS))
                        contrib = np.where(is_end, np.where(seg_last[step_seg], 0.0, lh), l1h)
                        ll[:, m] += np.bincount(step_seg, weights=contrib, minlength=nS)
                if outer > 0:                                  # start-mode dispatch, first segments
                    gs = np.array([Gs[m].psoft(O0, tau) if Gs[m] is not None else np.ones(len(O0))
                                   for m in range(Kc)]).T + _EPS
                    ll[first_seg] += np.log(gs / gs.sum(1, keepdims=True))
                mx = ll.max(1, keepdims=True)
                post = np.exp(ll - mx); post /= post.sum(1, keepdims=True)
                ll_total = float((mx[:, 0] + np.log(np.exp(ll - mx).sum(1))).sum())
            # ---- M-step, Eq. (12): switching conditions, once per outer iteration (Alg. 1)
            pn = np.vstack([post, np.zeros((1, Kc))])[nxt]   # successor posteriors (0 if none)
            for m1 in range(Kc):
                for m2 in range(Kc):
                    if m1 == m2:
                        continue
                    _check(deadline)
                    fw = post[:, m1] * pn[:, m2]; nw = post[:, m1] * (1.0 - pn[:, m2])
                    if fw.sum() < 1e-6:                        # never observed m1 -> m2: Eq. (12) is
                        G[m1][m2] = _Tree(leaf=False)          # maximised by never firing (exactly)
                        continue
                    A, B = _switch_weights(fw, nw, step_seg, is_end, seg_last)
                    live = (A > 0) | (B > 0)                   # zero-weight steps add 0 to Eq. (12)
                    G[m1][m2] = _learn_switch(OBS[live], tau, A[live], B[live], max_tests, cand)
            # start-mode conditions: G_s^m should fire on o_0 iff the first segment is in mode m
            for m in range(Kc):
                _check(deadline)
                pf = post[first_seg, m]
                Gs[m] = _learn_switch(O0, tau, 1.0 - pf, pf, max_tests, cand)
        return ll_total, post, coefs, intercepts, comps, sig2, G, Gs

    best = None
    for r in range(restarts):
        out = run(int(rng.integers(0, 1_000_000)))
        if best is None or out[0] > best[0]:
            best = out
    ll_total, post, coefs, intercepts, comps, sig2, G, Gs = best

    # -- the deterministic machine: live edges, priorities, start dispatch --
    hard = post.argmax(1)
    used = sorted(set(hard.tolist()))
    first_modes = hard[first_seg]
    # tie-break among simultaneously firing conditions: most frequently observed transition first
    trans = np.zeros((Kc, Kc))
    for k in range(nS):
        if nxt[k] >= 0 and hard[k] != hard[nxt[k]]:
            trans[hard[k], hard[nxt[k]]] += 1
    conds = {}
    for q in used:
        c = [(m2, G[q][m2]) for m2 in used
             if m2 != q and G[q][m2] is not None and G[q][m2].leaf is not False]
        c.sort(key=lambda x: (-trans[q, x[0]], x[0]))
        conds[q] = c
    # start dispatch: priority = how often each mode opens an episode; default = the most frequent
    freq = np.bincount(first_modes, minlength=Kc)
    s_order = [m for m in np.argsort(-freq, kind="stable") if m in used]
    s_default = s_order[0]
    s_conds = [(m, Gs[m]) for m in s_order[1:] if Gs[m] is not None and Gs[m].leaf is not False]
    return dict(grammar=grammar, odim=odim, adim=adim, Kc=Kc, used=used, coefs=coefs,
                intercepts=intercepts, comps=comps, sig2=sig2, conds=conds, s_default=s_default,
                s_conds=s_conds, ll_total=ll_total, nS=nS, tau=tau)


# --- executing the machine (paper Eq. 2) -------------------------------------------------

def sm_action(sm, q, o):
    return _predict(np.asarray(o, float).reshape(1, -1), sm["comps"][q], sm["coefs"][q],
                    sm["intercepts"][q])[0]


def _first_fire(conds, o, default):
    O = np.asarray(o, float).reshape(1, -1)
    for (m2, tr) in conds:
        if tr.hard(O)[0]:
            return m2
    return default


def sm_next(sm, q, o, conds=None):
    return _first_fire(sm["conds"][q] if conds is None else conds, o, q)


def sm_dispatch(sm, o, s_conds=None):
    return _first_fire(sm["s_conds"] if s_conds is None else s_conds, o, sm["s_default"])


def compile_fsc(sm, OBS, seed, rng):
    """The deterministic machine -> ClusteredFSC, with EXACT decision-tree guards (so the
    verifier's leaf-box extraction reproduces the switching conditions identically)."""
    odim, used, conds = sm["odim"], sm["used"], sm["conds"]
    coefs, intercepts, comps = sm["coefs"], sm["intercepts"], sm["comps"]
    amaps = {q: (("constant", intercepts[q].astype(float)) if sm["grammar"] == "constant"
                 else ("sklearn", _affine_regressor(coefs[q], intercepts[q], comps[q], odim)))
             for q in used}

    def route(q, Pts):                                     # Eq. (2): next mode from mode q on o
        out = np.full(len(Pts), q); done = np.zeros(len(Pts), bool)
        for (m2, tr) in conds[q]:
            f = tr.hard(Pts) & ~done
            out[f] = m2; done |= f
        return out

    def dispatch(Pts):
        out = np.full(len(Pts), sm["s_default"]); done = np.zeros(len(Pts), bool)
        for (m, tr) in sm["s_conds"]:
            f = tr.hard(Pts) & ~done
            out[f] = m; done |= f
        return out

    partition_rules, id_to_label, action_maps = {}, {}, {}
    lab_ctr = [0]

    def compile_state(sid, label_fn, trees):
        """Exact decision tree over obs for a routing function label_fn(Pts)->(act_mode, next).
        Samples sit just either side of every threshold, so every leaf box is exact."""
        vals = []
        for d in range(odim):
            th = sorted({round(a, 12) for tr in trees for (i, a) in tr.thresholds() if i == d})
            v = [-1e6, 1e6]
            for a in th:
                e_ = 1e-7 * (1.0 + abs(a)); v += [a - e_, a + e_]
            vals.append(np.array(sorted(v)))
        grid = np.array(np.meshgrid(*vals, indexing="ij")).reshape(odim, -1).T
        pairs = label_fn(grid)
        key2lab = {}
        for pr in sorted(set(pairs)):
            key2lab[pr] = lab_ctr[0]
            am, nq = pr
            id_to_label[lab_ctr[0]] = (int(nq), tuple(map(float, np.atleast_1d(
                amaps[am][1] if amaps[am][0] == "constant" else intercepts[am]))))
            lab_ctr[0] += 1
        action_maps[sid] = {key2lab[pr]: amaps[pr[0]] for pr in key2lab}
        y = np.array([key2lab[pr] for pr in pairs])
        if len(key2lab) == 1:
            partition_rules[sid] = int(y[0]); return
        dt = DecisionTreeClassifier(random_state=seed).fit(grid, y)
        probe = np.column_stack([rng.uniform(OBS[:, d].min() - 1, OBS[:, d].max() + 1, 4000)
                                 for d in range(odim)])
        agree = (dt.predict(probe) == np.array([key2lab[pr] for pr in label_fn(probe)])).mean()
        if agree < 0.9999:
            print(f"  [statemachine] WARNING state {sid}: guard tree matches on {100*agree:.2f}%")
        partition_rules[sid] = dt

    for q in used:                                         # mode q: act H_q, switch by G_q
        compile_state(q, lambda P, q=q: list(zip([q] * len(P), route(q, P).tolist())),
                      [tr for (_, tr) in conds[q]])
    q_s = sm["Kc"]                                         # start state m_s: dispatch, then act as
    compile_state(q_s,                                     # the chosen mode (Eq. 2 at n=0)
                  lambda P: [(int(m), int(route(int(m), P[j:j + 1])[0]))
                             for j, m in enumerate(dispatch(P))],
                  [tr for (_, tr) in sm["s_conds"]] + [tr for q in used for (_, tr) in conds[q]])
    return ClusteredFSC(q_s, partition_rules, id_to_label, action_maps)


def describe(sm):
    lines = [f"    m_s: -> m{sm['s_default']} by default" + "".join(
        f"\n       -> m{m} if {tr}" for (m, tr) in sm["s_conds"])]
    for q in sm["used"]:
        af = (f"a={sm['intercepts'][q].round(3).tolist()}" if sm["grammar"] == "constant" else
              f"a={np.round(sm['coefs'][q], 3).tolist()}@o+{sm['intercepts'][q].round(3).tolist()}"
              if sm["comps"][q] < 0 else
              f"a={sm['coefs'][q].round(3).tolist()}*o[{sm['comps'][q]}]"
              f"+{sm['intercepts'][q].round(3).tolist()}")
        lines.append(f"    m{q}: {af}" + "".join(f"\n       -> m{m2} if {tr}"
                                                   for (m2, tr) in sm["conds"][q]))
    return "\n".join(lines)


def distill_statemachine(model, make_env, K=3, n_episodes=60, H=200, seed=0,
                         action_map="constant", obs_sigma=None, seg_eta=0.25, max_segments=10,
                         max_tests=2, em_inner=15, em_outer=4, restarts=4, n_cand=24,
                         time_budget=None, grammar=None, dagger_rounds=0, eval_episodes=0,
                         gamma=1.0, verbose=True):
    """V1.  model: .predict (black-box teacher; rollouts only).  K = number of modes (paper: 2-4).
    action_map 'constant' -> constant grammar; 'linear' -> proportional grammar (component chosen
    per action function).  seg_eta: segment penalty beta = (seg_eta * action range)^2.
    UNRESTRICTED variant (ablation, not the paper): grammar='affine' -> every action function is
    affine in the FULL observation (as QRC's maps); max_tests > 2 -> switching conditions are
    decision trees of any size (axis-aligned tests on any component, grown greedily and kept by
    BIC, as before)."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    if grammar is None or grammar == "paper":
        grammar = "proportional" if action_map == "linear" else "constant"
    _X, OBS, ACT, EP, _dim, adim = collect_rollouts(model, make_env, n_episodes, H, seed,
                                                    need_hidden=False)
    OBS = np.asarray(OBS, float); ACT = np.asarray(ACT, float)
    Tn, odim = OBS.shape
    arange = np.maximum(ACT.max(0) - ACT.min(0), 1e-6)
    beta = float(((seg_eta * arange) ** 2).sum())
    osd = OBS.std(0) + 1e-9
    gvar = OBS.var(0)
    tau = np.maximum(float(obs_sigma or 0.0), 0.02 * osd)     # threshold uncertainty per obs dim

    # -- 1) segment every episode (at most max_segments pieces, like a loop-free policy) --
    def _segment(EPs):
        out = []
        for (s0, e0) in EPs:
            ss, _c = _segment_episode(OBS[s0:e0], ACT[s0:e0], grammar, beta, max_segments)
            out += [(s0 + a, s0 + b, (a == 0), (s0 + b == e0)) for (a, b) in ss]
        return out
    SEGS = _segment(EP)
    # -- 2) the paper's EM student, 3) exact FSC --
    deadline = None if not time_budget else t0 + float(time_budget)

    def _fit():
        sm_ = fit_state_machine(OBS, ACT, SEGS, K, grammar, tau, arange, gvar, rng,
                                max_tests=max_tests, em_inner=em_inner, em_outer=em_outer,
                                restarts=restarts, n_cand=n_cand, deadline=deadline)
        fsc_ = compile_fsc(sm_, OBS, seed, rng)
        if verbose:
            print(f"  [statemachine] grammar={grammar}  max_tests={max_tests}  K={K} (used {len(sm_['used'])})  "
                  f"segments={sm_['nS']} over {len(EP)} episodes  beta={beta:.4f}  "
                  f"loglik={sm_['ll_total']:.1f}")
            print(describe(sm_))
        return fsc_
    try:
        fsc = _fit()
    except DistillTimeout:
        print(f"  [statemachine] DISTILL TIMEOUT after {time.time() - t0:.0f}s "
              f"(budget {float(time_budget):g}s, K={K})")
        print(f"LEARN_STATS iterations=0 status=timeout Q=0 time={time.time() - t0:.1f} "
              f"queries=0 query_steps={Tn} ce_steps=0")
        return None
    if dagger_rounds <= 0:
        dt_s = time.time() - t0
        print(f"LEARN_STATS iterations={em_outer} status=statemachine Q={len(fsc.partition_rules)} "
              f"time={dt_s:.1f} queries=0 query_steps={Tn} ce_steps=0")
        return fsc

    # -- PSM†+CE (not in Inala et al.): QRC's counterexample rounds.  Roll out the compiled machine,
    #    query the teacher along the student's trajectories, segment those episodes the same way,
    #    re-run EM on all segments; deploy the round with the best validation return.
    from dagger_fsc import fsc_rollout_teacher_label, validate
    query_steps, ce_total, trace, best = Tn, 0, [], None
    for r in range(dagger_rounds + 1):
        if r > 0:
            o2, a2, _h, ep2, nst, nce = fsc_rollout_teacher_label(
                fsc, model, make_env, n_episodes, H, seed + 1000 * r, need_hidden=False)
            query_steps += nst; ce_total += nce
            off = len(OBS)
            OBS = np.vstack([OBS, np.asarray(o2, float)]); ACT = np.vstack([ACT, np.asarray(a2, float)])
            new_ep = [(s_ + off, e_ + off) for (s_, e_) in ep2]
            EP = list(EP) + new_ep
            SEGS += _segment(new_ep)
            if verbose:
                print(f"    [statemachine] CE round {r}: queried teacher {nst} steps ({nce} disagreements)")
            try:
                fsc = _fit()
            except DistillTimeout:                      # out of budget: deploy the best round so far
                print(f"  [statemachine] budget reached in CE round {r}: keeping the best earlier round")
                break
        mret, sret = validate(fsc, make_env, H, gamma, eval_episodes or 100)
        trace.append((r, len(fsc.partition_rules), mret, sret))
        if verbose:
            print(f"    [statemachine] round {r}  |Q|={len(fsc.partition_rules)}  validation return = {mret:.3f} ± {sret:.3f}")
        if best is None or mret > best[0]:
            best = (mret, fsc)
    dt_s = time.time() - t0
    print(f"LEARN_STATS iterations={len(trace)} status=statemachine Q={len(best[1].partition_rules)} "
          f"time={dt_s:.1f} queries=0 query_steps={query_steps} ce_steps={ce_total}")
    print("PSM_DAGGER_TRACE " + " ; ".join(f"r{r}:Q={q}:ret={m:.3f}±{sd_:.3f}" for (r, q, m, sd_) in trace))
    return best[1]
