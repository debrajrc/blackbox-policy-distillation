"""
fsc_verify_grid.py — generic pessimistic-IMDP certificate for distilled FSCs.

Works for continuous-state POMDPs with:
  * continuous state dims (1 or 2), optional ONE discrete hidden mode (e.g. m∈{±1}),
  * a deterministic plant  s' = f(s, a)  (mode fixed),
  * a Gaussian observation channel  o = h(s) + N(0, σ² I)   (obs dim 1 or 2),
  * a bounded reward  r(s).

It grids the continuous state, forms the product (state-cell × mode × FSC memory q),
extracts the FSC's decision branches (obs-box → action-box → next-q) from the
partition trees, bounds the branch probabilities via the Gaussian obs channel, and
runs a sound pessimistic value iteration.  The branches PARTITION observation space,
so per-cell branch probabilities sum to 1 (no tail term needed).

An `EnvSpec` supplies the env-specific pieces (see bench_specs.py).
"""
import itertools
import math
import os
import time
import numpy as np
from scipy.stats import norm


# ─── env-spec container ───────────────────────────────────────────────────────

class EnvSpec:
    """
    name        : str
    cont_bounds : list[(lo,hi)]         continuous state dims (len 1 or 2)
    modes       : list or None          discrete hidden-mode values (e.g. [-1,1]) or None
    obs_dim     : int                   1 or 2
    obs_sigma   : float                 isotropic observation-noise std
    action_dim  : int
    gamma       : float
    obs_mean(cont_vec, mode) -> np.array(obs_dim)      h(s)
    obs_special : list[list[float]]     per cont-dim extra eval points (peaks/kinks), e.g. [[0.0]]
    dynamics(cont_vec, mode, act_vec) -> cont_vec'     deterministic
    reward(cont_vec, mode) -> float
    init_weight(cont_box, mode) -> float               initial-belief mass on the cell
    obs_range   : list[(lo,hi)]         per obs-dim probing range for branch extraction
    """
    def __init__(self, **kw):
        self.__dict__.update(kw)
        if self.modes is None:
            self.modes = [None]
        # dyn_special: per-cont-dim extra eval points for the (possibly nonlinear)
        # dynamics successor bound (e.g. sin/cos extrema); dyn_pad: sound safety pad.
        self.dyn_special = getattr(self, "dyn_special", self.obs_special)
        self.dyn_pad = getattr(self, "dyn_pad", 0.0)
        self.default_cw = getattr(self, "default_cw", None)


# ─── Gaussian helper ──────────────────────────────────────────────────────────

def _g1(mu, sigma, lo, hi):
    if sigma < 1e-12:
        return 1.0 if lo <= mu < hi else 0.0
    return float(norm.cdf((hi - mu) / sigma) - norm.cdf((lo - mu) / sigma))


def _g1_bounds(mu_lo, mu_hi, sig_lo, sig_hi, lo, hi):
    """Sound [min,max] of the 1-D Gaussian box-probability g1(mu,sig,lo,hi) as (mu,sig) range
    over [mu_lo,mu_hi]×[sig_lo,sig_hi].  For fixed sig, g1 peaks at mu=box-centre and decays
    monotonically away, so its max over mu is at the centre (clipped into range) and its min
    at a mu-endpoint; for fixed mu it is monotone in sig (endpoints).  Evaluating the centre-mu
    and both mu-endpoints at both sig-endpoints therefore brackets g1 exactly."""
    mu_c = min(max(0.5 * (lo + hi), mu_lo), mu_hi)     # in-range mu nearest the box centre
    vals = [_g1(m, s, lo, hi) for m in (mu_lo, mu_hi, mu_c) for s in (sig_lo, sig_hi)]
    return min(vals), max(vals)


# ─── state grid ───────────────────────────────────────────────────────────────

def make_cont_cells(cont_bounds, cell_width):
    """Product grid of the continuous dims; each cell is a flat box tuple
    (d0_lo,d0_hi, d1_lo,d1_hi, ...).  cell_width may be a scalar or a per-dim list
    (needed when dims have very different scales, e.g. position vs velocity)."""
    cws = cell_width if isinstance(cell_width, (list, tuple)) else [cell_width] * len(cont_bounds)
    axes = []
    for (lo, hi), cw in zip(cont_bounds, cws):
        edges = [lo]
        x = lo
        while x < hi - 1e-9:
            x = min(x + cw, hi)
            edges.append(x)
        axes.append([(edges[i], edges[i + 1]) for i in range(len(edges) - 1)])
    # N-D product, flattened per cell (was hardcoded to <=2 dims; see _cell_corners).
    return [tuple(v for iv in combo for v in iv) for combo in itertools.product(*axes)]


def _grid_edges(cont_bounds, cell_width):
    """Per-dim cell edges, identical to make_cont_cells' construction."""
    cws = cell_width if isinstance(cell_width, (list, tuple)) else [cell_width] * len(cont_bounds)
    out = []
    for (lo, hi), cw in zip(cont_bounds, cws):
        e = [lo]; x = lo
        while x < hi - 1e-9:
            x = min(x + cw, hi); e.append(x)
        out.append(np.asarray(e, float))
    return out


def _spec_edges(spec, cell_width):
    """_grid_edges plus spec.grid_breaks (per dim): points that MUST be cell edges, e.g. a goal
    threshold (so no cell straddles a terminal boundary) or a split of the initial distribution.
    An existing edge within 1e-6 of a cell width of a break is moved onto it (no slivers)."""
    edges = _grid_edges(spec.cont_bounds, cell_width)
    brk = getattr(spec, "grid_breaks", None)
    if not brk:
        return edges
    out = []
    for d, e in enumerate(edges):
        e = list(e)
        cw = (e[-1] - e[0]) / max(len(e) - 1, 1)
        for b in (brk[d] if d < len(brk) else []):
            b = float(b)
            if not (e[0] < b < e[-1]):
                continue
            j = int(np.argmin(np.abs(np.asarray(e) - b)))
            if abs(e[j] - b) < 1e-6 * cw:
                e[j] = b
            else:
                e.append(b)
        out.append(np.asarray(sorted(set(e)), float))
    return out


def grid_cell_index(cont_bounds, cell_width):
    """idx(lo, hi) -> flat indices (make_cont_cells order) of the cells a successor box meets.
    Cells are HALF-OPEN [e_j, e_j+1) except the last, which is closed at the domain's upper
    bound; the box is clamped into the domain (every spec's dynamics clips the state there).
    Replaces the old O(N) scan, whose strict test matched NO cell for a point successor on the
    upper boundary (e.g. x'=1.0 after clipping into a wall) and then silently used cell 0."""
    return _edges_index(_grid_edges(cont_bounds, cell_width))


def _edges_index(edges):
    """grid_cell_index for explicit (possibly NON-uniform) per-dim edges."""
    shape = [len(e) - 1 for e in edges]

    def idx(lo, hi):
        per = []
        for d, e in enumerate(edges):
            n = shape[d]
            l = min(max(float(lo[d]), e[0]), e[-1]); h = min(max(float(hi[d]), e[0]), e[-1])
            j0 = min(max(int(np.searchsorted(e, l, "right")) - 1, 0), n - 1)
            j1 = min(max(int(np.searchsorted(e, h, "right")) - 1, 0), n - 1)
            per.append(np.arange(j0, max(j0, j1) + 1))
        flat = np.ravel_multi_index(np.meshgrid(*per, indexing="ij"), shape).ravel()
        return flat.astype(np.intp)
    return idx


def _branch_pieces(cb, mode, obs_box, abox_full, amap, spec, n_slices, k):
    """[(sub_obs_box, action_box, l, u)] for one FSC branch in one state cell: the branch box
    split into obs slices along every obs dim the (affine) action map depends on — n_slices
    equal slices over the cell's obs-mean range ± k·σ, plus the tails.  Probability bounds are
    per-dim exact (_g1_bounds) and multiplied (obs dims are independent given the state)."""
    od = spec.obs_dim
    if (getattr(spec, "obs_sigma_fn", None) is None and not getattr(spec, "discrete_obs", False)
            and float(spec.obs_sigma) == 0.0):
        # DETERMINISTIC observation o = h(x): o ranges over [mlo, mhi] across the cell, exactly.
        # The branch fires for some x iff its box meets that range (closed test, so a tree
        # threshold landing on the range's edge is never lost), for all x iff the range lies in
        # the box's interior; the action is bounded over the intersection only.
        mlo, mhi = _obs_mu_range(cb, mode, spec)
        sub, l = [], 1.0
        for d in range(od):
            blo, bhi = obs_box[2 * d], obs_box[2 * d + 1]
            a, b = max(blo, mlo[d]), min(bhi, mhi[d])
            if a > b:
                return []
            sub += [a, b]
            if not (blo < mlo[d] and mhi[d] < bhi):
                l = 0.0
        sub = tuple(sub)
        return [(sub, action_bounds(amap, sub, spec.action_dim), l, 1.0)]
    if getattr(spec, "discrete_obs", False):
        # discrete readings: bound the action over the readings this cell can actually produce inside the
        # branch box (the leaf box itself may be unbounded, e.g. bumper > 0.5)
        l, u = obs_prob_bounds(cb, mode, obs_box, spec)
        vals = [float(v) for v in spec.obs_values_box(cb) if obs_box[0] < float(v) <= obs_box[1]]
        if amap[0] != "constant" and vals and od == 1:
            return [(obs_box, action_bounds(amap, (min(vals), max(vals)), spec.action_dim), l, u)]
        return [(obs_box, abox_full, l, u)]
    if n_slices <= 0 or amap[0] == "constant" or not hasattr(amap[1], "coef_"):
        l, u = obs_prob_bounds(cb, mode, obs_box, spec)
        return [(obs_box, abox_full, l, u)]
    coef = np.atleast_2d(np.asarray(amap[1].coef_, float))
    sig_fn = getattr(spec, "obs_sigma_fn", None)
    if sig_fn is not None:
        sigs = [float(sig_fn(np.array(cv))) for cv in
                _cell_corners(cb, getattr(spec, "sigma_special", spec.obs_special))]
        s_lo, s_hi = min(sigs), max(sigs)
    else:
        s_lo = s_hi = float(spec.obs_sigma)
    mlo, mhi = _obs_mu_range(cb, mode, spec)
    per_dim = []                                   # per dim: [(plo, phi, l_d, u_d)]
    for d in range(od):
        blo, bhi = obs_box[2 * d], obs_box[2 * d + 1]
        cuts = [blo]
        if np.any(coef[:, d] != 0.0) and s_hi > 0:       # any slope: slice, so unbounded actions stay in the tails
            for x in np.linspace(mlo[d] - k * s_hi, mhi[d] + k * s_hi, n_slices + 1):
                if blo < x < bhi:
                    cuts.append(float(x))
        cuts.append(bhi)
        per_dim.append([(a, b, *_g1_bounds(mlo[d], mhi[d], s_lo, s_hi, a, b))
                        for a, b in zip(cuts[:-1], cuts[1:])])
    out = []
    for combo in itertools.product(*per_dim):
        l = u = 1.0
        for (_a, _b, ld, ud) in combo:
            l *= ld; u *= ud
        sub = tuple(v for (a, b, _l, _u) in combo for v in (a, b))
        out.append((sub, action_bounds(amap, sub, spec.action_dim) if u >= 1e-10 else abox_full,
                    l, min(u, 1.0)))
    return out


def _cell_corners(box, extra):
    """Corner + special-point eval coordinates for a continuous cell box.
    box = (d0_lo,d0_hi[,d1_lo,d1_hi]); extra = per-dim extra eval points."""
    nd = len(box) // 2
    per = []
    for d in range(nd):
        lo, hi = box[2 * d], box[2 * d + 1]
        pts = {lo, hi - 1e-9, 0.5 * (lo + hi)}
        for e in (extra[d] if extra and d < len(extra) else []):
            if lo <= e <= hi:
                pts.add(e)
        per.append(sorted(pts))
    # N-D product.  This USED to be hardcoded to nd<=2 and silently ignored dims 2+,
    # which would make the certificate UNSOUND (unevaluated corners) rather than fail
    # loudly on a 3-D+ spec.  itertools.product is exact for any nd.
    return [tuple(c) for c in itertools.product(*per)]


# ─── generic action bounds (per action dim) ───────────────────────────────────

def action_bounds(action_map, obs_box, action_dim):
    """Sound [lo,hi] per action dim for the action map over obs_box (flat tuple
    o0_lo,o0_hi[,o1_lo,o1_hi]).  Supports constant / linear(Ridge) / tree."""
    kind = action_map[0]
    nod = len(obs_box) // 2
    lo = np.array([obs_box[2 * d] for d in range(nod)])
    hi = np.array([obs_box[2 * d + 1] for d in range(nod)])
    lo = np.clip(lo, -50.0, 50.0); hi = np.clip(hi, -50.0, 50.0)

    if kind == "constant":
        c = np.atleast_1d(np.asarray(action_map[1], float))
        return [(float(c[i]), float(c[i])) for i in range(action_dim)]

    model = action_map[1]
    if hasattr(model, "coef_") and hasattr(model, "intercept_"):
        # EXACT interval arithmetic for an affine map over the (possibly unbounded) obs box: a leaf of the
        # partition tree can be a half-line, so the action is unbounded there; return +-inf and let the
        # dynamics project onto the action set A (every spec's dynamics clips the action, as the env does).
        # Uses the raw box (no truncation), with 0 * inf = 0 for observation dims the map ignores.
        W = np.atleast_2d(np.asarray(model.coef_, float)).reshape(-1, nod)
        b = np.atleast_1d(np.asarray(model.intercept_, float))
        rlo = np.array([obs_box[2 * d] for d in range(nod)], float)
        rhi = np.array([obs_box[2 * d + 1] for d in range(nod)], float)
        out = []
        for i in range(action_dim):
            w = W[i] if i < len(W) else W[0]
            with np.errstate(invalid="ignore"):
                t1 = np.where(w == 0.0, 0.0, w * rlo); t2 = np.where(w == 0.0, 0.0, w * rhi)
            bi = float(b[i] if i < len(b) else b[0])
            out.append((bi + float(np.minimum(t1, t2).sum()), bi + float(np.maximum(t1, t2).sum())))
        return out
    if not (hasattr(model, "coef_") and hasattr(model, "intercept_")):
        global _WARNED_NONAFFINE
        if not _WARNED_NONAFFINE:
            print("  WARNING: non-affine action map -> corner bounds are NOT sound for it")
            _WARNED_NONAFFINE = True
    # an AFFINE map attains its extrema over a box at the box's corners: evaluate all 2^nod
    pts = np.array(list(itertools.product(*[(lo[d], hi[d]) for d in range(nod)])), float)
    # predict() returns shape (n,) for a 1-D target.  This used to go through np.atleast_2d,
    # which makes it (1, n): column 0 was then the action at the FIRST corner only, so the
    # "interval" was a single point — UNSOUND for every linear map with a 1-D action.
    vals = np.asarray(model.predict(pts), float).reshape(len(pts), -1)
    return [(float(vals[:, i].min()), float(vals[:, i].max())) for i in range(action_dim)]


_WARNED_NONAFFINE = False


# ─── branch extraction from the FSC (obs dim 1 or 2) ───────────────────────────

def _tree_leaf_boxes(clf, od):
    """EXACT partition of R^od induced by a decision tree: walk root->leaf, conjoining
    the axis-aligned threshold tests, so each leaf IS a box (unbounded sides = ±inf).
    Returns [(lo, hi, label)].  No grid, no probing: boxes == tree identically."""
    t = clf.tree_
    out = []
    def rec(node, lo, hi):
        if t.children_left[node] == -1:                      # leaf
            lab = int(clf.classes_[int(np.argmax(t.value[node]))])
            out.append((lo.copy(), hi.copy(), lab)); return
        f = int(t.feature[node]); thr = float(t.threshold[node])
        h = hi.copy(); h[f] = min(h[f], thr)                 # left:  x[f] <= thr
        rec(int(t.children_left[node]), lo, h)
        l = lo.copy(); l[f] = max(l[f], thr)                 # right: x[f]  > thr
        rec(int(t.children_right[node]), l, hi)
    rec(0, np.full(od, -np.inf), np.full(od, np.inf))
    return out


def extract_branches(sma, spec, res=120):
    """q -> list of (obs_box, action_box, next_q, action_map).
    obs_box is a flat tuple; action_box is list[(lo,hi)] per action dim.
    Decision-tree partitions are extracted EXACTLY (leaf boxes); other rule types
    fall back to grid probing."""
    od = spec.obs_dim
    if all(isinstance(r, (int, np.integer)) or hasattr(r, "tree_")
           for r in sma.partition_rules.values()):
        branches = {}
        for q in sorted(sma.partition_rules.keys()):
            rule = sma.partition_rules[q]; bl = []
            if isinstance(rule, (int, np.integer)):          # constant rule: one box = R^od
                box = tuple(v for _ in range(od) for v in (-np.inf, np.inf))
                _add_branch(bl, sma, q, int(rule), box, spec)
            else:
                for lo, hi, lab in _tree_leaf_boxes(rule, od):
                    box = tuple(v for d in range(od) for v in (float(lo[d]), float(hi[d])))
                    _add_branch(bl, sma, q, lab, box, spec)
            branches[q] = bl
        return branches
    return _extract_branches_grid(sma, spec, res)


def _extract_branches_grid(sma, spec, res=120):
    """Fallback for non-tree partition rules (forest/knn/...): probe a grid over
    spec.obs_range and merge contiguous same-label runs into boxes (approximate)."""
    od = spec.obs_dim
    grids = [np.linspace(spec.obs_range[d][0], spec.obs_range[d][1], res) for d in range(od)]
    if od == 1:
        pts = grids[0].reshape(-1, 1).astype(np.float32)
        shape = (res,)
    else:
        A, B = np.meshgrid(grids[0], grids[1], indexing="ij")
        pts = np.stack([A.ravel(), B.ravel()], axis=1).astype(np.float32)
        shape = (res, res)

    branches = {}
    for q in sorted(sma.partition_rules.keys()):
        rule = sma.partition_rules[q]
        labels = (np.full(len(pts), int(rule)) if isinstance(rule, (int, np.integer))
                  else rule.predict(pts).astype(int)).reshape(shape)
        bl = []
        INF = 1e3
        if od == 1:
            i = 0
            while i < res:
                lab = int(labels[i]); j = i + 1
                while j < res and labels[j] == lab:
                    j += 1
                o_lo = -INF if i == 0 else float(0.5 * (grids[0][i - 1] + grids[0][i]))
                o_hi = INF if j >= res else float(0.5 * (grids[0][j - 1] + grids[0][j]))
                _add_branch(bl, sma, q, lab, (o_lo, o_hi), spec)
                i = j
        else:
            visited = np.zeros(shape, bool)
            for ix in range(res):
                for iy in range(res):
                    if visited[ix, iy]:
                        continue
                    lab = int(labels[ix, iy])
                    jx = ix + 1
                    while jx < res and labels[jx, iy] == lab and not visited[jx, iy]:
                        jx += 1
                    jy = iy + 1
                    while jy < res and all(labels[kx, jy] == lab for kx in range(ix, jx)):
                        jy += 1
                    visited[ix:jx, iy:jy] = True
                    ox_lo = -INF if ix == 0 else float(0.5 * (grids[0][ix - 1] + grids[0][ix]))
                    ox_hi = INF if jx >= res else float(0.5 * (grids[0][jx - 1] + grids[0][jx]))
                    oy_lo = -INF if iy == 0 else float(0.5 * (grids[1][iy - 1] + grids[1][iy]))
                    oy_hi = INF if jy >= res else float(0.5 * (grids[1][jy - 1] + grids[1][jy]))
                    _add_branch(bl, sma, q, lab, (ox_lo, ox_hi, oy_lo, oy_hi), spec)
        branches[q] = bl
    return branches


def _add_branch(bl, sma, q, lab, obs_box, spec):
    if lab not in sma.id_to_label:
        return
    next_q, akey = sma.id_to_label[lab]
    amap = (sma.action_maps[q][lab] if q in sma.action_maps and lab in sma.action_maps[q]
            else ("constant", np.atleast_1d(np.asarray(akey, float))))
    abox = action_bounds(amap, obs_box, spec.action_dim)
    bl.append((obs_box, abox, int(next_q), amap))


# ─── obs-prob bound: P(o ∈ obs_box | s ∈ cell, mode) ──────────────────────────

def obs_prob_bounds(cont_box, mode, obs_box, spec):
    # DISCRETE observation channel (e.g. a bumper): the reading is a deterministic function
    # of the state taking finitely many values, so P(o ∈ obs_box | cell) is 0/1 per value and
    # the [l,u] interval is over the SET of values the cell can produce (box-exact, no
    # corner sampling).  spec.obs_values_box(cont_box) -> iterable of scalar readings.
    if getattr(spec, "discrete_obs", False):
        vals = spec.obs_values_box(cont_box)
        # tree leaves are (lo, hi]: x <= thr goes left (sklearn), so a reading ON a threshold belongs to the
        # LOWER box.  (A half-open [lo, hi) test sent such readings to the wrong branch for discrete channels.)
        inbox = [obs_box[0] < float(v) <= obs_box[1] for v in vals]
        if not inbox:
            return 0.0, 0.0
        return (1.0 if all(inbox) else 0.0), (1.0 if any(inbox) else 0.0)

    # STATE-DEPENDENT observation noise (e.g. light-dark): σ = spec.obs_sigma_fn(x) varies
    # over the cell.  Bound the box-prob over the cell's [μ range] × [σ range] per dim.  σ is
    # ranged over corners + spec.sigma_special (the noise minimum, e.g. the light at x0=5).
    sig_fn = getattr(spec, "obs_sigma_fn", None)
    if sig_fn is not None:
        obs_corners = _cell_corners(cont_box, spec.obs_special)
        sig_corners = _cell_corners(cont_box, getattr(spec, "sigma_special", spec.obs_special))
        sigs = [float(sig_fn(np.array(cv))) for cv in sig_corners]
        sig_lo, sig_hi = min(sigs), max(sigs)
        l = u = 1.0
        for d in range(spec.obs_dim):
            mus = [float(spec.obs_mean(np.array(cv), mode)[d]) for cv in obs_corners]
            ld, ud = _g1_bounds(min(mus), max(mus), sig_lo, sig_hi,
                                obs_box[2 * d], obs_box[2 * d + 1])
            l *= ld; u *= ud
        return l, u

    # Constant σ.  Per obs dim, the mean ranges over [mu_lo, mu_hi] across the cell (corners +
    # obs_special, where the monotone pieces of obs_mean meet).  The 1-D box probability is
    # unimodal in mu (peak at the box centre), so _g1_bounds brackets it EXACTLY per dim; the
    # dims are independent given the state, so the product of the per-dim [min,max] is a sound
    # interval.  (The old min/max of the joint product over corners could MISS the interior
    # peak when the obs box is narrower than the cell's mean range -> u too low -> unsound.)
    mlo, mhi = _obs_mu_range(cont_box, mode, spec)
    sig = spec.obs_sigma
    l = u = 1.0
    for d in range(spec.obs_dim):
        ld, ud = _g1_bounds(mlo[d], mhi[d], sig, sig, obs_box[2 * d], obs_box[2 * d + 1])
        l *= ld; u *= ud
    return l, min(u, 1.0)


def _obs_mu_range(cont_box, mode, spec):
    """Per-obs-dim [min, max] of obs_mean over the cell (corners + obs_special points)."""
    mus = np.array([np.asarray(spec.obs_mean(np.array(cv), mode), float).ravel()
                    for cv in _cell_corners(cont_box, spec.obs_special)])
    return mus.min(0), mus.max(0)


# ─── successor cont-cells (deterministic plant, over-approx via corners) ──────

def successor_cells(cont_box, mode, action_box, spec, cont_cells, cell_index):
    # include dynamics-extrema points (sin/cos peaks) so the nonlinear successor
    # bound is sound over the whole cell, not just at its corners.
    sb = getattr(spec, "succ_box", None)
    if sb is not None:              # opt-in EXACT interval image (sound by construction; needed where
        lo, hi = sb(cont_box, mode, action_box)   # corner sampling is not, e.g. bilinear/wall dynamics)
        return cell_index(np.asarray(lo, float), np.asarray(hi, float))
    corners = _cell_corners(cont_box, spec.dyn_special)
    nd = len(cont_box) // 2
    a_corners = _box_corners(action_box)
    lo = np.full(nd, math.inf); hi = np.full(nd, -math.inf)
    for cvec in corners:
        for avec in a_corners:
            s2 = spec.dynamics(np.array(cvec), mode, np.array(avec))
            lo = np.minimum(lo, s2); hi = np.maximum(hi, s2)
    pad = np.asarray(spec.dyn_pad, float)                 # sound safety margin
    return cell_index(lo - pad, hi + pad)


def _convex_hull_2d(pts):
    """Andrew's monotone-chain convex hull of 2-D points -> CCW vertex list."""
    P = sorted(set((float(x), float(y)) for x, y in pts))
    if len(P) <= 2:
        return P
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lower = []
    for p in P:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(P):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _poly_box_overlap_2d(hull, box, pad):
    """SAT overlap test between a convex polygon `hull` (CCW verts) and axis-aligned
    `box`=(xlo,xhi,ylo,yhi), the polygon inflated by `pad`=(px,py).  Sound (never
    reports disjoint when they truly overlap): tests the box's 2 axes + each polygon
    edge normal, inflating the polygon's projection by the pad's support in that axis."""
    px, py = float(pad[0]), float(pad[1])
    xlo, xhi, ylo, yhi = box
    if len(hull) == 1:
        x, y = hull[0]
        return (xlo - px <= x <= xhi + px) and (ylo - py <= y <= yhi + py)
    H = np.asarray(hull, float)
    # box axes
    if H[:, 0].max() + px < xlo or H[:, 0].min() - px > xhi:
        return False
    if H[:, 1].max() + py < ylo or H[:, 1].min() - py > yhi:
        return False
    # polygon edge normals
    bc = np.array([[xlo, ylo], [xhi, ylo], [xhi, yhi], [xlo, yhi]], float)
    n = len(H)
    for i in range(n):
        e = H[(i+1) % n] - H[i]
        ax = np.array([-e[1], e[0]])                      # outward normal (CCW hull)
        nrm = np.hypot(ax[0], ax[1])
        if nrm < 1e-15:
            continue
        ax /= nrm
        hp = H @ ax; bp = bc @ ax
        inflate = px * abs(ax[0]) + py * abs(ax[1])       # pad support along this axis
        if bp.min() > hp.max() + inflate or bp.max() < hp.min() - inflate:
            return False
    return True


def successor_cells_zono(cont_box, mode, action_box, spec, cont_cells, cell_index):
    """Tighter successor set (2-D): the image of the cell under the (near-affine)
    dynamics is enclosed by the CONVEX HULL of the corner/mid/special-point images
    (exact for the affine part; the sinθ curvature bulge is << dyn_pad, which is added
    as the sound safety margin).  Returns the AABB-candidate cells (⊆ successor_cells)
    that actually overlap that hull — dropping the empty-AABB-corner cells the box
    method over-counts.  Falls back to the box method for nd≠2."""
    nd = len(cont_box) // 2
    corners = _cell_corners(cont_box, spec.dyn_special)
    a_corners = _box_corners(action_box)
    imgs = []
    lo = np.full(nd, math.inf); hi = np.full(nd, -math.inf)
    for cvec in corners:
        for avec in a_corners:
            s2 = spec.dynamics(np.array(cvec), mode, np.array(avec))
            imgs.append(s2); lo = np.minimum(lo, s2); hi = np.maximum(hi, s2)
    pad = np.asarray(spec.dyn_pad, float)
    cand = cell_index(lo - pad, hi + pad)                  # same superset as the box method
    if nd != 2 or len(cand) <= 1:
        return cand
    hull = _convex_hull_2d([(p[0], p[1]) for p in imgs])
    out = [j for j in cand
           if _poly_box_overlap_2d(hull,
                                   (cont_cells[j][0], cont_cells[j][1],
                                    cont_cells[j][2], cont_cells[j][3]), pad)]
    return np.asarray(out if out else [int(cand[0])], dtype=np.intp)


def _box_corners(action_box):
    ad = len(action_box)
    if ad == 1:
        return [[action_box[0][0]], [action_box[0][1]]]
    return [[action_box[0][k], action_box[1][j]] for k in (0, 1) for j in (0, 1)]


# ─── reward lower bound over a cell ────────────────────────────────────────────

def reward_lb(cont_box, mode, spec):
    # spec.reward_lb_box(cont_box) -> exact min reward over the whole box, for envs whose
    # reward is DISCONTINUOUS (a wall-contact band, a goal/stairs region) where sampling
    # corners could miss the low-reward region in the cell interior.  Falls back to the
    # continuous corner-min for the Lipschitz benchmarks.
    rb = getattr(spec, "reward_lb_box", None)
    if rb is not None:
        return float(rb(cont_box))
    return min(spec.reward(np.array(cvec), mode) for cvec in _cell_corners(cont_box, spec.obs_special))


def reward_ub(cont_box, mode, spec):
    """SOUND upper bound on the reward over the whole box, or None if the spec gives no way to get one.
    spec.reward_ub_box(box) -> exact max (discontinuous rewards); else spec.reward_peaks(mode) -> the points
    where the reward peaks (single-peak bumps): the max over the box is then attained at a corner, an
    obs_special point or the box point nearest a peak (the clipped peak)."""
    rb = getattr(spec, "reward_ub_box", None)
    if rb is not None:
        return float(rb(cont_box))
    pk = getattr(spec, "reward_peaks", None)
    if pk is None:
        return None
    lo = np.array(cont_box[0::2], float); hi = np.array(cont_box[1::2], float)
    cand = [np.array(c) for c in _cell_corners(cont_box, spec.obs_special)]
    cand += [np.clip(np.asarray(p, float), lo, hi) for p in pk(mode)]
    return max(spec.reward(c, mode) for c in cand)


# ─── greedy pessimistic mix (vectorised) ──────────────────────────────────────

def _greedy_pess(l, u, vals):
    N, B = vals.shape
    if B == 0:
        return np.zeros(N)
    order = np.argsort(vals, axis=1)
    sv = np.take_along_axis(vals, order, 1)
    sl = np.take_along_axis(l, order, 1)
    su = np.take_along_axis(u, order, 1)
    probs = sl.copy()
    slack = 1.0 - sl.sum(1, keepdims=True)
    for b in range(B):
        add = np.minimum(su[:, b:b+1] - sl[:, b:b+1], np.maximum(0.0, slack))
        probs[:, b:b+1] += add; slack -= add
    # sound bounds have sum(u) >= 1, so slack is ~0 here; any rounding leftover goes to the
    # WORST branch (never spread proportionally, which could move mass to better branches)
    probs[:, :1] += np.maximum(0.0, slack)
    tot = probs.sum(1, keepdims=True)
    probs = probs / np.where(tot > 1e-12, tot, 1.0)
    return (probs * sv).sum(1)


# ─── main verify ──────────────────────────────────────────────────────────────

# ═══ controller minimisation (verification-time; the FSC's behaviour is unchanged) ═══════════

def _amap_key(amap):
    if amap[0] == "constant":
        return ("c", tuple(np.round(np.ravel(np.asarray(amap[1], float)), 10)))
    m = amap[1]
    if hasattr(m, "coef_") and hasattr(m, "intercept_"):
        return ("a", tuple(np.round(np.ravel(np.asarray(m.coef_, float)), 10)),
                tuple(np.round(np.ravel(np.asarray(m.intercept_, float)), 10)))
    return ("o", id(m))


def minimize_fsc(sma, spec):
    """Drop unreachable memory states and merge behaviourally identical ones (Moore partition
    refinement).  Behaviour is compared on the ARRANGEMENT of all guard thresholds: one point
    strictly inside every cell of it, where every tree is constant, so equality there is exact.
    Bisimilar states have identical IMDP values, so V_cert is unchanged; the product (and the
    verification cost) shrinks.  Returns (view, n_before, n_after); non-tree rules are left as-is."""
    from types import SimpleNamespace
    rules = sma.partition_rules
    Q = sorted(rules.keys())
    view = SimpleNamespace(partition_rules=dict(rules), id_to_label=dict(sma.id_to_label),
                           action_maps=dict(getattr(sma, "action_maps", {}) or {}),
                           initial_state=sma.initial_state)
    if not all(isinstance(r, (int, np.integer)) or hasattr(r, "tree_") for r in rules.values()):
        return view, len(Q), len(Q)
    od = spec.obs_dim
    thr = [set() for _ in range(od)]
    for r in rules.values():
        if hasattr(r, "tree_"):
            t = r.tree_
            for f, a, c in zip(t.feature, t.threshold, t.children_left):
                if c != -1:
                    thr[int(f)].add(float(a))
    # memory guard: the refinement holds one label per (state, arrangement cell).  For very large
    # controllers (e.g. QBN with counterexample rounds: ~500 states, deep guard trees) that table runs
    # the process out of memory.  Minimisation never changes V_cert, so skip it there (sound; the
    # verifier then runs on the unminimised controller).  Knob: VERIFY_MINIMIZE_MAX (cells x states).
    n_cells = 1
    for d in range(od):
        n_cells *= len(thr[d]) + 1
    cap = float(os.environ.get("VERIFY_MINIMIZE_MAX", "2e7"))
    if n_cells * len(Q) > cap:
        print(f"  [minimize] skipped: {len(Q)} states x {n_cells} threshold cells > {cap:.0e} "
              f"(sound: minimisation does not change V_cert)")
        return view, len(Q), len(Q)
    reps = []
    for d in range(od):
        th = sorted(thr[d])
        if not th:
            reps.append([0.0]); continue
        reps.append([th[0] - 1.0] + [0.5 * (a + b) for a, b in zip(th[:-1], th[1:])] + [th[-1] + 1.0])
    P = np.array(list(itertools.product(*reps)), float)
    lab, out, nxt = {}, {}, {}
    for q in Q:
        r = rules[q]
        lab[q] = (np.full(len(P), int(r)) if isinstance(r, (int, np.integer))
                  else np.asarray(r.predict(P), int))
        o, n = [], []
        for L in lab[q]:
            if L not in sma.id_to_label:
                o.append(("none",)); n.append(None); continue
            nq, akey = sma.id_to_label[L]
            am = view.action_maps.get(q, {}).get(L)
            o.append(_amap_key(am) if am is not None else ("k", tuple(np.round(np.ravel(akey), 10))))
            n.append(int(nq) if int(nq) in rules else None)
        out[q], nxt[q] = tuple(o), n
    # Moore refinement: start from the output signature, refine by successor classes
    ids = {}
    cls = {q: ids.setdefault(out[q], len(ids)) for q in Q}
    while True:
        ids2 = {}
        new = {q: ids2.setdefault((cls[q], tuple(-1 if nq is None else cls[nq] for nq in nxt[q])), len(ids2))
               for q in Q}
        if len(ids2) == len(set(cls.values())):
            break
        cls = new
    rep = {}
    for q in Q:                                      # representative: first state of each class ...
        rep.setdefault(cls[q], q)
    rep[cls[sma.initial_state]] = sma.initial_state  # ... but the initial state represents its own
    rep_of = {q: rep[cls[q]] for q in Q}
    # reachable representatives from the initial state
    seen, stack = {rep_of[sma.initial_state]}, [rep_of[sma.initial_state]]
    while stack:
        q = stack.pop()
        for nq in nxt[q]:
            if nq is not None and rep_of[nq] not in seen:
                seen.add(rep_of[nq]); stack.append(rep_of[nq])
    view.initial_state = rep_of[sma.initial_state]
    view.partition_rules = {q: rules[q] for q in sorted(seen)}
    view.id_to_label = {L: ((rep_of[int(nq)] if int(nq) in rep_of else nq), ak)
                        for L, (nq, ak) in sma.id_to_label.items()}
    view.action_maps = {q: view.action_maps[q] for q in seen if q in view.action_maps}
    return view, len(Q), len(seen)


def _merge_branches(bl, spec):
    """Fuse same-behaviour branches (same next-q and action map) whose boxes are adjacent and
    whose union is again a box — exact (the union IS where the FSC takes that branch)."""
    bl = list(bl)
    changed = True
    while changed:
        changed = False
        for i in range(len(bl)):
            for j in range(i + 1, len(bl)):
                (bi, ai, qi_, mi), (bj, aj, qj, mj) = bl[i], bl[j]
                if qi_ != qj or _amap_key(mi) != _amap_key(mj):
                    continue
                nd = len(bi) // 2
                diff = [d for d in range(nd) if (bi[2*d], bi[2*d+1]) != (bj[2*d], bj[2*d+1])]
                if len(diff) != 1:
                    continue
                d = diff[0]
                if bi[2*d+1] == bj[2*d] or bj[2*d+1] == bi[2*d]:
                    box = list(bi); box[2*d] = min(bi[2*d], bj[2*d]); box[2*d+1] = max(bi[2*d+1], bj[2*d+1])
                    box = tuple(box)
                    bl[i] = (box, action_bounds(mi, box, spec.action_dim), qi_, mi)
                    del bl[j]; changed = True
                    break
            if changed:
                break
    return bl


# ═══ the shared interval-MDP abstraction + robust value iteration ═════════════════════════════

def _hook(fn, cb, mode):
    """Call a goal/unsafe hook as fn(box, mode) if it takes the mode, else fn(box)."""
    try:
        return bool(fn(cb, mode))
    except TypeError:
        return bool(fn(cb))


def _build_abstraction(sma, spec, edges, obs_slices=None, slice_k=4.0, succ_mode=None,
                       minimize=True, verbose=True):
    """Everything the three certificates share, on the product grid given by per-dim `edges`
    (uniform or not).  Per (mode, q, cell): a list of ENTRIES = pieces of the FSC's obs-space
    partition, each with a probability interval [l,u], a successor-cell set (CSR), a next-q and
    (for current-step rewards) a reward lower bound.  See _branch_pieces for the obs slicing."""
    t0 = time.time()
    if obs_slices is None:                          # env knob: VERIFY_OBS_SLICES (0 = off)
        obs_slices = int(os.environ.get("VERIFY_OBS_SLICES", "8"))
    n_raw = len(sma.partition_rules)
    if minimize:
        sma, n_raw, n_min = minimize_fsc(sma, spec)
    else:
        n_min = n_raw
    cont_cells = [tuple(v for iv in combo for v in iv) for combo in
                  itertools.product(*[list(zip(e[:-1], e[1:])) for e in edges])]
    Ncont = len(cont_cells); modes = spec.modes
    fidx = _edges_index(edges)
    Q = sorted(sma.partition_rules.keys()); qi = {q: k for k, q in enumerate(Q)}
    branches = extract_branches(sma, spec)
    branches = {q: _merge_branches(bl, spec) for q, bl in branches.items()}
    succ_mode = succ_mode or getattr(spec, "succ_mode", "box")
    _succfn = successor_cells_zono if succ_mode == "zono" else successor_cells

    mode_index = {m: i for i, m in enumerate(modes)}
    mtrans = getattr(spec, "mode_transition", None); modemap = None
    if mtrans is not None:
        def _mi_of(m):
            return mode_index[tuple(m) if isinstance(m, (list, np.ndarray)) else m]
        modemap = {}
        for mi, mode in enumerate(modes):
            rows = []
            for cb in cont_cells:
                nxt = {_mi_of(mtrans(np.array(cv), mode)) for cv in _cell_corners(cb, spec.dyn_special)}
                rows.append(np.fromiter(sorted(nxt), np.intp, len(nxt)))
            modemap[mi] = rows

    term_fn = getattr(spec, "terminal_value", None)
    term_val = np.full(Ncont, np.nan)
    if term_fn is not None:
        for i, cb in enumerate(cont_cells):
            tv = term_fn(cb)
            if tv is not None:
                term_val[i] = float(tv)
    r_lb = {mi: np.array([reward_lb(cb, mode, spec) for cb in cont_cells]) for mi, mode in enumerate(modes)}
    r_ub = {mi: np.array([max(spec.reward(np.array(cv), mode) for cv in _cell_corners(cb, spec.obs_special))
                          for cb in cont_cells]) for mi, mode in enumerate(modes)}   # heuristic (refinement)
    # SOUND upper-bound ingredients (None if the spec cannot provide them -> no certified upper bound)
    ub_ok = (getattr(spec, "reward_action_lb", None) is None
             and getattr(spec, "reward_timing", "next") != "current"
             and (term_fn is None or getattr(spec, "terminal_value_ub", None) is not None))
    r_ub_sound = None
    if ub_ok:
        r_ub_sound = {}
        for mi, mode in enumerate(modes):
            vals = [reward_ub(cb, mode, spec) for cb in cont_cells]
            if any(v is None for v in vals):
                ub_ok = False; r_ub_sound = None; break
            r_ub_sound[mi] = np.array(vals)
    term_val_ub = np.full(Ncont, np.nan)            # cells CERTAINLY terminal: their (max) terminal value
    term_may = np.full(Ncont, np.nan)               # cells that MAY be terminal: max terminal value there
    if ub_ok and term_fn is not None:
        may_fn = getattr(spec, "terminal_value_may", None)
        for i, cb in enumerate(cont_cells):
            tv = spec.terminal_value_ub(cb)
            if tv is not None:
                term_val_ub[i] = float(tv)
            tm = may_fn(cb) if may_fn is not None else None
            if tm is not None:
                term_may[i] = float(tm)
    w0 = {mi: np.array([spec.init_weight(cb, mode) for cb in cont_cells]) for mi, mode in enumerate(modes)}
    ra_fn = getattr(spec, "reward_action_lb", None)

    tiny = 1e-10
    ent = {}; n_ent = 0
    for mi, mode in enumerate(modes):
        for q in Q:
            cell_of, L, U, NQ, REW, JUNK, SIDX, SOFF = [], [], [], [], [], [], [], [0]
            for i, cb in enumerate(cont_cells):
                junk_u, junk_r = 0.0, np.inf
                for (obs_box, abox_full, next_q, amap) in branches[q]:
                    for (_sub, abox, li, ui) in _branch_pieces(cb, mode, obs_box, abox_full, amap,
                                                               spec, obs_slices, slice_k):
                        rew = (ra_fn(cb, mode, abox) if ra_fn is not None else r_lb[mi][i])
                        if ui < tiny:
                            junk_u += ui; junk_r = min(junk_r, rew); continue
                        s = _succfn(cb, mode, abox, spec, cont_cells, fidx)
                        cell_of.append(i); L.append(li); U.append(ui); NQ.append(qi[next_q])
                        REW.append(rew); JUNK.append(False)
                        SIDX.extend(s.tolist()); SOFF.append(len(SIDX))
                if junk_u > 0.0:
                    cell_of.append(i); L.append(0.0); U.append(min(junk_u, 1.0)); NQ.append(0)
                    REW.append(junk_r if np.isfinite(junk_r) else r_lb[mi][i]); JUNK.append(True)
                    SIDX.append(i); SOFF.append(len(SIDX))
            cell_of = np.asarray(cell_of, np.intp)
            slot = np.zeros(len(cell_of), np.intp); cnt = np.zeros(Ncont, np.intp)
            for e, c in enumerate(cell_of):
                slot[e] = cnt[c]; cnt[c] += 1
            soff = np.asarray(SOFF, np.intp)
            ent[(mi, q)] = dict(cell=cell_of, slot=slot, B=int(cnt.max()) if Ncont else 0,
                                l=np.asarray(L, float), u=np.asarray(U, float),
                                nq=np.asarray(NQ, np.intp), rew=np.asarray(REW, float),
                                junk=np.asarray(JUNK, bool), sidx=np.asarray(SIDX, np.intp),
                                soff=soff[:-1], scnt=np.diff(soff),
                                sent=np.repeat(np.arange(len(cell_of)), np.diff(soff)))
            n_ent += len(cell_of)
    A = dict(cont_cells=cont_cells, Ncont=Ncont, modes=modes, Q=Q, qi=qi,
             q0=qi[sma.initial_state], ent=ent, modemap=modemap, term_val=term_val,
             is_term=~np.isnan(term_val), r_lb=r_lb, r_ub=r_ub, w0=w0, n_raw=n_raw, n_min=n_min,
             ub_ok=ub_ok, r_ub_sound=r_ub_sound, term_val_ub=term_val_ub, is_term_ub=~np.isnan(term_val_ub),
             term_may=term_may, has_may=bool((~np.isnan(term_may)).any()),
             n_ent=n_ent, build_s=time.time() - t0,
             timing=getattr(spec, "reward_timing", "current" if ra_fn is not None else "next"))
    if verbose:
        print(f"  [{spec.name}] cells={Ncont} modes={len(modes)} |Q|={n_raw}->{n_min} (minimised) "
              f"entries={n_ent} obs_slices={obs_slices} succ={succ_mode}  built in {A['build_s']:.1f}s")
    return A


def _mix(lm, um, vals, sense):
    return _greedy_pess(lm, um, vals) if sense == "pess" else -_greedy_pess(lm, um, -vals)


def _robust_vi(A, spec, kind, sense="pess", max_iters=600, tol=1e-3, horizon=None,
               goal=None, unsafe=None, diag_mode=None, verbose=False, sound=False):
    """Robust interval-MDP value iteration on abstraction A.
    kind 'value' : discounted reward.  Rewards are charged ON LANDING (the envs pay r(x_{t+1})):
                   an entry's value = min over successor cells s of [r_lb(s) + γV(s)] (or the
                   terminal value if s is terminal).  spec.reward_timing='current' keeps the old
                   r(cell) + γ·min V(s) (action-dependent-reward envs).  pess starts from a GLOBAL
                   lower bound and rises monotonically, so EVERY iterate is a sound lower bound.
    kind 'reach' : P(reach goal ∧ avoid unsafe), from 0 (goal=1, unsafe=0 pinned).
    kind 'safe'  : P(never unsafe), from 1 (unsafe=0, goal=1 pinned).
    sense 'opt' is the optimistic (upper) counterpart.  With sound=True it is a SOUND UPPER bound:
                   value  - sound per-cell reward / terminal upper bounds, started from a global upper
                            bound and descending (every iterate is an upper bound);
                   reach  - started from 1 (goal 1, unsafe 0 pinned): after k sweeps it is
                            P(reach within k) + P(undecided after k) >= P(reach), at every k;
                   the caller passes over-approximated goal / under-approximated unsafe sets.
                   With sound=False it only steers refinement (heuristic rewards)."""
    Ncont, modes, Q, qi = A["Ncont"], A["modes"], A["Q"], A["qi"]
    nM, nQ = len(modes), len(Q)
    g = spec.gamma
    red = np.minimum if sense == "pess" else np.maximum
    ub = sense == "opt" and sound
    tv, ist = (A["term_val_ub"], A["is_term_ub"]) if ub else (A["term_val"], A["is_term"])
    if kind == "value":
        rr = A["r_lb"] if sense == "pess" else (A["r_ub_sound"] if ub else A["r_ub"])
        allr = np.concatenate([rr[mi] for mi in range(nM)] + ([tv[ist]] if ist.any() else []))
        v0 = (allr.min() if sense == "pess" else allr.max()) / (1.0 - g)
        if ub and ist.any():                       # a terminal value can exceed r_max/(1-g)
            v0 = max(v0, float(tv[ist].max()))
        if ub and A.get("has_may"):
            v0 = max(v0, float(np.nanmax(A["term_may"])))
        V = {mi: np.full((Ncont, nQ), v0) for mi in range(nM)}
    elif kind == "reach":
        V = {mi: (np.ones if ub else np.zeros)((Ncont, nQ)) for mi in range(nM)}
    else:
        V = {mi: np.ones((Ncont, nQ)) for mi in range(nM)}

    def pin(W):
        for mi in range(nM):
            if kind == "value" and A["timing"] == "current" and ist.any():
                W[mi][ist, :] = tv[ist, None]
            if kind == "reach":
                W[mi][goal[mi], :] = 1.0; W[mi][unsafe[mi], :] = 0.0
            if kind == "safe":
                W[mi][unsafe[mi], :] = 0.0; W[mi][goal[mi], :] = 1.0
        return W
    V = pin(V)
    lim = horizon if horizon is not None else max_iters
    delta = np.inf
    for it in range(lim):
        # landing value per mode: what arriving in cell s (memory k) is worth
        land = {}
        for mi in range(nM):
            if kind == "value" and A["timing"] == "next":
                Lm = rr[mi][:, None] + g * V[mi]
                if ub and A.get("has_may"):          # may-terminal cell: the better of stopping / going on
                    mm = ~np.isnan(A["term_may"])
                    Lm[mm, :] = np.maximum(Lm[mm, :], A["term_may"][mm, None])
                if ist.any():
                    Lm[ist, :] = tv[ist, None]
            else:
                Lm = V[mi]
            land[mi] = Lm
        worst = (min if sense == "pess" else max)(float(land[mi].min() if sense == "pess" else land[mi].max())
                                                 for mi in range(nM))
        newV = {mi: np.empty_like(V[mi]) for mi in range(nM)}
        for mi in range(nM):
            if A["modemap"] is not None:
                Lb = np.empty((Ncont, nQ))
                for s in range(Ncont):
                    Lb[s] = (np.min if sense == "pess" else np.max)([land[m2][s] for m2 in A["modemap"][mi][s]], axis=0)
            else:
                Lb = land[mi]
            for q in Q:
                E = A["ent"][(mi, q)]
                if len(E["cell"]) == 0:
                    newV[mi][:, qi[q]] = V[mi][:, qi[q]]; continue
                flat = Lb[E["sidx"], E["nq"][E["sent"]]]
                if diag_mode in ("expsucc", "expboth"):
                    W = np.add.reduceat(flat, E["soff"]) / E["scnt"]
                else:
                    W = red.reduceat(flat, E["soff"])
                W = np.where(E["junk"], worst, W)
                val = (E["rew"] + g * W) if (kind == "value" and A["timing"] == "current") else W
                Bm = E["B"]
                lm = np.zeros((Ncont, Bm)); um = np.zeros((Ncont, Bm))
                vals = np.full((Ncont, Bm), 1e30 if sense == "pess" else -1e30)
                lm[E["cell"], E["slot"]] = E["l"]; um[E["cell"], E["slot"]] = E["u"]
                vals[E["cell"], E["slot"]] = val
                if diag_mode in ("expobs", "expboth"):
                    mid = 0.5 * (lm + um); tot = mid.sum(1, keepdims=True)
                    newV[mi][:, qi[q]] = ((mid / np.where(tot > 1e-12, tot, 1.0)) * np.where(mid > 0, vals, 0)).sum(1)
                else:
                    newV[mi][:, qi[q]] = _mix(lm, um, vals, sense)
        newV = pin(newV)
        delta = max(float(np.max(np.abs(newV[mi] - V[mi]))) for mi in range(nM))
        V = newV
        if verbose and (it % 50 == 0 or delta < tol):
            print(f"    iter {it:4d}  delta={delta:.6f}")
        if horizon is None and delta < tol:
            break
    return V, it + 1, delta


def _cert(A, V):
    num = den = 0.0
    for mi in range(len(A["modes"])):
        w = A["w0"][mi]
        num += float(w @ V[mi][:, A["q0"]]); den += float(w.sum())
    return num / max(den, 1e-12)


def _mode_sets(A, spec, fn):
    return {mi: np.array([_hook(fn, cb, mode) for cb in A["cont_cells"]])
            for mi, mode in enumerate(A["modes"])}


def _refine_edges(A, edges, gap, frac, min_w, spec):
    """Split the worst intervals: per dim, an interval's score is the max refinement gap over
    the cells in its slab (cells unreachable from the initial support score 0)."""
    Ncont = A["Ncont"]
    # forward reachability over the abstraction (any mode, any q) from the initial support
    reach = np.zeros(Ncont, bool)
    for mi in range(len(A["modes"])):
        reach |= A["w0"][mi] > 0
    adj = [set() for _ in range(Ncont)]
    for E in A["ent"].values():
        for e in range(len(E["cell"])):
            if not E["junk"][e]:
                a, b = E["soff"][e], E["soff"][e] + E["scnt"][e]
                adj[E["cell"][e]].update(E["sidx"][a:b].tolist())
    stack = list(np.flatnonzero(reach))
    while stack:
        c = stack.pop()
        for s in adj[c]:
            if not reach[s]:
                reach[s] = True; stack.append(s)
    score = np.where(reach, gap, 0.0)
    shape = [len(e) - 1 for e in edges]
    S = score.reshape(shape)
    new_edges = []
    for d, e in enumerate(edges):
        ax = tuple(k for k in range(len(shape)) if k != d)
        sd = S.max(axis=ax) if ax else S
        w = np.diff(e)
        cand = np.flatnonzero((sd > 1e-9) & (w > 2 * min_w[d]))
        k = int(np.ceil(frac * len(sd)))
        pick = cand[np.argsort(-sd[cand])][:k]
        mids = [0.5 * (e[j] + e[j + 1]) for j in pick]
        new_edges.append(np.array(sorted(set(e.tolist()) | set(mids)), float))
    return new_edges


_ABS_CACHE = {}          # one entry: the last abstraction (shared by the value/reach/barrier calls)


def _cert_sets(A, V, spec):
    """Certificates under the alternative initial distributions spec.init_sets {name: fn(box, mode)}
    (e.g. train / test parameter ranges): V is init-independent, so
    one value iteration certifies every distribution."""
    out = {}
    for name, fn in (getattr(spec, "init_sets", None) or {}).items():
        num = den = 0.0
        for mi, mode in enumerate(A["modes"]):
            w = np.array([fn(cb, mode) for cb in A["cont_cells"]])
            num += float(w @ V[mi][:, A["q0"]]); den += float(w.sum())
        out[name] = num / max(den, 1e-12)
    return out


def _upper(A, spec, kind, max_iters, tol, horizon, goal_ub_fn=None, unsafe_ub_fn=None):
    """Sound upper bound on the same abstraction A (None if the spec lacks the needed hooks)."""
    if kind == "value":
        if not A.get("ub_ok"):
            return None
        V, _, _ = _robust_vi(A, spec, "value", "opt", max_iters, tol, None, sound=True)
        return _cert(A, V)
    if goal_ub_fn is None:
        return None
    goal = _mode_sets(A, spec, goal_ub_fn)
    unsafe = (_mode_sets(A, spec, unsafe_ub_fn) if unsafe_ub_fn is not None
              else {mi: np.zeros(A["Ncont"], bool) for mi in goal})
    unsafe = {mi: unsafe[mi] & ~goal[mi] for mi in unsafe}               # goal wins ties (optimistic)
    V, _, _ = _robust_vi(A, spec, "reach", "opt", max_iters, tol, horizon, goal, unsafe, sound=True)
    return _cert(A, V)


def _run_refined(sma, spec, cell_width, kind, obs_slices, slice_k, succ_mode, minimize,
                 refine_rounds, refine_frac, max_iters, tol, horizon, verbose, diag_mode=None,
                 goal_fn=None, unsafe_fn=None):
    edges = _spec_edges(spec, cell_width)
    cws = cell_width if isinstance(cell_width, (list, tuple)) else [cell_width] * len(edges)
    min_w = [c / 16.0 for c in cws]                     # never refine below 1/16 of the base width
    best, best_out, hist = -np.inf, None, []
    for r in range(refine_rounds + 1):
        t0 = time.time()
        key = (id(sma), len(sma.partition_rules), spec.name, tuple(tuple(e) for e in edges),
               obs_slices, slice_k, succ_mode, minimize)
        if _ABS_CACHE.get("key") == key:
            A = _ABS_CACHE["A"]
        else:
            _ABS_CACHE.clear()                          # free the old one BEFORE building (memory)
            A = _build_abstraction(sma, spec, edges, obs_slices, slice_k, succ_mode, minimize, verbose)
            _ABS_CACHE.update(key=key, A=A)
        goal = _mode_sets(A, spec, goal_fn) if goal_fn is not None else None
        unsafe = _mode_sets(A, spec, unsafe_fn) if unsafe_fn is not None else None
        if kind == "reach":
            unsafe = {mi: unsafe[mi] & ~goal[mi] for mi in unsafe}          # goal wins ties
        if kind == "safe":
            goal = ({mi: goal[mi] & ~unsafe[mi] for mi in goal} if goal is not None
                    else {mi: np.zeros(A["Ncont"], bool) for mi in unsafe})
        V, iters, delta = _robust_vi(A, spec, kind, "pess", max_iters, tol, horizon, goal, unsafe,
                                     diag_mode, verbose)
        c = _cert(A, V)
        hist.append((A["Ncont"], c, time.time() - t0))
        if verbose and refine_rounds:
            print(f"  [refine] round {r}: cells={A['Ncont']}  cert={c:.4f}  ({time.time()-t0:.1f}s)")
        if c > best:                                    # every round is sound -> keep the best
            best, best_out = c, (A, V, goal, unsafe)
        if r < refine_rounds:
            Vo, _, _ = _robust_vi(A, spec, kind, "opt", max_iters, tol, horizon, goal, unsafe, None, False)
            gap = np.max([np.max(Vo[mi] - V[mi], axis=1) for mi in range(len(A["modes"]))], axis=0)
            edges = _refine_edges(A, edges, gap, refine_frac, min_w, spec)
    A, V, goal, unsafe = best_out
    return best, A, V, goal, unsafe, hist


def formal_verify_grid(sma, spec, threshold=0.0, cell_width=0.1, max_iters=600, tol=1e-3,
                       verbose=True, obs_slices=None, slice_k=4.0, succ_mode=None, minimize=True,
                       refine_rounds=0, refine_frac=0.25, upper=False):
    """Sound lower bound V_cert on the FSC's discounted return (see _robust_vi).
    upper=True: also a sound UPPER bound v_ub on the same abstraction (None if the spec lacks
    reward_peaks / reward_ub_box, or terminal_value_ub when it has terminal states).  Terminal hooks for
    the upper bound: terminal_value_ub(box) -> value if the cell is CERTAINLY terminal (else None);
    terminal_value_may(box) -> the largest terminal value reachable in a cell that MAY be terminal (the
    landing value is then max(that, continuation)); omit it only if terminal values never exceed the
    continuation (e.g. a terminal value of 0 with non-negative rewards).
    obs_slices/slice_k: per-cell observation slicing of non-constant action maps (0 = off).
    succ_mode: 'box' | 'zono' (convex-hull successors; default spec.succ_mode or 'box').
    minimize: verify the minimised controller (identical value, smaller product).
    refine_rounds: adaptive (non-uniform) refinement — split the worst `refine_frac` intervals
    per dim by the optimistic-minus-pessimistic gap, re-verify; every round is sound, the best
    is reported."""
    if 0.0 < spec.gamma < 1.0:
        max_iters = max(max_iters, int(math.ceil(math.log(tol) / math.log(spec.gamma))) + 50)
    v_cert, A, V, _g, _u, hist = _run_refined(sma, spec, cell_width, "value", obs_slices, slice_k,
                                             succ_mode, minimize, refine_rounds, refine_frac,
                                             max_iters, tol, None, verbose)
    certified = v_cert >= threshold
    v_ub = _upper(A, spec, "value", max_iters, tol, None) if upper else None
    if verbose:
        print(f"\n{'='*56}\n  {spec.name} — pessimistic grid certificate")
        print(f"  cont-cells={A['Ncont']}×modes={len(A['modes'])}  |Q|={A['n_raw']}->{A['n_min']}  cw={cell_width}"
              + (f"  refine={refine_rounds}" if refine_rounds else ""))
        print(f"  V_cert (q_init) = {v_cert:.4f}   threshold {threshold}  "
              f"{'CERTIFIED ✓' if certified else 'NOT certified ✗'}")
        if upper:
            print(f"  V_ub   (q_init) = {v_ub:.4f}" if v_ub is not None else "  V_ub: unavailable (spec hooks)")
        print('='*56)
    return {"certified": certified, "v_cert": v_cert, "v_ub": v_ub, "V": V, "cont_cells": A["cont_cells"],
            "q_min": A["n_min"], "q_raw": A["n_raw"], "cells": A["Ncont"], "refine_hist": hist,
            "cert_sets": _cert_sets(A, V, spec)}


def formal_verify_reach_avoid(sma, spec, threshold=0.9, cell_width=0.1, horizon=None,
                              max_iters=600, tol=1e-4, verbose=True, diag_mode=None,
                              succ_mode=None, obs_slices=None, slice_k=4.0, minimize=True,
                              refine_rounds=0, refine_frac=0.25, upper=False):
    """Sound LOWER bound on P(reach GOAL ∧ avoid UNSAFE).  upper=True: also a sound UPPER bound p_ub,
    using spec.goal_cell_ub (cells that MAY be in the goal: over-approx) and spec.unsafe_cell_ub (cells
    CERTAINLY unsafe: under-approx); None if goal_cell_ub is missing.  Hooks spec.goal_cell / unsafe_cell may
    take (box) or (box, mode) — the mode form gives mode-dependent goals (e.g. heaven vs hell).
    GOAL cells must lie ENTIRELY in the goal (under-approx), UNSAFE any overlap (over-approx).
    diag_mode ('expsucc'|'expobs'|'expboth') is DIAGNOSTIC ONLY and unsound."""
    gfn = getattr(spec, "goal_cell", None); ufn = getattr(spec, "unsafe_cell", None)
    if gfn is None:
        raise ValueError("reach-avoid needs spec.goal_cell")
    ufn = ufn or (lambda box: False)
    rh = getattr(spec, "reach_horizon", None)
    if rh is not None and horizon is None:
        # success = reach WITHIN the episode horizon: VI from 0 after k sweeps is the robust k-step
        # reach probability, so stopping at any k <= rh (converged or not) is a sound lower bound
        max_iters = int(rh)
    p, A, P, goal, unsafe, hist = _run_refined(sma, spec, cell_width, "reach", obs_slices, slice_k,
                                               succ_mode, minimize, refine_rounds, refine_frac,
                                               max_iters, tol, horizon, verbose, diag_mode, gfn, ufn)
    certified = p >= threshold
    p_ub = (_upper(A, spec, "reach", max_iters, tol, horizon, getattr(spec, "goal_cell_ub", None),
                   getattr(spec, "unsafe_cell_ub", None)) if upper else None)
    if verbose:
        print(f"\n{'='*56}\n  {spec.name} — reach-avoid certificate")
        print(f"  cont-cells={A['Ncont']}×modes={len(A['modes'])}  |Q|={A['n_raw']}->{A['n_min']}  cw={cell_width}  "
              f"{('horizon '+str(horizon)) if horizon else 'indefinite'}")
        print(f"  P(reach ∧ avoid) >= {p:.4f}   threshold {threshold}  "
              f"{'CERTIFIED ✓' if certified else 'NOT certified ✗'}")
        print('='*56)
    any_goal = np.any([goal[mi] for mi in goal], axis=0)
    any_unsafe = np.any([unsafe[mi] for mi in unsafe], axis=0)
    return {"certified": certified, "p_cert": p, "p_ub": p_ub, "P": P, "cont_cells": A["cont_cells"],
            "goal": any_goal, "unsafe": any_unsafe, "refine_hist": hist,
            "cert_sets": _cert_sets(A, P, spec)}


def formal_verify_barrier(sma, spec, threshold=0.9, cell_width=0.1, horizon=None,
                          goal_absorbing=True, max_iters=600, tol=1e-4, verbose=True,
                          succ_mode=None, obs_slices=None, slice_k=4.0, minimize=True,
                          refine_rounds=0, refine_frac=0.25):
    """Robust SAFETY certificate: sound LOWER bound on P(never enter UNSAFE).  S starts at 1 and
    descends; each sweep is robust it-step safety.  Optional terminal GOAL = safe absorbing."""
    ufn = getattr(spec, "unsafe_cell", None)
    if ufn is None:
        raise ValueError("barrier certificate needs spec.unsafe_cell(box)")
    gfn = getattr(spec, "goal_cell", None) if goal_absorbing else None
    s, A, S, goal, unsafe, hist = _run_refined(sma, spec, cell_width, "safe", obs_slices, slice_k,
                                               succ_mode, minimize, refine_rounds, refine_frac,
                                               max_iters, tol, horizon, verbose, None, gfn, ufn)
    certified = s >= threshold
    if verbose:
        print(f"\n{'='*56}\n  {spec.name} — barrier / safety certificate")
        print(f"  cont-cells={A['Ncont']}×modes={len(A['modes'])}  |Q|={A['n_raw']}->{A['n_min']}  cw={cell_width}  "
              f"{('horizon '+str(horizon)) if horizon else 'indefinite'}")
        print(f"  P(avoid UNSAFE) >= {s:.4f}   (P(reach UNSAFE) <= {1-s:.4f})   "
              f"threshold {threshold}  {'CERTIFIED ✓' if certified else 'NOT certified ✗'}")
        print('='*56)
    return {"certified": certified, "s_cert": s, "p_unsafe": 1.0 - s, "S": S,
            "cont_cells": A["cont_cells"],
            "unsafe": np.any([unsafe[mi] for mi in unsafe], axis=0),
            "goal": np.any([goal[mi] for mi in goal], axis=0), "refine_hist": hist}
