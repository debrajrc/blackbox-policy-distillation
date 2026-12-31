"""
hidden_state_cluster.py — WHITE-BOX distillation baseline.

Distils a RecurrentPPO teacher into a finite controller by CLUSTERING the LSTM
hidden state (Koul et al. 2019; Carr–Jansen–Topcu).  Unlike query-only QRC (qrc.py), this
needs WHITE-BOX access to the network's recurrent state.

Output: a `ClusteredFSC` that exposes the s-MA interface
(partition_rules / id_to_label / action_maps / initial_state / _predict_label /
_predict_action), so it plugs into the SAME evaluators and verifiers — verification
is distiller-agnostic.

Pipeline:
  1. Roll the teacher; at each step record (memory = LSTM state producing the action,
     observation, action).  Memory at t=0 is the zero initial state.
  2. KMeans(K) on the memory vectors → K discrete memory states (|Q| = K).
  3. Per cluster q: classify obs → successor cluster (the partition φ_q) and fit a
     constant/linear action map per successor — mirroring the s-MA structure.
"""
import numpy as np
from collections import defaultdict
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import Ridge


def _flat(state):
    """Flatten a (possibly nested) sb3 LSTM state into a 1-D vector."""
    if state is None:
        return None
    if isinstance(state, np.ndarray):
        return state.ravel()
    if isinstance(state, (tuple, list)):
        parts = [_flat(x) for x in state]
        parts = [p for p in parts if p is not None]
        return np.concatenate(parts) if parts else None
    try:
        return np.asarray(state).ravel()
    except Exception:
        return None


class ClusteredFSC:
    """Finite controller with the s-MA interface (for eval + verification)."""
    def __init__(self, initial_state, partition_rules, id_to_label, action_maps):
        self.initial_state = initial_state
        self.partition_rules = partition_rules
        self.id_to_label = id_to_label
        self.action_maps = action_maps

    def _predict_label(self, q, obs):
        r = self.partition_rules[q]
        if isinstance(r, (int, np.integer)):
            return int(r)
        return int(r.predict(np.asarray(obs, float).reshape(1, -1))[0])

    def _predict_action_from_map(self, m, obs):
        if m[0] == "constant":
            return np.asarray(m[1], float)
        return np.asarray(m[1].predict(np.asarray(obs, float).reshape(1, -1))[0], float).ravel()

    def _predict_action(self, q, obs):
        return self._predict_action_from_map(self.action_maps[q][self._predict_label(q, obs)], obs)


def collect_rollouts(model, make_env, n_episodes, H, seed=0, need_hidden=True):
    """Roll out the teacher; return (X, OBS, ACT, EP, dim, adim) where
    X[t] = flattened LSTM memory that produced action t (zeros at episode start),
    EP = list of (start,end) index ranges per episode.

    need_hidden=False skips the LSTM-memory extraction entirely (X is None, dim 0).  The
    white-box distillers (clustering, QBN) need X; a BLACK-BOX teacher does
    not — and a planner oracle has no flat hidden state to extract, so forcing it would
    crash here.  OBS/ACT/EP are collected identically either way."""
    rng = np.random.default_rng(seed)
    HID, OBS, ACT, EP = [], [], [], []
    for _ in range(n_episodes):
        e = make_env(); obs, _ = e.reset(seed=int(rng.integers(0, 1_000_000)))
        lstm, es, prev, start = None, True, None, len(OBS)
        for _ in range(H):
            HID.append(prev)
            OBS.append(np.asarray(obs, float).flatten())
            a, lstm = model.predict(np.asarray(obs, np.float32).reshape(1, -1),
                                    state=lstm, episode_start=np.array([es]), deterministic=True)
            es = False
            ACT.append(np.asarray(a, float).flatten())
            prev = _flat(lstm) if need_hidden else None
            obs, r, term, trunc, _ = e.step(a)
            if term or trunc:
                break
        EP.append((start, len(OBS)))
    dim = next((len(h) for h in HID if h is not None), 0)
    adim = len(ACT[0])
    X = np.array([h if h is not None else np.zeros(dim) for h in HID]) if dim else None
    return X, OBS, ACT, EP, dim, adim


def build_fsc_from_labels(OBS, ACT, EP, labels, init_state, adim,
                          action_map="constant", max_depth=8, seed=0,
                          include_terminal=False):
    """Given a memory-state label per step, read off the transition partition and
    action maps behaviourally and assemble a ClusteredFSC.  Shared by the k-means
    (clustering) and QBN distillers — only the way `labels` is produced differs.

    include_terminal: by default the LAST step of each episode is dropped (it has no
    successor, so it carries no (obs -> next_q) transition).  On envs whose DECISIVE
    action is terminal (e.g. the signposted T-maze's junction turn), that silently
    discards the only action that matters, yielding a never-turning controller.  Setting
    this True records the terminal step as a SELF-LOOP (next_q = q) so its action is kept.
    Default False."""
    labels = np.asarray(labels, dtype=int)
    data = defaultdict(lambda: {"o": [], "nq": [], "a": []})
    for (s, en) in EP:
        for t in range(s, en):
            q = int(labels[t])
            if t < en - 1:
                nq = int(labels[t + 1])
            elif include_terminal:
                nq = q                                     # terminal step: self-loop, keep its action
            else:
                continue                                   # drop the successor-less last step
            data[q]["o"].append(OBS[t]); data[q]["nq"].append(nq); data[q]["a"].append(ACT[t])

    Q = sorted(set(labels.tolist()) | {int(init_state)})
    partition_rules, id_to_label, action_maps = {}, {}, {}
    lab_ctr = 0
    for q in Q:
        d = data.get(q)
        if not d or len(d["o"]) == 0:                          # unreached / terminal: self-loop
            lab = lab_ctr; lab_ctr += 1
            partition_rules[q] = lab
            id_to_label[lab] = (q, tuple([0.0] * adim))
            action_maps[q] = {lab: ("constant", np.zeros(adim))}
            continue
        O = np.array(d["o"]); NQ = np.array(d["nq"]); A = np.array(d["a"])
        amaps, nq2lab = {}, {}
        for nq in sorted(set(NQ.tolist())):
            lab = lab_ctr; lab_ctr += 1; nq2lab[nq] = lab
            mask = NQ == nq
            mean_a = A[mask].mean(0)
            id_to_label[lab] = (int(nq), tuple(map(float, mean_a)))
            if action_map == "linear" and mask.sum() >= 3:
                amaps[lab] = ("sklearn", Ridge(alpha=1.0).fit(O[mask], A[mask]))
            else:
                amaps[lab] = ("constant", mean_a.astype(float))
        action_maps[q] = amaps
        loc = np.array([nq2lab[int(nq)] for nq in NQ])
        partition_rules[q] = (int(loc[0]) if len(nq2lab) == 1 else
                              DecisionTreeClassifier(max_depth=max_depth, random_state=seed).fit(O, loc))
    return ClusteredFSC(int(init_state), partition_rules, id_to_label, action_maps)


def distill_clustering(model, make_env, K=4, n_episodes=60, H=200, seed=0,
                       action_map="constant", max_depth=8, verbose=True):
    X, OBS, ACT, EP, dim, adim = collect_rollouts(model, make_env, n_episodes, H, seed)
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(X)
    labels = km.labels_
    init_state = int(km.predict(np.zeros((1, dim)))[0])
    fsc = build_fsc_from_labels(OBS, ACT, EP, labels, init_state, adim,
                                action_map=action_map, max_depth=max_depth, seed=seed)
    if verbose:
        print(f"  [clustering] |Q|={len(fsc.partition_rules)} (K={K}), init=q{init_state}, "
              f"{len(X)} steps, action_map={action_map}")
    return fsc
