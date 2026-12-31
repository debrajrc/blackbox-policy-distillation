"""
qrc.py — QRC: Quantized Recurrent Controller (a NEW black-box, certifiable distiller).

The strong black-box analogue of white-box QBN.  QBN (Koul et al. 2019) takes an EXISTING
LSTM and quantizes its hidden state with a ternary bottleneck — it needs the network weights.

Instead of quantizing a representation of the past, QRC TRAINS a small recurrent
controller FROM SCRATCH whose memory is a ternary vector, by BEHAVIORAL-CLONING the teacher's
action stream (black-box: plain rollouts, no weights, no hidden state):

    q_t = ternary( f(q_{t-1}, o_t) )      Bh-dim ternary memory  (straight-through)
    a_t ~ g(q_t, o_t)                     action head, trained to match the teacher's action

Why this is the RIGHT black-box memory:
  * the objective is the teacher's ACTION, not reconstruction -> capacity goes to
    action-relevant memory (the sufficient statistic), which is what the policy's own
    hidden state captures;
  * it is RECURRENT -> no horizon padding, no absolute-time artifact; the learned update f can
    LATCH a beacon into the state instead of leaving it in slot 0 of a huge sparse vector;
  * the ternary recurrent state IS the memory -> reachable codes are finite (|Q| <= 3^Bh,
    emergent like QBN) and q' = ternary(f(q,o)) is a genuine learned FSC transition.

Certifiable for free: the per-step ternary codes are handed to the SHARED extractor
`build_fsc_from_labels` -> the SAME obs-driven FSC and IMDP verifier as every other column, so
V_cert is directly comparable.  Black-box (rollouts only) -> also runs on the POMCPOW planner, unlike real QBN.

Knob: Bh (ternary memory width) = the size axis, |Q| <= 3^Bh, exactly QBN's --qbn-bits.
Emits a LEARN_STATS line (status=qrc, queries=0).
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces

from qbn import ternary, _codes_to_ids
from hidden_state_cluster import collect_rollouts, build_fsc_from_labels


class QRC(nn.Module):
    """Quantized-memory recurrent controller.  State q in {-1,0,+1}^Bh; update and action head
    are small MLPs; the recurrent (fed-back) state is ternary-quantized with a straight-through
    estimator, so the reachable states form a FINITE FSC with a learned transition."""
    def __init__(self, odim, adim, Bh=8, hidden=64):
        super().__init__()
        self.Bh = Bh
        self.obs_enc = nn.Sequential(nn.Linear(odim, hidden), nn.Tanh())
        self.upd = nn.Linear(hidden + Bh, Bh)          # (obs emb, prev state) -> pre-ternary logits
        self.act = nn.Sequential(nn.Linear(hidden + Bh, hidden), nn.Tanh(),
                                 nn.Linear(hidden, adim))
        self.q0_logits = nn.Parameter(torch.zeros(Bh))  # learned initial memory (ternary(0)=0 by default)

    def q0(self, batch):
        return ternary(torch.tanh(self.q0_logits)).unsqueeze(0).expand(batch, -1)

    def step(self, q, o):
        """Mealy step: from the CURRENT state q and CURRENT obs o, emit the action and the NEXT
        state — both keyed on (q, o).  This matches build_fsc_from_labels' convention exactly
        (action(q,OBS[t]) and transition q --OBS[t]--> q_next), so the fitted FSC reproduces the
        learned latch instead of an off-by-one that scrambles it."""
        e = self.obs_enc(o)
        h = torch.cat([e, q], -1)
        a = self.act(h)
        q_next = ternary(torch.tanh(self.upd(h)))
        return a, q_next

    def forward(self, obs_seq):
        """obs_seq: (B, T, odim).  Returns predicted actions (B, T, adim); the action at t is
        read from the state ACTIVE at t (q_t, before its update)."""
        B, T, _ = obs_seq.shape
        q = self.q0(B)
        A = []
        for t in range(T):
            a, q = self.step(q, obs_seq[:, t, :])
            A.append(a)
        return torch.stack(A, 1)

    @torch.no_grad()
    def codes_along(self, obs_seq):
        """The memory state ACTIVE at every step (the q that produced the action at t) for a
        single episode (T, odim) -> (T, Bh).  Starts at q0; label[t] = q_t."""
        q = self.q0(1)
        out = []
        for t in range(obs_seq.shape[0]):
            out.append(q[0].numpy())              # record the ACTIVE state, then advance
            _, q = self.step(q, obs_seq[t:t + 1, :])
        return np.asarray(out)


def _pack_episodes(OBS, ACT, EP):
    """Flat rollout arrays -> padded (B, Tmax, .) tensors + a (B, Tmax) validity mask."""
    seqs_o = [OBS[s:e] for (s, e) in EP]
    seqs_a = [ACT[s:e] for (s, e) in EP]
    B = len(seqs_o); Tmax = max(len(s) for s in seqs_o)
    odim, adim = OBS.shape[1], ACT.shape[1]
    O = np.zeros((B, Tmax, odim), np.float32)
    A = np.zeros((B, Tmax, adim), np.float32)
    M = np.zeros((B, Tmax), np.float32)
    for i, (o, a) in enumerate(zip(seqs_o, seqs_a)):
        O[i, :len(o)] = o; A[i, :len(a)] = a; M[i, :len(o)] = 1.0
    return torch.tensor(O), torch.tensor(A), torch.tensor(M), odim, adim


def _act_to_env(a, aspace):
    """Map the net's (regressed) action to a valid env action for the STUDENT rollout."""
    a = np.asarray(a, float).ravel()
    if isinstance(aspace, spaces.Discrete):
        return int(np.clip(round(float(a[0])), 0, aspace.n - 1))
    lo = np.asarray(aspace.low, float).ravel(); hi = np.asarray(aspace.high, float).ravel()
    return np.clip(a, lo, hi).astype(np.float32)


def _student_rollout_teacher_label(net, model, make_env, n_episodes, H, seed, omu, osd,
                                   aspace, ce_tol, ce_only):
    """DAgger step: roll out the CURRENT student in the env, and QUERY the teacher for its action
    at every student-visited step (advancing the teacher's own state along the student's obs
    trajectory).  Returns per-episode (obs, TEACHER-action) sequences to aggregate, the CE count
    (student != teacher), and the total teacher-query steps.  ce_only keeps only trajectories that
    contain at least one disagreement (the counterexample-bearing ones)."""
    rng = np.random.default_rng(seed)
    disc = isinstance(aspace, spaces.Discrete)
    new_obs, new_act, n_ce, n_steps = [], [], 0, 0
    for _ in range(n_episodes):
        e = make_env(); obs, _ = e.reset(seed=int(rng.integers(0, 1_000_000)))
        q = net.q0(1); tstate, es = None, True
        ep_o, ep_a, ep_has_ce = [], [], False
        for _ in range(H):
            o = np.asarray(obs, float).flatten()
            on = torch.tensor(((o - omu) / osd), dtype=torch.float32).reshape(1, -1)
            with torch.no_grad():
                a_s, q = net.step(q, on)
            a_s = a_s.numpy().ravel()
            a_t, tstate = model.predict(o.reshape(1, -1).astype(np.float32), state=tstate,
                                        episode_start=np.array([es]), deterministic=True)
            es = False
            a_t = np.asarray(a_t, float).flatten()
            n_steps += 1
            ep_o.append(o); ep_a.append(a_t)                 # label with the TEACHER's action
            is_ce = (round(float(a_s[0])) != round(float(a_t[0]))) if disc else \
                    (float(np.linalg.norm(a_s - a_t)) > ce_tol)
            if is_ce:
                n_ce += 1; ep_has_ce = True
            obs, r, term, trunc, _ = e.step(_act_to_env(a_s, aspace))  # STEP with the student action
            if term or trunc:
                break
        if (not ce_only) or ep_has_ce:
            new_obs.append(np.asarray(ep_o, float)); new_act.append(np.asarray(ep_a, float))
    return new_obs, new_act, n_ce, n_steps


def _labels_and_fsc(net, OBS, ACT, EP, omu, osd, adim, action_map, max_depth, seed):
    """Roll the trained net along every episode -> per-step ternary label -> shared FSC extractor.
    Used both for the final controller and for per-round DAgger evaluation."""
    net.eval()
    om = torch.tensor((OBS - omu) / osd, dtype=torch.float32)
    labels = np.empty(len(OBS), dtype=np.int64)
    for (s, e) in EP:
        labels[s:e] = _codes_to_ids(net.codes_along(om[s:e]))
    init_state = int(np.bincount([int(labels[s]) for (s, _) in EP]).argmax())
    fsc = build_fsc_from_labels(OBS, ACT, EP, labels, init_state, adim,
                                action_map=action_map, max_depth=max_depth, seed=seed)
    net.train()
    return labels, init_state, fsc


def _eval_fsc(fsc, make_env, H, gamma, n_eval, seed):
    """Mean±sd discounted return of the EXTRACTED FSC over n_eval fresh env episodes (the
    deployable object — not the raw net, not the mid-rollout student)."""
    rng = np.random.default_rng(seed); R = []
    for _ in range(n_eval):
        e = make_env(); obs, _ = e.reset(seed=int(rng.integers(0, 1_000_000)))
        q = fsc.initial_state; g, d = 0.0, 1.0
        for _ in range(H):
            o = np.asarray(obs, float).flatten()
            a = fsc._predict_action(q, o); q = fsc.id_to_label[fsc._predict_label(q, o)][0]
            obs, r, term, trunc, _ = e.step(np.asarray(a).flatten()); g += d * r; d *= gamma
            if term or trunc:
                break
        R.append(g)
    return float(np.mean(R)), float(np.std(R))


def distill_qrc(model, make_env, Bh=8, epochs=400, n_episodes=60, H=200, seed=0,
                action_map="constant", lr=3e-3, hidden=64, max_depth=8,
                dagger_rounds=0, dagger_episodes=None, ce_only=False, ce_tol_frac=0.15,
                gamma=1.0, eval_episodes=0, eval_seed=987654321,
                return_internals=False, round_callback=None, verbose=True):
    """Distil `model` into a finite controller by cloning its action stream with a ternary-memory
    recurrent net (black-box: rollouts only).  |Q| EMERGES from Bh (<= 3^Bh).  Returns a
    ClusteredFSC (same interface / verifier as every other distiller).

    dagger_rounds > 0 adds COUNTEREXAMPLE PROCESSING (DAgger, Ross et al. 2011): each round rolls out the current student, QUERIES the teacher along
    the student's own trajectory, and aggregates those (obs, teacher-action) pairs before
    retraining.  This supervises the states the DEPLOYED controller actually reaches, fixing plain
    BC's covariate shift.  ce_only keeps only the counterexample-bearing trajectories (student !=
    teacher).  Still black-box (only queries a=teacher(history)) -> runs on the planner too."""
    t0 = time.time()
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    # 1) black-box rollouts (need_hidden=False)
    _X, OBS, ACT, EP, _dim, adim = collect_rollouts(model, make_env, n_episodes, H, seed,
                                                     need_hidden=False)
    OBS = np.asarray(OBS, float); ACT = np.asarray(ACT, float)
    # standardise obs from the INITIAL data (kept fixed so the net's input scale is stable across
    # DAgger rounds); actions kept raw for the BC target
    omu, osd = OBS.mean(0), OBS.std(0) + 1e-6
    odim = OBS.shape[1]
    aspace = make_env().action_space
    if isinstance(aspace, spaces.Discrete):
        ce_tol = 0.5
    else:
        rng_a = float(np.mean(np.asarray(aspace.high, float) - np.asarray(aspace.low, float)))
        ce_tol = ce_tol_frac * rng_a

    net = QRC(odim, adim, Bh=Bh, hidden=hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    def _train():
        OBSn = (OBS - omu) / osd
        O, A, Mask, _od, _ad = _pack_episodes(OBSn, ACT, EP)
        denom = Mask.sum() * adim
        snap = (copy.deepcopy(net.state_dict()), copy.deepcopy(opt.state_dict()))

        def _fit(clip):
            for ep in range(epochs):
                pred = net(O)
                loss = (((pred - A) ** 2).sum(-1) * Mask).sum() / denom
                if not torch.isfinite(loss):
                    return float("nan")
                opt.zero_grad(); loss.backward()
                if clip is not None:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
                opt.step()
            return float(loss.detach())
        mse = _fit(None)
        # NaN guard: BPTT through long episodes (e.g. 1000-step episodes) can diverge.  Roll the
        # round back and retrain it with gradient clipping; if that diverges too, keep the previous
        # round's net.  Rounds that never diverge are untouched (results elsewhere unchanged).
        if not np.isfinite(mse):
            net.load_state_dict(snap[0]); opt.load_state_dict(snap[1])
            mse = _fit(1.0)
            if verbose:
                print(f"    [qrc] loss diverged -> retrained this round with grad clipping (MSE={mse:.4f})")
            if not np.isfinite(mse):
                net.load_state_dict(snap[0]); opt.load_state_dict(snap[1])
                print("    [qrc] still diverging -> kept the previous round's net")
        return mse

    # 2) BC + DAgger/CE rounds  (round 0 = plain BC "before"; last round = "after")
    #    KEEP-BEST: DAgger is non-monotonic (it can find then destroy a good controller), so we
    #    retain the FSC of the best-eval round and deploy THAT, not the final round.
    query_steps = len(OBS); ce_total = 0
    ra_trace = []                                             # (round, tag, |Q|, ret, sd)
    best_round = None                                         # (ret, fsc) of the best-eval round
    for r in range(dagger_rounds + 1):
        mse = _train()
        fsc_r = None
        if eval_episodes > 0 or round_callback is not None:  # extract the round-r FSC (deployable object)
            _, _, fsc_r = _labels_and_fsc(net, OBS, ACT, EP, omu, osd, adim, action_map, max_depth, seed)
        if round_callback is not None:                       # per-round hook: (round, FSC, cumulative queries)
            round_callback(r, fsc_r, query_steps)
        if eval_episodes > 0:                                # rollout-evaluate the EXTRACTED FSC now
            mret, sret = _eval_fsc(fsc_r, make_env, H, gamma, eval_episodes, eval_seed)
            tag = "BC(before)" if r == 0 else (f"CE{r}(after)" if r == dagger_rounds else f"CE{r}")
            ra_trace.append((r, tag, len(fsc_r.partition_rules), mret, sret))
            if best_round is None or mret > best_round[0]:
                best_round = (mret, fsc_r)                    # keep-best
            if verbose:
                print(f"    [qrc] round {r} [{tag}]  MSE={mse:.4f}  |Q|={len(fsc_r.partition_rules)}  "
                      f"eval return = {mret:.3f} ± {sret:.3f}  (data steps={len(OBS)})")
        elif verbose:
            print(f"    [qrc] round {r}  BC MSE = {mse:.4f}  (data steps = {len(OBS)})")
        if r == dagger_rounds:
            break
        net.eval()
        n_ep = dagger_episodes if dagger_episodes is not None else n_episodes
        no, na, nce, nst = _student_rollout_teacher_label(
            net, model, make_env, n_ep, H, seed + 1000 * (r + 1), omu, osd, aspace, ce_tol, ce_only)
        net.train()
        query_steps += nst; ce_total += nce
        if verbose:
            kept = sum(len(o) for o in no)
            print(f"    [qrc] DAgger round {r}: queried teacher {nst} steps, {nce} CEs, "
                  f"aggregated {len(no)} trajs / {kept} steps")
        if not no:                                            # ce_only and student already agrees
            if verbose:
                print(f"    [qrc] no counterexample trajectories -> converged at round {r}")
            break
        for o_ep, a_ep in zip(no, na):
            s = len(OBS)
            OBS = np.vstack([OBS, o_ep]); ACT = np.vstack([ACT, a_ep]); EP.append((s, len(OBS)))

    # 3+4) label every step by its ternary memory state -> shared extraction -> ClusteredFSC
    labels, init_state, fsc = _labels_and_fsc(net, OBS, ACT, EP, omu, osd, adim,
                                              action_map, max_depth, seed)
    if best_round is not None:                               # KEEP-BEST: deploy the best-eval round
        fsc = best_round[1]
    dt = time.time() - t0
    if verbose:
        n_codes = len(set(labels.tolist()))
        print(f"  [qrc] Bh={Bh} (cap 3^{Bh}={3 ** Bh}) recurrent-BC memory -> {n_codes} reachable "
              f"codes, |Q|={len(fsc.partition_rules)}, init=q{init_state}, {len(OBS)} steps "
              f"(dagger_rounds={dagger_rounds}, ce_only={ce_only}), action_map={action_map}")
    print(f"LEARN_STATS iterations={dagger_rounds + 1} status=qrc Q={len(fsc.partition_rules)} "
          f"time={dt:.1f} queries=0 query_steps={query_steps} ce_steps={ce_total}")
    if ra_trace:                                             # before/after DAgger rollout-return trace
        print("QRC_DAGGER_TRACE " + " ; ".join(
            f"r{r}({tag}):Q={q}:ret={m:.3f}±{s:.3f}" for (r, tag, q, m, s) in ra_trace))
    if return_internals:                                     # for diagnostics (net vs FSC, extraction)
        return {"fsc": fsc, "net": net, "omu": omu, "osd": osd,
                "OBS": OBS, "ACT": ACT, "EP": EP, "labels": labels, "aspace": aspace}
    return fsc


if __name__ == "__main__":
    # standalone smoke test.
    #   python qrc.py --env tmaze --model rppo_heaven_hell_L10 --bits 3 --epochs 300
    import argparse
    from sb3_contrib import RecurrentPPO
    from bench_specs import SPECS

    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="tmaze")
    ap.add_argument("--model", default=None, help="teacher zip base (default: the spec's)")
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--action-map", default="constant")
    ap.add_argument("--dagger-rounds", type=int, default=0,
                    help="counterexample-processing rounds (DAgger); 0 = plain BC")
    ap.add_argument("--ce-only", action="store_true",
                    help="aggregate only counterexample-bearing trajectories (student != teacher)")
    args = ap.parse_args()

    spec, Mod, base_model, H = SPECS[args.env]
    Env = Mod.__dict__[[k for k in Mod.__dict__ if k.endswith("Env")][0]]
    GAMMA = spec.gamma
    model = RecurrentPPO.load(args.model or base_model)

    fsc = distill_qrc(model, Env, Bh=args.bits, epochs=args.epochs,
                      n_episodes=args.episodes, H=H, action_map=args.action_map,
                      dagger_rounds=args.dagger_rounds, ce_only=args.ce_only,
                      gamma=GAMMA, eval_episodes=(100 if args.dagger_rounds > 0 else 0))

    rng = np.random.default_rng(0); R = []
    for _ in range(100):
        e = Env(); obs, _ = e.reset(seed=int(rng.integers(0, 1_000_000)))
        q = fsc.initial_state; g, d = 0.0, 1.0
        for _ in range(H):
            o = np.asarray(obs).flatten()
            a = fsc._predict_action(q, o); q = fsc.id_to_label[fsc._predict_label(q, o)][0]
            obs, r, term, trunc, _ = e.step(np.asarray(a).flatten()); g += d * r; d *= GAMMA
            if term or trunc: break
        R.append(g)
    print(f"  QRC-FSC return = {np.mean(R):.3f} ± {np.std(R):.3f}  (|Q|={len(fsc.partition_rules)})")
