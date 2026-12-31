"""
qbn.py — WHITE-BOX distillation via a Quantized Bottleneck Network (QBN)
(Koul, Greydanus & Fern, ICLR 2019, "Learning Finite State Representations of
Recurrent Policy Networks").

Idea.  A recurrent policy's memory is a CONTINUOUS LSTM hidden state.  To obtain a
FINITE controller we learn a discretisation of that state: an autoencoder whose
bottleneck is forced to take TERNARY values (each unit ∈ {-1, 0, +1}), trained to
reconstruct the hidden state.  The discrete code keeps the information the policy
actually uses, and each distinct REACHABLE code becomes one memory state, so
|Q| ≤ 3^{Bh} (Bh = bottleneck width) — the size EMERGES from the data rather than
being fixed a priori like k-means K.

Scope of this implementation (deliberate — see the paper's baseline description).
This is the "quantised-bottleneck clustering" variant: we quantise the HIDDEN STATE
only, train on RECONSTRUCTION loss only, and hand the per-step code labels to the
SHARED extractor `hidden_state_cluster.build_fsc_from_labels`.  Downstream this is
IDENTICAL to the k-means `cluster` distiller — the ONLY difference is how memory
states are defined (learned ternary codes vs k-means centroids).  Same extractor →
same observation-driven FSC → same verifier, so the QBN column is directly
comparable to the others.  (The full Koul et al. method additionally bottlenecks the
observations, fine-tunes through the frozen policy, and enumerates/minimises a Moore
machine; that is a different, stronger baseline and is intentionally NOT done here.)

WHITE-BOX: it reads the network's hidden state, so — like `cluster`/`qbn` — it cannot
run on a planner oracle (there is no hidden state to quantise).

Requires PyTorch (already a dependency via stable-baselines3).
"""
import numpy as np
import torch
import torch.nn as nn

from hidden_state_cluster import collect_rollouts, build_fsc_from_labels


# ── ternary quantiser with a straight-through estimator ───────────────────────
# forward: hard-threshold to {-1,0,+1} at ±0.5.  backward: pass the gradient
# through unchanged (the STE trick), so the discrete step is differentiable enough
# to train the surrounding autoencoder.
class _Ternary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.where(x > 0.5, torch.ones_like(x),
                           torch.where(x < -0.5, -torch.ones_like(x),
                                       torch.zeros_like(x)))

    @staticmethod
    def backward(ctx, g):
        return g


def ternary(x):
    return _Ternary.apply(x)


class QBN(nn.Module):
    """Autoencoder dim → hidden → (tanh) → Bh → [ternary] → hidden → dim.

    The pre-bottleneck tanh keeps the code logits in (-1, 1) so the ±0.5 thresholds
    land in a well-scaled region; the ternary layer discretises them to {-1,0,+1}.
    """
    def __init__(self, dim, Bh=8, hidden=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, Bh), nn.Tanh())
        self.dec = nn.Sequential(nn.Linear(Bh, hidden), nn.Tanh(),
                                 nn.Linear(hidden, dim))

    def forward(self, h):
        z = self.enc(h)
        code = ternary(z)
        return self.dec(code), code

    @torch.no_grad()
    def code(self, h):
        """The ternary code for a batch of (already standardised) hidden states."""
        return ternary(self.enc(h))


def _codes_to_ids(codes):
    """Map ternary codes (N, Bh) ∈ {-1,0,+1} to unique integer state ids by reading
    each code as a base-3 number (shift {-1,0,1} → {0,1,2} first)."""
    codes = np.asarray(codes, dtype=int)
    _, Bh = codes.shape
    pow3 = 3 ** np.arange(Bh)
    return ((codes + 1) * pow3[None, :]).sum(1)


def distill_qbn(model, make_env, Bh=8, epochs=400, n_episodes=60, H=200, seed=0,
                action_map="constant", batch=256, lr=1e-3, hidden=128, dagger_rounds=0,
                eval_episodes=0, gamma=1.0, verbose=True):
    """Distil `model` (a RecurrentPPO teacher) into a finite controller whose memory
    states are the reachable ternary codes of a QBN fit to the LSTM hidden state.
    |Q| EMERGES from the data (bounded by 3^Bh) — the bottleneck width Bh is the only
    size knob, exactly as in Koul et al. (no post-hoc merge).

    dagger_rounds > 0 (QBN†+CE, not in Koul et al.): the counterexample rounds QRC uses — roll out
    the extracted controller, query the teacher along the student's trajectories (recording the
    teacher's hidden states there), keep training the SAME autoencoder on all hidden states so far,
    re-extract; deploy the round with the best validation return (dagger_fsc.validate).  Memory
    states stay codes of the teacher's own hidden state; only the data covers the states the
    extracted controller reaches.  dagger_rounds = 0 is byte-identical to the plain method.

    Returns a ClusteredFSC (same interface as every other distiller) or raises if the
    teacher exposes no hidden state (QBN is white-box)."""
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    # 1) roll the teacher out; X[t] = the LSTM hidden state that produced action t
    #    (zeros at each episode start).  need_hidden=True is the white-box access.
    X, OBS, ACT, EP, dim, adim = collect_rollouts(model, make_env, n_episodes, H, seed)
    if dim == 0 or X is None:
        raise RuntimeError("QBN is white-box: the teacher exposes no hidden state to "
                           "quantise (e.g. a planner oracle).  Use a black-box distiller.")

    # 2) standardise the hidden states so the autoencoder trains stably (statistics of the
    #    INITIAL data, kept fixed across counterexample rounds, as QRC does for its inputs)
    mu = X.mean(0); sd = X.std(0) + 1e-6

    # 3) the ternary autoencoder (trained further, not re-initialised, in later rounds)
    qbn = QBN(dim, Bh=Bh, hidden=hidden)
    opt = torch.optim.Adam(qbn.parameters(), lr=lr)
    rng = np.random.default_rng(seed)

    def _round(X, OBS, ACT, EP):
        Xn = torch.tensor((X - mu) / sd, dtype=torch.float32)
        N = len(Xn)
        bs = min(batch, N)
        for ep in range(epochs):
            idx = rng.permutation(N)
            running = 0.0
            for i in range(0, N, bs):
                xb = Xn[idx[i:i + bs]]
                recon, _ = qbn(xb)
                loss = ((recon - xb) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                running += float(loss) * len(xb)
            if verbose and (ep % max(1, epochs // 5) == 0 or ep == epochs - 1):
                print(f"    [qbn] epoch {ep:4d}  recon MSE = {running / N:.4f}")
        # 4) discretise every step's hidden state → integer memory-state label
        labels = _codes_to_ids(qbn.code(Xn).numpy())
        # 5) the initial memory state = the code of the zero hidden state (episode start),
        #    passed through the SAME standardisation
        z0 = torch.tensor((np.zeros((1, dim)) - mu) / sd, dtype=torch.float32)
        init_state = int(_codes_to_ids(qbn.code(z0).numpy())[0])
        # 6) shared extraction: obs → next-code partition (decision tree) + per-code
        #    action maps → a ClusteredFSC, shared with QRC.
        fsc = build_fsc_from_labels(OBS, ACT, EP, labels, init_state, adim,
                                    action_map=action_map, seed=seed)
        if verbose:
            n_codes = len(set(labels.tolist()))
            print(f"  [qbn] Bh={Bh} (cap 3^{Bh}={3 ** Bh}) -> {n_codes} reachable codes, "
                  f"|Q|={len(fsc.partition_rules)}, init=q{init_state}, "
                  f"{N} steps, action_map={action_map}")
        return fsc

    fsc = _round(X, OBS, ACT, EP)
    if dagger_rounds <= 0:
        return fsc

    from dagger_fsc import fsc_rollout_teacher_label, validate
    OBS = list(OBS); ACT = list(ACT); EP = list(EP); X = np.asarray(X, float)
    query_steps, ce_total, trace = len(OBS), 0, []
    best = None
    for r in range(dagger_rounds + 1):
        if r > 0:
            o2, a2, h2, ep2, nst, nce = fsc_rollout_teacher_label(
                fsc, model, make_env, n_episodes, H, seed + 1000 * r, need_hidden=True)
            query_steps += nst; ce_total += nce
            off = len(OBS)
            X = np.vstack([X, np.array([h if h is not None else np.zeros(dim) for h in h2])])
            OBS += o2; ACT += a2; EP += [(s + off, e + off) for (s, e) in ep2]
            if verbose:
                print(f"    [qbn] CE round {r}: queried teacher {nst} steps ({nce} disagreements)")
            fsc = _round(X, OBS, ACT, EP)
        mret, sret = validate(fsc, make_env, H, gamma, eval_episodes or 100)
        trace.append((r, len(fsc.partition_rules), mret, sret))
        if verbose:
            print(f"    [qbn] round {r}  |Q|={len(fsc.partition_rules)}  validation return = {mret:.3f} ± {sret:.3f}")
        if best is None or mret > best[0]:
            best = (mret, fsc)
    print(f"LEARN_STATS iterations={dagger_rounds + 1} status=qbn Q={len(best[1].partition_rules)} "
          f"queries=0 query_steps={query_steps} ce_steps={ce_total}")
    print("QBN_DAGGER_TRACE " + " ; ".join(f"r{r}:Q={q}:ret={m:.3f}±{sd_:.3f}" for (r, q, m, sd_) in trace))
    return best[1]

if __name__ == "__main__":
    # standalone smoke test against any registered benchmark with a trained teacher.
    #   python qbn.py --env tmaze --model rppo_heaven_hell_L10 --bits 3 --epochs 200
    import argparse
    from sb3_contrib import RecurrentPPO
    from bench_specs import SPECS

    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="tmaze")
    ap.add_argument("--model", default=None, help="teacher zip base (default: the spec's)")
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--action-map", default="constant")
    args = ap.parse_args()

    spec, Mod, base_model, H = SPECS[args.env]
    Env = Mod.__dict__[[k for k in Mod.__dict__ if k.endswith("Env")][0]]
    GAMMA = spec.gamma
    model = RecurrentPPO.load(args.model or base_model)

    fsc = distill_qbn(model, Env, Bh=args.bits, epochs=args.epochs,
                      n_episodes=args.episodes, H=H, action_map=args.action_map)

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
    print(f"  QBN-FSC return = {np.mean(R):.3f} ± {np.std(R):.3f}  "
          f"(|Q|={len(fsc.partition_rules)})")
