"""
discrepancy.py — empirical eta-discrepancy rate p_hat for a distilled controller, on the
TEACHER's history distribution (h ~ mu_pi), as Theorem 3 / Lemma 1 require.

For each held-out seed we distil the FSC (QRC / QRC+CE / QBN), roll out the TEACHER N times,
track the student FSC along the TEACHER's observation trajectory, and mark an episode as
eta-discrepant iff  max_t ||pi(h_t) - pi_hat(h_t)|| > eta  for some t <= H
(Disc_eta in the paper).  p_hat = (# discrepant episodes)/N; we report mean +- sd over seeds,
and the count of seeds with k=0 (which get Lemma 1's sharper bound p_eta <= log(1/delta)/N).

  eta = eta_frac * (a_hi - a_lo)   [scale-free, as in Sec 3.3];  eta_frac=0.25 (paper's eta).
  The norm matches qrc.py's CE marker: L2 for continuous actions, rounded-id for discrete.

  venv/bin/python discrepancy.py --env corridor  --method QRC+CE --bits 5 --dagger 4 \
      --n 500 --seeds "3 4 5 6 7 8 9 10 11 12"
Cost: teacher rollouts you already generate + a cheap FSC forward pass (no verifier, no retrain).
"""
import argparse, os, contextlib, math
import numpy as np
from bench_specs import SPECS
from sb3_contrib import RecurrentPPO
from gymnasium import spaces


@contextlib.contextmanager
def _silence():
    with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
        yield


def _eta(aspace, eta_frac):
    lo = np.asarray(aspace.low, float).ravel(); hi = np.asarray(aspace.high, float).ravel()
    return eta_frac * float(np.max(hi - lo))            # scalar tol on the action range


def action_map_for(env):
    return "linear" if env in ("roomba_bumper", "lightdark") else "constant"


def distill(model, EnvCls, spec, method, bits, dagger, seed, H, amap):
    """Distil the deployed FSC for (method, bits, dagger) -- same path the tables use."""
    from qrc import distill_qrc
    from qbn import distill_qbn
    if method == "QBN":
        return distill_qbn(model, EnvCls, Bh=bits, epochs=400, n_episodes=60, H=H, seed=seed,
                           action_map=amap)
    return distill_qrc(model, EnvCls, Bh=bits, epochs=400, n_episodes=60, H=H, seed=seed,
                       action_map=amap, dagger_rounds=(dagger if method == "QRC+CE" else 0),
                       gamma=spec.gamma, eval_episodes=(100 if method == "QRC+CE" else 0))


def configs_from_tsv(env, path="logs/final_configs.tsv"):
    """Return {method: (bits, dagger)} for env from final_configs.tsv (qrc/qrcD/qbn rows)."""
    out = {}
    if not os.path.exists(path):
        return out
    tag = {"qrc": ("QRC", 0), "qrcD": ("QRC+CE", 4), "qbn": ("QBN", 0)}
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 3 and p[0] == env and p[1] in tag:
                method, dag = tag[p[1]]
                out[method] = (int("".join(c for c in p[2] if c.isdigit())), dag)
    return out


def _fsc_action(sma, q, obs):
    lab = sma._predict_label(q, obs)
    a = sma._predict_action_from_map(sma.action_maps[q][lab], obs)
    return np.asarray(a, float).ravel(), sma.id_to_label[lab][0]


def episode_max_gaps(model, sma, EnvCls, H, n, disc, seed=0):
    """Per-episode MAX action gap  sup_t ||pi(h_t) - pi_hat(h_t)||  over N TEACHER rollouts
    (student tracked along the teacher's own obs trajectory; env stepped with the TEACHER
    action).  Returns an (N,) array in ABSOLUTE action units -- threshold it at any eta to get
    p_hat(eta) = mean(gaps > eta), so ONE rollout pass yields the whole p_hat-vs-eta curve."""
    rng = np.random.default_rng(seed); gaps = np.empty(n)
    for i in range(n):
        e = EnvCls(max_steps=H); obs, _ = e.reset(seed=int(rng.integers(0, 1_000_000)))
        q = sma.initial_state; lstm = None; es = True; g = 0.0
        for _ in range(H):
            o = np.asarray(obs, float).flatten()
            a_hat, q = _fsc_action(sma, q, obs)                      # student along teacher history
            a_t, lstm = model.predict(o.reshape(1, -1).astype(np.float32), state=lstm,
                                      episode_start=np.array([es]), deterministic=True); es = False
            a_t = np.asarray(a_t, float).ravel()
            step_gap = float(round(float(a_hat[0])) != round(float(a_t[0]))) if disc \
                       else float(np.linalg.norm(a_hat - a_t))
            g = max(g, step_gap)
            obs, r, term, trunc, _ = e.step(a_t)                     # STEP with the teacher action
            if term or trunc:
                break
        gaps[i] = g
    return gaps


def episode_gap_stats(model, sma, EnvCls, H, n, disc, seed=0):
    """episode_max_gaps plus the PER-STEP gaps of the same pass (same seeds -> identical max gaps):
    returns (max_gaps (n,), step_gaps (total steps,)) in absolute action units."""
    rng = np.random.default_rng(seed); gaps = np.empty(n); steps = []
    for i in range(n):
        e = EnvCls(max_steps=H); obs, _ = e.reset(seed=int(rng.integers(0, 1_000_000)))
        q = sma.initial_state; lstm = None; es = True; g = 0.0
        for _ in range(H):
            o = np.asarray(obs, float).flatten()
            a_hat, q = _fsc_action(sma, q, obs)
            a_t, lstm = model.predict(o.reshape(1, -1).astype(np.float32), state=lstm,
                                      episode_start=np.array([es]), deterministic=True); es = False
            a_t = np.asarray(a_t, float).ravel()
            step_gap = float(round(float(a_hat[0])) != round(float(a_t[0]))) if disc \
                       else float(np.linalg.norm(a_hat - a_t))
            g = max(g, step_gap); steps.append(step_gap)
            obs, r, term, trunc, _ = e.step(a_t)
            if term or trunc:
                break
        gaps[i] = g
    return gaps, np.asarray(steps)


def phat_line(model, sma, EnvCls, H, n, disc, arange, eta_frac=0.25, seed=0):
    """The PHAT line printed by pipeline_bench / pomcpow_spec: on n TEACHER rollouts,
    p_hat = fraction of episodes with an eta-disagreement; step_rate = fraction of steps with one;
    mean_err = mean per-step |a_student - a_teacher| / action range (eta = eta_frac x range)."""
    mg, sg = episode_gap_stats(model, sma, EnvCls, H, n, disc, seed=seed)
    eta = eta_frac * arange
    return (f"PHAT eta_frac={eta_frac} p_hat={float((mg > eta).mean()):.4f} n={n} "
            f"step_rate={float((sg > eta).mean()):.4f} mean_err={float(sg.mean() / arange):.4f} steps={len(sg)}")


def p_hat_teacher_dist(model, sma, EnvCls, H, n, eta, disc, seed=0):
    """Fraction of TEACHER rollouts carrying an eta-discrepancy (Disc_eta)."""
    gaps = episode_max_gaps(model, sma, EnvCls, H, n, disc, seed=seed)
    return int((gaps > eta).sum()), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--method", required=True, choices=["QRC", "QRC+CE", "QBN"])
    ap.add_argument("--bits", type=int, required=True)
    ap.add_argument("--dagger", type=int, default=0, help="DAgger/CE rounds (QRC+CE only)")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seeds", default="3 4 5 6 7 8 9 10 11 12")
    ap.add_argument("--eta-frac", type=float, default=0.25, help="eta = eta_frac*(a_hi-a_lo)")
    ap.add_argument("--horizon", type=int, default=0, help="0 = env/spec default")
    ap.add_argument("--delta", type=float, default=0.05, help="confidence for the Lemma-1 bound")
    args = ap.parse_args()

    spec, Mod, base, H = SPECS[args.env]
    if args.horizon > 0:
        H = args.horizon
    EnvCls = Mod.__dict__[[k for k in Mod.__dict__ if k.endswith("Env")][0]]
    mp = next((c for c in (f"{base}_s0", base) if os.path.exists(c + ".zip")), None)
    model = RecurrentPPO.load(mp, device="cpu")
    aspace = EnvCls().action_space
    disc = isinstance(aspace, spaces.Discrete)
    eta = _eta(aspace, args.eta_frac)
    seeds = [int(s) for s in args.seeds.split()]

    AMAP = action_map_for(args.env)

    print(f"# {args.env} {args.method} b{args.bits}"
          + (f" d{args.dagger}" if args.method == "QRC+CE" else "")
          + f": eta={eta:.4f} ({args.eta_frac}*range), N={args.n}, seeds {seeds}")
    ph, zeros = [], 0
    for s in seeds:
        with _silence():
            sma = distill(model, EnvCls, spec, args.method, args.bits, args.dagger, s, H, AMAP)
            k, n = p_hat_teacher_dist(model, sma, EnvCls, H, args.n, eta, disc, seed=1000 + s)
        p = k / n; ph.append(p); zeros += (k == 0)
        print(f"  seed {s}: p_hat={p:.4f}  (k={k}/{n})", flush=True)
    ph = np.array(ph)
    # Lemma 1: k=0 -> p_eta <= log(1/delta)/N ; else Hoeffding p_eta <= p_hat + sqrt(log(1/delta)/2N)
    hoef = math.sqrt(math.log(1 / args.delta) / (2 * args.n))
    print(f"{args.env}_{args.method}_phat\t{ph.mean():.4f}±{ph.std():.4f}"
          f"\t(k=0 on {zeros}/{len(seeds)} seeds; Hoeffding +{hoef:.4f} @ delta={args.delta})",
          flush=True)


if __name__ == "__main__":
    main()
