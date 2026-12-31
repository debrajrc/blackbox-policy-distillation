"""
pomcpow_spec.py — run the distillation with a POMCPOW PLANNER as the teacher oracle.

Why this matters: POMCPOW (Sunberg & Kochenderfer 2018) is a weights-free online planner.
It has NO network and NO hidden state, so white-box distillation (hidden-state
clustering / QBN) has literally nothing to inspect — while our learner only ever asks
"what action do you take on this observation history?", which a planner answers just as
well as an RNN.  It is the sharpest demonstration that the approach is
architecture-agnostic, and the certificate (which never inspects the teacher) applies
unchanged.

`SpecModel` turns a bench_specs.EnvSpec into POMCPOW's generative-model interface:
    sample_initial / transition / sample_obs / obs_logpdf / reward / is_terminal
    sample_action / rollout_action
State is s=(cont_vec, mode) exactly as the verifier models it.

  python pomcpow_spec.py --env evidence --sims 60 --episodes 5     # eval the planner
  python pomcpow_spec.py --env evidence --sims 60 --distill        # distill + verify

NB cost: every query REPLANS, so keep --sims small and expect this to be far
slower than distilling an RNN (the PlannerOracle caches per history).
"""
import argparse
import math
import os

import numpy as np

from pomcpow import POMCPOW, POMCPOWTeacher, PlannerOracle
from bench_specs import SPECS


class SpecModel:
    """POMCPOW generative model built from an EnvSpec (+ the env for initial states)."""

    def __init__(self, spec, Env, H):
        self.spec = spec; self.H = H
        self._env = Env()                       # only used to sample true initial states
        lo = np.asarray(self._env.action_space.low, float).ravel()
        hi = np.asarray(self._env.action_space.high, float).ravel()
        self.a_lo, self.a_hi = lo, hi
        self.mtrans = getattr(spec, "mode_transition", None)

    # ---- state = (cont_vec, mode) ----
    def sample_initial(self, rng):
        _o, info = self._env.reset(seed=int(rng.integers(0, 1_000_000)))
        ts = info["true_state"]                 # (x, m), or a bare scalar x when modes=None
        nc = len(self.spec.cont_bounds)         # continuous dimensionality
        if np.isscalar(ts) or (isinstance(ts, np.ndarray) and ts.ndim == 0):   # mode-free env (corridor): ts = x
                                                # (np.ndim(ts) fails on (x, (b1..bk)): combo's mode is a tuple)
            cont = np.array([float(ts)]); mode = None
        elif nc == 1:                           # 1-D cont (the clean suite): (x, mode?)
            cont = np.array([float(ts[0])])
            mode = ts[1] if len(ts) > 1 else None
        else:                                   # multi-D cont (roomba/lightdark/laser): all
            flat = np.asarray(ts, float).ravel()  # entries are continuous dims, mode after
            cont = flat[:nc]
            mode = (flat[nc] if len(flat) > nc else None)
        return (cont, mode)

    def transition(self, s, a):
        cont, mode = s
        a = np.clip(np.asarray(a, float).ravel(), self.a_lo, self.a_hi)
        c2 = np.asarray(self.spec.dynamics(cont, mode, a), float)
        m2 = self.mtrans(c2, mode) if self.mtrans is not None else mode
        return (c2, m2)

    def _sigma(self, cont):
        # state-dependent noise (light-dark / laser-grasp) via the opt-in spec hook;
        # floored so noiseless/discrete channels (roomba bumper, sigma=0) keep a finite pdf.
        fn = getattr(self.spec, "obs_sigma_fn", None)
        s = float(fn(cont)) if fn is not None else float(self.spec.obs_sigma)
        return max(s, 1e-3)

    def sample_obs(self, s, rng):
        cont, mode = s
        mu = np.asarray(self.spec.obs_mean(cont, mode), float).ravel()
        return mu + rng.normal(0.0, self._sigma(cont), size=mu.shape)

    def obs_logpdf(self, o, s):
        cont, mode = s
        mu = np.asarray(self.spec.obs_mean(cont, mode), float).ravel()
        d = np.asarray(o, float).ravel() - mu
        sig = self._sigma(cont)
        return float(-np.sum(d * d) / (2 * sig * sig)
                     - len(mu) * math.log(sig * math.sqrt(2 * math.pi)))

    def reward(self, s, a, s2):
        c2, m2 = s2
        return float(self.spec.reward(c2, m2))

    def is_terminal(self, s):
        # absorbing regions (roomba goal/stairs) via the opt-in terminal_value hook,
        # evaluated on the degenerate point-box; the clean suite has no hook -> False.
        tf = getattr(self.spec, "terminal_value", None)
        if tf is None:
            return False
        cont, _ = s
        box = tuple(v for x in np.asarray(cont, float).ravel() for v in (x, x))
        return tf(box) is not None

    def sample_action(self, rng):
        return rng.uniform(self.a_lo, self.a_hi)

    def rollout_action(self, s, rng):
        return rng.uniform(self.a_lo, self.a_hi)


def make_oracle(env_key, sims=60, depth=20, particles=60, planner_seed=0):
    spec, M, _model_name, H = SPECS[env_key]
    Env = M.__dict__[[k for k in M.__dict__ if k.endswith("Env")][0]]
    model = SpecModel(spec, Env, H)
    teacher = POMCPOWTeacher(model, n_sims=sims, max_depth=depth, gamma=spec.gamma,
                             n_particles=particles, seed=planner_seed)
    oracle = PlannerOracle(teacher, obs_dim=spec.obs_dim, act_dim=spec.action_dim,
                           seed=planner_seed)
    return spec, M, Env, H, teacher, oracle


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="evidence", choices=list(SPECS.keys()))
    p.add_argument("--sims", type=int, default=60)
    p.add_argument("--depth", type=int, default=20)
    p.add_argument("--particles", type=int, default=60)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--planner-seed", type=int, default=0,
                   help="planner RNG = the TEACHER identity (POMCPOW is stochastic); "
                        "the analogue of a trained-teacher seed")
    p.add_argument("--seed", type=int, default=0,
                   help="DISTILLATION seed (rollout / CE sampling)")
    p.add_argument("--distill", action="store_true", help="distil the planner + verify")
    p.add_argument("--distiller", default="qrc",
                   choices=["qrc", "statemachine"],
                   help="qrc = QRC; statemachine = PSM† (after Inala et al.).  QBN† needs weights and "
                        "hidden state, so it cannot distil a planner.")
    p.add_argument("--K", type=int, default=3,
                   help="modes for --distiller statemachine (Inala et al. 2020 use 2-4)")
    p.add_argument("--qbn-bits", type=int, default=3,
                   help="ternary memory width for qrc (|Q| <= 3^bits)")
    p.add_argument("--qbn-epochs", type=int, default=300,
                   help="training epochs for qrc")
    p.add_argument("--dagger-rounds", type=int, default=0,
                   help="qrc / statemachine: counterexample rounds (DAgger; keep the best validation "
                        "round, 100 validation episodes as for QRC); 0 = off")
    p.add_argument("--phat-eta", type=float, default=None,
                   help="also measure disagreement with the planner on planner rollouts (PHAT line; "
                        "eta as a fraction of the action range)")
    p.add_argument("--phat-n", type=int, default=100, help="planner rollouts for --phat-eta")
    p.add_argument("--distill-timeout", type=float, default=None,
                   help="wall-clock cap (s) for statemachine distillation (as in pipeline_bench)")
    p.add_argument("--sm-grammar", default="paper", choices=["paper", "affine"],
                   help="statemachine action grammar: paper (Inala et al.) or affine over the full observation")
    p.add_argument("--sm-max-tests", type=int, default=2, help="statemachine switching-tree size (paper: 2)")
    p.add_argument("--sm-seg-eta", type=float, default=0.25, help="statemachine segment penalty factor")
    p.add_argument("--sm-max-segments", type=int, default=10, help="statemachine max segments per episode")
    p.add_argument("--ce-only", action="store_true",
                   help="qrc: aggregate only counterexample-bearing trajectories")
    p.add_argument("--cluster-episodes", type=int, default=40,
                   help="teacher rollouts given to the distiller (each planner step plans, so slow)")
    p.add_argument("--tol", type=float, default=0.1)
    p.add_argument("--tol-frac", type=float, default=None,
                   help="scale-free eta: tol = frac x action-range (overrides --tol), "
                        "matching pipeline_bench")
    p.add_argument("--cell-width", type=str, default=None,
                   help="verification grid: scalar ('0.05') or per-dim comma list "
                        "('0.05,0.15'); default = the spec's default_cw")
    p.add_argument("--cell-widths", type=str, default=None,
                   help="DISTILL-ONCE-VERIFY-MANY: ';'-separated list of grids, each a scalar or "
                        "per-dim comma list (e.g. '0.02;0.01;0.005' or '0.1,0.3;0.05,0.15'). The "
                        "planner is distilled ONCE (replanning is grid-independent and expensive) "
                        "then verified on every grid.  Overrides --cell-width.")
    p.add_argument("--out-dir", default=None,
                   help="with --cell-widths: write one RESULT log per grid "
                        "here, named <out-tag>_cw<grid>_s<seed>.log")
    p.add_argument("--out-tag", default=None,
                   help="basename prefix for the per-grid logs (e.g. 'tmaze_qrcD_b3'); the reporting scripts read task, "
                        "method, configuration, cell width and seed from the filename")
    p.add_argument("--reach", action="store_true",
                   help="PROBABILISTIC certificate instead of the value cert: sound lower bound on "
                        "P(reach GOAL and avoid UNSAFE) via formal_verify_reach_avoid (+barrier). "
                        "Emits RESULT_REACH.  Needs spec.goal_cell/unsafe_cell.")
    p.add_argument("--goal-radius", type=float, default=None,
                   help="reach: override the goal set with a radius-R ball at the origin (lightdark); "
                        "roomba uses its native goal rectangle (leave unset).")
    p.add_argument("--reach-threshold", type=float, default=0.9, help="reach/barrier certified threshold")
    p.add_argument("--no-barrier", action="store_true", help="reach: skip the barrier (P avoid UNSAFE) cert")
    p.add_argument("--upper", action="store_true",
                   help="value path: also a sound UPPER bound on the same abstraction (VERIFY_UB line); with "
                        "--also-reach, REACH_UB lines too (as pipeline_bench --upper)")
    p.add_argument("--also-reach", action="store_true",
                   help="value path: also certify P(never unsafe) and P(reach goal & avoid unsafe) on the SAME FSC "
                        "and grid (REACH_INFO lines, as pipeline_bench --reach); unlike --reach it keeps V_cert")
    p.add_argument("--goal-radii", default=None,
                   help="with --also-reach: comma list of goal-ball radii (lightdark), as pipeline_bench")
    p.add_argument("--reach-mc", action="store_true",
                   help="simulated frequencies of the certificate events for the planner and the student "
                        "(REACH_MC lines, as pipeline_bench --reach-mc; roomba_bumper and lightdark)")
    p.add_argument("--reach-mc-n", type=int, default=100, help="rollouts per policy for --reach-mc")
    p.add_argument("--action-map", default="constant")
    p.add_argument("--no-verify", action="store_true",
                   help="skip the IMDP certificate (report Student return only; v_cert=nan)")
    args = p.parse_args()

    spec, M, Env, H, teacher, oracle = make_oracle(args.env, args.sims, args.depth,
                                                   args.particles, args.planner_seed)
    print(f"POMCPOW oracle on {spec.name}  (sims={args.sims}, depth={args.depth}, "
          f"particles={args.particles}, planner_seed={args.planner_seed}, "
          f"γ={spec.gamma}, H={H})")
    if args.tol_frac is not None:      # scale-free eta, exactly as pipeline_bench computes it
        _asp = Env().action_space
        _rng = float(np.max(np.asarray(_asp.high, float) - np.asarray(_asp.low, float)))
        args.tol = args.tol_frac * _rng
        print(f"  eta = {args.tol_frac} x action-range {_rng:.3f} = {args.tol:.4f}")

    # ── evaluate the planner itself (this is the "teacher" quality) ──
    import time
    from pipeline_bench import eval_horizon, _mk_env
    He = eval_horizon(spec.gamma, H)       # inf-horizon eval to match V_cert (see pipeline_bench)
    rng = np.random.default_rng(args.seed); R = []; t0 = time.time()
    for ep in range(args.episodes):
        e = _mk_env(Env, He); obs, _ = e.reset(seed=int(rng.integers(0, 1_000_000)))
        st, es, g, d = None, True, 0.0, 1.0
        for _ in range(He):
            a, st = teacher.predict(obs, st, np.array([es])); es = False
            obs, r, term, trunc, _ = e.step(np.asarray(a).ravel()); g += d * r; d *= spec.gamma
            if term or trunc: break
        R.append(g); print(f"  ep{ep}: return={g:.3f}   ({time.time()-t0:.1f}s)")
    try:
        rr, rs = M.evaluate_random(n=100, gamma=spec.gamma, max_steps=He)
    except TypeError:
        rr, rs = M.evaluate_random(n=100, gamma=spec.gamma)
    print(f"\nPOMCPOW return = {np.mean(R):.3f} ± {np.std(R):.3f}   (random {rr:.3f} ± {rs:.3f})")
    # pipeline_bench-compatible lines so matched_cost_report can salvage teacher/random
    # from runs whose verification later times out:
    print(f"  Teacher return : {np.mean(R):.3f} ± {np.std(R):.3f}")
    print(f"  Random  return : {rr:.3f} ± {rs:.3f}   (floor)")
    _extra = []                                       # lines copied into every per-grid log (REACH_MC)

    if not args.distill:
        return

    # ── distil the PLANNER (no weights, no hidden state) and verify ──
    from stable_baselines3.common.vec_env import DummyVecEnv
    from fsc_verify_grid import formal_verify_grid
    from pipeline_bench import student_eval

    tmean, tsd = float(np.mean(R)), float(np.std(R))
    # param recorded in the RESULT line
    param = args.K if args.distiller == "statemachine" else args.tol

    def _fail(t_dist):
        # report-compatible failure row (Q=0) so a crash still shows up in the tables.
        print(f"  FAILED: no hypothesis ({args.distiller})")
        print(f"RESULT,{args.env},{args.distiller},{param},0,"
              f"{tmean:.3f},{tsd:.3f},{rr:.3f},{rs:.3f},nan,nan,nan,0,"
              f"{t_dist:.1f},nan,{args.action_map}")

    t1 = time.time()
    if args.distiller == "qrc":
        from qrc import distill_qrc
        print(f"\n  distilling the planner with QRC — quantized recurrent controller "
              f"(bits={args.qbn_bits}, |Q|<=3^{args.qbn_bits}) ...")
        sma = distill_qrc(teacher, Env, Bh=args.qbn_bits, epochs=args.qbn_epochs,
                          n_episodes=args.cluster_episodes, H=H, seed=args.seed,
                          action_map=args.action_map,
                          dagger_rounds=args.dagger_rounds, ce_only=args.ce_only,
                          gamma=spec.gamma,
                          eval_episodes=(100 if args.dagger_rounds > 0 else 0))
    elif args.distiller == "statemachine":
        from statemachine import distill_statemachine
        print(f"\n  distilling the planner with STATE-MACHINE SYNTHESIS (Inala et al. 2020 "
              f"student, K={args.K}) ...")
        sma = distill_statemachine(teacher, Env, K=args.K, n_episodes=args.cluster_episodes, H=H,
                                   seed=args.seed, action_map=args.action_map,
                                   obs_sigma=spec.obs_sigma, time_budget=args.distill_timeout,
                                   seg_eta=args.sm_seg_eta, max_segments=args.sm_max_segments,
                                   grammar=args.sm_grammar, max_tests=args.sm_max_tests,
                                   **({"dagger_rounds": args.dagger_rounds, "gamma": spec.gamma,
                                       "eval_episodes": 100} if args.dagger_rounds > 0 else {}))
    else:
        raise SystemExit(f"unsupported distiller {args.distiller}")
    t_dist = time.time() - t1
    if sma is None:
        _fail(t_dist); return
    print(f"  distilled in {t_dist:.1f}s   |Q|={len(sma.partition_rules)}")
    sret, sstd = student_eval(sma, Env, spec.gamma, H, n=100, seed=args.seed)
    # printed BEFORE verification so a verification timeout still leaves the return on record
    print(f"  Student return : {sret:.3f} ± {sstd:.3f}")
    _phat = None
    if args.phat_eta is not None:                     # disagreement with the PLANNER on planner rollouts
        from discrepancy import phat_line
        from gymnasium import spaces as _sp
        _asp = Env().action_space; _disc = isinstance(_asp, _sp.Discrete)
        _rng = 2.0 if _disc else float(np.max(np.asarray(_asp.high, float).ravel()
                                              - np.asarray(_asp.low, float).ravel()))
        _phat = phat_line(teacher, sma, Env, H, args.phat_n, _disc, _rng, args.phat_eta, seed=1000 + args.seed)
        print(_phat)
    if args.reach_mc:
        # the planner's rollouts run AFTER distillation: they advance the planner's random stream, and before
        # distillation they changed the distilled controller (planner Roomba / Light-Dark in logs/pw_base)
        from pipeline_bench import reach_mc, _print_reach_mc
        def _t_step(st, obs):
            pst, es = st
            a, pst = teacher.predict(obs, pst, np.array([es]))
            return np.asarray(a).ravel(), (pst, False)
        _pr = reach_mc(lambda: (None, True), _t_step, Env, args.env, spec.gamma, H, n=args.reach_mc_n, seed=args.seed)
        _extra += [f"REACH_MC who=teacher event={k} radius={r} p={v:.4f} n={args.reach_mc_n}"
                   for (k, r), v in sorted(_pr.items())]
        _print_reach_mc("teacher", _pr, args.reach_mc_n)
        def _s_step(q, obs):
            o = np.asarray(obs).flatten()
            return sma._predict_action(q, o), sma.id_to_label[sma._predict_label(q, o)][0]
        _pr = reach_mc(lambda: sma.initial_state, _s_step, Env, args.env, spec.gamma, H, n=args.reach_mc_n,
                       seed=args.seed)
        _extra += [f"REACH_MC who=student event={k} radius={r} p={v:.4f} n={args.reach_mc_n}"
                   for (k, r), v in sorted(_pr.items())]
        _print_reach_mc("student", _pr, args.reach_mc_n)

    def _parse_cw(s):
        return [float(x) for x in s.split(",")] if "," in s else float(s)

    # RESULT layout matches pipeline_bench (distiller carried; planner-seed is the teacher
    # identity, in the log filename).  distill_s is the SAME across grids (one distillation).
    def _result_line(res, verify_s):
        return (f"RESULT,{args.env},{args.distiller},{param},{len(sma.partition_rules)},"
                f"{tmean:.3f},{tsd:.3f},{rr:.3f},{rs:.3f},{sret:.3f},{sstd:.3f},"
                f"{res['v_cert']:.4f},{int(res['certified'])},{t_dist:.1f},{verify_s:.1f},"
                f"{args.action_map}")

    print(f"\n  POMCPOW  : {tmean:.3f} ± {tsd:.3f}  (teacher, {args.episodes} eps)")
    print(f"  Student  : {sret:.3f} ± {sstd:.3f}   (|Q|={len(sma.partition_rules)})")

    if args.reach:                                    # PROBABILISTIC cert (roomba etc.): distill once,
        from fsc_verify_grid import formal_verify_reach_avoid, formal_verify_barrier   # verify many grids
        if args.goal_radius is not None:              # origin-ball override
            R = args.goal_radius
            spec.goal_cell = lambda box: (max(box[0]**2, box[1]**2) + max(box[2]**2, box[3]**2)) <= R * R
        has_goal = getattr(spec, "goal_cell", None) is not None
        if args.distiller == "qrc":
            cfg = f"b{args.qbn_bits}" + (f"d{args.dagger_rounds}" if args.dagger_rounds else "")
        else:
            cfg = f"b{args.qbn_bits}"
        dist = args.distiller
        grids = [g.strip() for g in args.cell_widths.split(";") if g.strip()] if args.cell_widths \
                else [args.cell_width]
        for g in grids:
            cw = (spec.default_cw or 0.05) if g is None else _parse_cw(g)
            t = time.time(); p = float("nan"); rcert = 0; nun = 0
            if has_goal:
                rr_ = formal_verify_reach_avoid(sma, spec, threshold=args.reach_threshold,
                                                cell_width=cw, verbose=False)
                p = float(rr_["p_cert"]); rcert = int(bool(rr_["certified"])); nun = int(rr_["unsafe"].sum())
            s = float("nan"); scert = 0
            if nun > 0 and not args.no_barrier:
                br_ = formal_verify_barrier(sma, spec, threshold=args.reach_threshold,
                                            cell_width=cw, verbose=False)
                s = float(br_["s_cert"]); scert = int(bool(br_["certified"]))
            secs = time.time() - t
            cws = g if g is not None else (",".join(map(str, cw)) if isinstance(cw, list) else str(cw))
            rline = (f"RESULT_REACH,{args.env},{dist},{cfg},{len(sma.partition_rules)},{p:.4f},{rcert},"
                     f"{s:.4f},{scert},nan,0,{cws},{secs:.1f}")
            print(f"  [grid {g}] P(reach&avoid)={p:.4f} cert={rcert}  P(avoid)={s:.4f} cert={scert}  ({secs:.0f}s)")
            print(rline)
            if args.out_dir and g is not None:        # per-grid RESULT_REACH log (cw read from filename)
                os.makedirs(args.out_dir, exist_ok=True)
                tag = args.out_tag or f"{args.env}_{dist}_{cfg}"
                with open(os.path.join(args.out_dir, f"{tag}_cw{g}_s{args.seed}.log"), "w") as fh:
                    fh.write(f"# pomcpow reach distill-once  grid={g}  distilled_in={t_dist:.1f}s  "
                             f"|Q|={len(sma.partition_rules)}\n")
                    fh.write(rline + "\n")
        return

    if args.no_verify:                                # return-only pass: skip the IMDP certificate
        print("  STAGE 3 — SKIPPED (--no-verify): Student return only, v_cert=nan")
        res = {"v_cert": float("nan"), "certified": False}
        print(_result_line(res, 0.0))
        return

    # grids to verify: --cell-widths (';'-separated) = DISTILL-ONCE-VERIFY-MANY; else single --cell-width
    if args.cell_widths:
        grids = [g.strip() for g in args.cell_widths.split(";") if g.strip()]
    else:
        grids = [args.cell_width]                     # may be None -> spec default

    for g in grids:
        cw = (spec.default_cw or 0.02) if g is None else _parse_cw(g)
        t_ver = time.time()
        res = formal_verify_grid(sma, spec, threshold=0.0, cell_width=cw, verbose=True, upper=args.upper)
        verify_s = time.time() - t_ver               # value certificate(s) only, as in pipeline_bench
        rline = _result_line(res, verify_s)
        _gl = [f"VERIFY_INFO cw={cw} q_raw={res.get('q_raw')} q_min={res.get('q_min')} cells={res.get('cells')}"]
        if args.upper:
            _vu = res.get("v_ub")
            _gl.append(f"VERIFY_UB cw={cw} v_cert={res['v_cert']:.4f} v_ub=" + (f"{_vu:.4f}" if _vu is not None else "nan"))
        if args.also_reach and getattr(spec, "goal_cell", None) is not None:
            from pipeline_bench import reach_cert_lines
            _gl += reach_cert_lines(sma, spec, cw, args.goal_radii, args.upper)
        for _ln in _gl:
            print(_ln)
        print(f"  [grid {g}]  V_cert {res['v_cert']:.4f}  "
              f"{'CERTIFIED' if res['certified'] else 'NOT'}  ({verify_s:.0f}s)")
        print(rline)
        # write a per-grid log (cw read from the FILENAME) so one
        # distillation feeds many grids without re-running the (expensive) planner distillation.
        if args.out_dir and g is not None:
            os.makedirs(args.out_dir, exist_ok=True)
            tag = args.out_tag or f"{args.env}_{args.distiller}_{param}"
            with open(os.path.join(args.out_dir, f"{tag}_cw{g}_s{args.seed}.log"), "w") as fh:
                fh.write(f"# distill-once-verify-many  grid={g}  distilled_in={t_dist:.1f}s  "
                         f"|Q|={len(sma.partition_rules)}  Student {sret:.3f}±{sstd:.3f}\n")
                if _phat:
                    fh.write(_phat + "\n")
                for _ln in _extra + _gl:
                    fh.write(_ln + "\n")
                fh.write(rline + "\n")


if __name__ == "__main__":
    main()
