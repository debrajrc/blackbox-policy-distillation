"""
pipeline_bench.py — distil a recurrent teacher, evaluate the controller and verify it, for the
benchmarks of bench_specs.SPECS (one run = one task, method, configuration and seed).

  python pipeline_bench.py --env tmaze --model rppo_heaven_hell_L10_s0 --distiller qrc --qbn-bits 3 --dagger-rounds 4 --action-map linear --seed 3 --cell-width 0.005
"""
import argparse, os, time, math
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import RecurrentPPO

from fsc_verify_grid import formal_verify_grid
from qbn import distill_qbn
from bench_specs import SPECS, make_spec_guard


def describe_fsc(fsc, feature_names=None):
    """Human-readable dump of a distilled controller (a ClusteredFSC, with the
    interface: initial_state, partition_rules[q], id_to_label[lid]=(next_state, a_repr),
    action_maps[q][lid]).  For each memory state q it prints the obs->successor rule (a
    constant, or a decision tree over the observation) and, per successor, the action map.

    feature_names: optional per-observation-dim names for the decision-tree splits (e.g.
    ["position", "cue"]); falls back to o0/o1/... when None."""
    from sklearn.tree import DecisionTreeClassifier, export_text
    # Constants are stored as action_maps[q][lid] = ("constant", array), so we print the array.
    #
    # DISPLAY relabel (cosmetic only — the FSC internals are untouched): the internal state
    # ids are arbitrary, so we remap for printing so the INITIAL state is q0 and the rest
    # follow in sorted order.  disp(q) is used for every state id we print.
    init = int(fsc.initial_state)
    allq = set(fsc.partition_rules) | {init} | {ns for (ns, _) in fsc.id_to_label.values()}
    order = [init] + sorted(q for q in allq if q != init)
    disp = {q: i for i, q in enumerate(order)}
    lines = [f"{type(fsc).__name__} (q_init=q{disp[init]}, |Q|={len(fsc.partition_rules)}):"]
    for q in sorted(fsc.partition_rules, key=lambda x: disp.get(x, 1 << 30)):   # init first
        rule = fsc.partition_rules[q]
        amaps = getattr(fsc, "action_maps", {}).get(q, {})
        def _amstr(lid):
            m = amaps.get(lid)
            if not m:
                return "?"
            if m[0] != "sklearn":
                return f"const {np.round(np.asarray(m[1], float), 3).tolist()}"
            reg = m[1]
            # linear maps (Ridge/LinearRegression) expose coef_/intercept_ -> print w·o + b
            if hasattr(reg, "coef_") and hasattr(reg, "intercept_"):
                w = np.round(np.atleast_2d(np.asarray(reg.coef_, float)), 3)
                b = np.round(np.atleast_1d(np.asarray(reg.intercept_, float)), 3)
                terms = "; ".join(f"a{j}={b[j]}" + "".join(f"{'+' if c >= 0 else ''}{c}*o{k}"
                                                            for k, c in enumerate(w[j]))
                                  for j in range(w.shape[0]))
                return f"lin[{terms}]"
            return type(reg).__name__          # tree/knn action maps: no closed form
        if isinstance(rule, (int, np.integer)):                 # constant partition (single succ)
            ns, _ = fsc.id_to_label[int(rule)]
            lines.append(f"  q{disp[q]}: -> q{disp[ns]}   action_map={_amstr(int(rule))}  "
                         f"(constant partition)")
        elif isinstance(rule, DecisionTreeClassifier):
            import re
            nfeat = getattr(rule, "n_features_in_", 0)
            names = (list(feature_names) if feature_names is not None
                     else [f"o{i}" for i in range(nfeat)])
            text = export_text(rule, feature_names=names) if names else export_text(rule)
            # Replace ONLY this tree's own leaf labels (rule.classes_), with a word boundary so
            # "class: 1" does not clobber "class: 15" (the g=?0 bug) and so we never look up a
            # label from another state (whose action map is not in this state's amaps).
            for lid in rule.classes_:
                lid = int(lid)
                ns = fsc.id_to_label[lid][0]
                text = re.sub(rf"class: {lid}\b", f"-> q{disp[ns]}  g={_amstr(lid)}", text)
            lines.append(f"  q{disp[q]} [obs decision tree]:\n{text}")
        else:
            lines.append(f"  q{disp[q]} [{type(rule).__name__}]: (classifier)")
    return "\n".join(lines)


def eval_horizon(gamma, H, eps=1e-4):
    """Rollout length whose discounted tail is < eps of a unit-reward stream, so a truncated
    rollout matches the INF-HORIZON objective the verifier (V_cert) certifies. The env's H
    is a training/rollout cap and TRUNCATES non-terminating tasks (e.g. corridor), which made
    the reported return an H-step sum while V_cert is inf-horizon -> V_cert could exceed it.
    Never shorter than H; capped at 5000 for gamma near 1. Genuinely-terminating envs stop early."""
    if not (0.0 < gamma < 1.0):
        return H
    raw = max(H, math.ceil(math.log(eps) / math.log(gamma)))
    return int(min(5000, math.ceil(raw / 100.0) * 100))    # round UP to a clean multiple of 100

def _mk_env(ctor, max_steps):              # build env with an extended step cap when it supports one
    try:
        return ctor(max_steps=max_steps)
    except TypeError:
        return ctor()

def student_eval(sma, make_env, gamma, H, n=100, seed=0):
    rng = np.random.default_rng(seed); R = []; He = eval_horizon(gamma, H)
    for _ in range(n):
        e = _mk_env(make_env, He); obs, _ = e.reset(seed=int(rng.integers(0, 1_000_000)))
        q = sma.initial_state; g, d = 0.0, 1.0
        for _ in range(He):
            o = np.asarray(obs).flatten()
            a = sma._predict_action(q, o)
            q = sma.id_to_label[sma._predict_label(q, o)][0]
            obs, r, term, trunc, _ = e.step(np.asarray(a).flatten()); g += d * r; d *= gamma
            if term or trunc: break
        R.append(g)
    return float(np.mean(R)), float(np.std(R))


# ── simulated (Monte-Carlo) frequencies of the probabilistic-certificate events (--reach-mc) ─────
#    Same rollouts (seeds, horizon) as the teacher / student return, so they sit beside V_sim.
def _event_flags(env_name):
    """Per-episode event recorder for the domains with probabilistic certificates, else None."""
    if env_name == "roomba_bumper":
        import roomba2d as _RB
        def rec():
            st = {"goal": False, "stairs": False}
            def upd(x): st["goal"] |= _RB.in_goal(*x); st["stairs"] |= _RB.in_stairs(*x)
            return upd, lambda: {("reach", "native"): st["goal"] and not st["stairs"]}
        return rec
    if env_name == "lightdark":
        def rec():
            st = {"d": np.inf}
            def upd(x): st["d"] = min(st["d"], float(np.hypot(*x)))
            return upd, lambda: {("reach", f"{R:g}"): st["d"] <= R for R in (0.5, 1.0, 1.5, 2.0, 3.0)}
        return rec
    return None


def reach_mc(act_reset, act_step, make_env, env_name, gamma, H, n=100, seed=0):
    """Event frequencies over n rollouts of a policy given as (reset() -> state, step(state, obs) -> (a, state))."""
    rec = _event_flags(env_name)
    if rec is None:
        return {}
    rng = np.random.default_rng(seed); He = eval_horizon(gamma, H); hits = {}
    for _ in range(n):
        e = _mk_env(make_env, He); obs, info = e.reset(seed=int(rng.integers(0, 1_000_000)))
        upd, res = rec(); st = act_reset()
        for _ in range(He):
            a, st = act_step(st, obs)
            obs, r, term, trunc, info = e.step(np.asarray(a).flatten() if not np.isscalar(a) else a)
            upd(info["true_state"])
            if term or trunc: break
        for k, v in res().items():
            hits[k] = hits.get(k, 0) + int(v)
    return {k: v / n for k, v in hits.items()}


def reach_cert_lines(sma, spec, gcw, goal_radii=None, upper=False):
    """Probabilistic certificates of one FSC on one grid (shared by pipeline_bench and pomcpow_spec): sound lower
    bound on P(never unsafe) (barrier, if the spec has an unsafe set) and on P(reach goal & avoid unsafe), for the
    native goal or each radius in goal_radii ('0.5,1.0'), plus the sound upper bound with upper=True.
    Returns the REACH_INFO / REACH_UB log lines.  The spec's goal hooks are restored afterwards."""
    from fsc_verify_grid import formal_verify_reach_avoid, formal_verify_barrier
    out = []
    t_r = time.time()
    ps = (formal_verify_barrier(sma, spec, cell_width=gcw, verbose=False)["s_cert"]
          if getattr(spec, "unsafe_cell", None) is not None else float("nan"))
    radii = ([float(x) for x in goal_radii.split(",")] if goal_radii else [None])
    native_goal = spec.goal_cell; native_goal_ub = getattr(spec, "goal_cell_ub", None)
    for R in radii:
        if R is not None:
            if hasattr(spec, "set_reach_radius"):
                spec.set_reach_radius(R)
            else:                              # origin-goal envs: ball of radius R (under-approx)
                spec.goal_cell = (lambda box, R=R: (max(box[0] ** 2, box[1] ** 2)
                                                    + max(box[2] ** 2, box[3] ** 2)) <= R * R)
                if native_goal_ub is not None:  # upper bound: cell MAY be within R (over-approx)
                    spec.goal_cell_ub = (lambda box, R=R: float(np.clip(0.0, box[0], box[1]) ** 2
                                                                + np.clip(0.0, box[2], box[3]) ** 2) <= R * R)
        rres = formal_verify_reach_avoid(sma, spec, cell_width=gcw, verbose=False, upper=upper)
        pr = rres["p_cert"]
        rad = R if R is not None else getattr(spec, "reach_radius", "native")
        out.append(f"REACH_INFO cw={gcw} p_reach={pr:.4f} p_safe={ps:.4f} "
                   f"radius={rad} ({time.time()-t_r:.1f}s)")
        if upper:
            _pu = rres.get("p_ub")
            out.append(f"REACH_UB cw={gcw} p_reach={pr:.4f} p_reach_ub="
                       + (f"{_pu:.4f}" if _pu is not None else "nan") + f" radius={rad}")
        for _sn, _sv in (rres.get("cert_sets") or {}).items():
            out.append(f"REACH_SPLIT cw={gcw} split={_sn} p_reach={_sv:.4f} radius={rad}")
    spec.goal_cell = native_goal
    if native_goal_ub is not None:
        spec.goal_cell_ub = native_goal_ub
    return out


_MC_LINES = []                                   # REACH_MC lines of this run (copied into every per-grid log)


def _print_reach_mc(who, probs, n):
    for (kind, rad), p in sorted(probs.items()):
        ln = f"REACH_MC who={who} event={kind} radius={rad} p={p:.4f} n={n}"
        print(ln); _MC_LINES.append(ln)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True, choices=list(SPECS.keys()))
    p.add_argument("--model", default=None,
                   help="teacher .zip basename to load (overrides the spec default; use to "
                        "target a specific teacher seed, e.g. rppo_thermostat_s0)")
    p.add_argument("--train", action="store_true")
    p.add_argument("--timesteps", type=int, default=400_000)
    p.add_argument("--tol", type=float, default=0.05)
    p.add_argument("--ce-tol", type=float, default=0.05)
    p.add_argument("--tol-frac", type=float, default=None,
                   help="set eta = frac * (a_hi - a_lo) from the env action range "
                        "(scale-free; overrides --tol/--ce-tol). e.g. 0.25")
    p.add_argument("--distiller", default="qrc",
                   choices=["qrc", "qbn", "statemachine"],
                   help="qrc = QRC (query-only); qbn = QBN† (white-box, after Koul et al.); "
                        "statemachine = PSM† (after Inala et al.)")
    p.add_argument("--K", type=int, default=3, help="number of modes for --distiller statemachine")
    p.add_argument("--cluster-episodes", type=int, default=60)
    p.add_argument("--qbn-bits", type=int, default=6, help="ternary bottleneck width (|Q| ≤ 3^bits)")
    p.add_argument("--qbn-epochs", type=int, default=400)
    p.add_argument("--dagger-rounds", type=int, default=0,
                   help="qrc / qbn / statemachine: counterexample rounds (DAgger: roll out the student, "
                        "query the teacher along it, aggregate, re-distil; keep the best validation round); 0 = off")
    p.add_argument("--ce-only", action="store_true",
                   help="qrc: aggregate only counterexample-bearing trajectories")
    p.add_argument("--action-map", default="constant")
    # scalar ("0.05") for a uniform grid, or comma-separated per-dim ("0.05,0.15") for an
    # anisotropic grid (fine on the informative axis, coarse elsewhere).
    p.add_argument("--cell-width", type=str, default=None)
    p.add_argument("--cell-widths", nargs="+", default=None,
                   help="verify the SAME distilled FSC at SEVERAL grids (distil once, verify "
                        "many).  Each token is a cell width — scalar or comma-per-dim "
                        "anisotropic, e.g. --cell-widths 0.1 0.05 0.025  or  0.1,0.3 0.05,0.15. "
                        "Overrides --cell-width; prints a V_cert-vs-grid table and one RESULT "
                        "line per grid (cw appended as a trailing field).")
    p.add_argument("--threshold", type=float, default=0.0)
    p.add_argument("--verify-tol", type=float, default=1e-3)
    p.add_argument("--ce-tol-frac", type=float, default=None,
                   help="QRC+CE counterexample threshold eta as a fraction of the action range "
                        "(default 0.15); only matters with --ce-only or for early stopping")
    p.add_argument("--phat-eta", type=float, default=None,
                   help="also measure p_hat (eta-discrepancy rate, teacher history distribution) of the "
                        "deployed FSC at this eta fraction; prints a PHAT line")
    p.add_argument("--phat-n", type=int, default=500)
    p.add_argument("--save-fsc", default=None,
                   help="pickle the distilled FSC to this path (re-verify offline without re-distilling)")
    p.add_argument("--reach", action="store_true",
                   help="also certify P(reach goal & avoid unsafe) and P(never unsafe) on the SAME FSC "
                        "(needs spec.goal_cell / unsafe_cell); prints REACH_INFO lines")
    p.add_argument("--goal-radii", default=None,
                   help="with --reach: comma list of goal-ball radii for a GRADED reach curve on the same FSC "
                        "(small envs: resizes their goal ball; origin-goal envs e.g. lightdark: ball at the origin)")
    p.add_argument("--sm-grammar", default="paper", choices=["paper", "affine"],
                   help="PSM action grammar: 'paper' = constant / w*o[i]+b on ONE component (Inala et al.); "
                        "'affine' = affine in the FULL observation (restriction removed; ablation)")
    p.add_argument("--sm-max-tests", type=int, default=2,
                   help="PSM switching-condition tree size (tests); paper: depth <= 2.  Large = unrestricted "
                        "(greedy growth stops after 2 steps without a BIC gain)")
    p.add_argument("--sm-seg-eta", type=float, default=0.25,
                   help="PSM segmentation penalty: beta = (sm_seg_eta * action range)^2 per segment")
    p.add_argument("--sm-max-segments", type=int, default=10,
                   help="PSM: max segments per episode (paper App. B.2: max segments of a loop-free policy)")
    p.add_argument("--out-dir", default=None,
                   help="with --cell-widths: also write one log per grid, <out-dir>/<out-tag>_cw<grid>_s<seed>.log "
                        "(distill once, verify many; the reports read these like single-grid logs)")
    p.add_argument("--out-tag", default=None, help="file-name stem for --out-dir (env_method_cfg)")
    p.add_argument("--no-verify", action="store_true",
                   help="skip the IMDP certificate (report Student return only; v_cert=nan). "
                        "Fast pass for return-only sweeps; certify later.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--distill-timeout", type=float, default=None,
                   help="wall-clock budget (s) for DISTILLATION only (statemachine); on overrun the "
                        "run records a failure row (Q=0) marked DISTILL TIMEOUT. Verification excluded.")
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--upper", action="store_true",
                   help="also compute SOUND UPPER bounds on the same abstraction: VERIFY_UB (value) and, with "
                        "--reach, REACH_UB lines (needs the spec's reward_peaks / *_ub hooks)")
    p.add_argument("--reach-mc", action="store_true",
                   help="also print REACH_MC lines: simulated frequencies of the probabilistic-certificate events "
                        "(roomba_bumper, lightdark) for the teacher and the student, on the return rollouts")
    p.add_argument("--print-fsc", action="store_true",
                   help="print the final distilled controller (states, obs->successor rules, "
                        "action maps) after distillation — works for every distiller")
    args = p.parse_args()

    spec, M, model_name, H = SPECS[args.env]
    if args.model:                      # target a specific teacher (e.g. a seed variant)
        model_name = args.model
    Env = M.__dict__[[k for k in M.__dict__ if k.endswith("Env")][0]]
    GAMMA = spec.gamma
    if args.tol_frac is not None:
        # eta is only meaningful relative to the action scale: express it as a fraction
        # of the action range so one number applies across environments.
        _asp = Env().action_space
        _rng = float(np.max(np.asarray(_asp.high, float) - np.asarray(_asp.low, float)))
        args.tol = args.ce_tol = args.tol_frac * _rng
        print(f"  eta = {args.tol_frac} x action-range {_rng:.3f} = {args.tol:.4f}")
    def _parse_cw(s):
        if s == "det":                                # initial-box certificate (no grid; deterministic-obs specs)
            return s
        return [float(x) for x in s.split(",")] if "," in s else float(s)
    if args.cell_width is None:
        cw = spec.default_cw or 0.02
    else:
        cw = _parse_cw(args.cell_width)
    # multi-grid: distil once, verify at each of these (overrides the single cw for Stage 3)
    cw_list = [_parse_cw(s) for s in args.cell_widths] if args.cell_widths else [cw]

    print("=" * 60)
    print(f"  BENCHMARK: {spec.name}   (γ={GAMMA}, H={H})")
    print("=" * 60)

    # ── Stage 1: teacher ──────────────────────────────────────────────
    if args.train or not os.path.exists(model_name + ".zip"):
        print(f"\n  STAGE 1 — training RecurrentPPO for {args.timesteps:,} steps")
        vec = DummyVecEnv([Env] * 4)
        m = RecurrentPPO("MlpLstmPolicy", vec, verbose=0, gamma=GAMMA, n_steps=512,
                         ent_coef=0.01, learning_rate=3e-4,
                         policy_kwargs=dict(lstm_hidden_size=64, n_lstm_layers=1))
        m.learn(total_timesteps=args.timesteps); m.save(model_name)
        print(f"  saved -> {model_name}.zip")
    model = RecurrentPPO.load(model_name)
    tret, tstd = student_eval_rnn(model, Env, GAMMA, H, n=args.eval_episodes, seed=args.seed)
    He = eval_horizon(GAMMA, H)            # inf-horizon eval to match V_cert (see eval_horizon)
    try:
        rret, rstd = M.evaluate_random(n=args.eval_episodes, gamma=GAMMA, max_steps=He)
    except TypeError:                      # module's evaluate_random has no max_steps arg
        rret, rstd = M.evaluate_random(n=args.eval_episodes, gamma=GAMMA)
    print(f"\n  Teacher return : {tret:.3f} ± {tstd:.3f}")
    if args.reach_mc:
        def _t_step(st, obs):
            lstm, es = st
            act, lstm = model.predict(np.asarray(obs).reshape(1, -1), state=lstm, episode_start=np.array([es]),
                                      deterministic=True)
            return act, (lstm, False)
        _print_reach_mc("teacher", reach_mc(lambda: (None, True), _t_step, Env, args.env, GAMMA, H,
                                            n=args.eval_episodes, seed=args.seed), args.eval_episodes)
    print(f"  Random  return : {rret:.3f} ± {rstd:.3f}   (floor)")

    # ── Stage 2: distil ──
    t0 = time.time()
    if args.distiller == "qbn":
        print(f"\n  STAGE 2 — WHITE-BOX QBN (bits={args.qbn_bits})")
        sma = distill_qbn(model, Env, Bh=args.qbn_bits, epochs=args.qbn_epochs,
                          n_episodes=args.cluster_episodes, H=H, seed=args.seed,
                          action_map=args.action_map,
                          **({"dagger_rounds": args.dagger_rounds, "gamma": spec.gamma,
                              "eval_episodes": args.eval_episodes} if args.dagger_rounds > 0 else {}))
    elif args.distiller == "qrc":
        from qrc import distill_qrc
        print(f"\n  STAGE 2 — QRC quantized recurrent controller (Bh={args.qbn_bits}, "
              f"|Q|<=3^{args.qbn_bits}, recurrent behavioural cloning)")
        sma = distill_qrc(model, Env, Bh=args.qbn_bits, epochs=args.qbn_epochs,
                          n_episodes=args.cluster_episodes, H=H, seed=args.seed,
                          action_map=args.action_map,
                          dagger_rounds=args.dagger_rounds, ce_only=args.ce_only,
                          **({"ce_tol_frac": args.ce_tol_frac} if args.ce_tol_frac is not None else {}),
                          gamma=spec.gamma,
                          eval_episodes=(args.eval_episodes if args.dagger_rounds > 0 else 0))
    elif args.distiller == "statemachine":
        from statemachine import distill_statemachine
        print(f"\n  STAGE 2 — BLACK-BOX STATE-MACHINE SYNTHESIS (Inala et al. 2020 student, "
              f"K={args.K} modes, {args.sm_grammar if args.sm_grammar != 'paper' else ('proportional' if args.action_map == 'linear' else 'constant')} grammar, max {args.sm_max_tests} tests/switch)")
        sma = distill_statemachine(model, Env, K=args.K, n_episodes=args.cluster_episodes, H=H,
                                   seed=args.seed, action_map=args.action_map,
                                   obs_sigma=spec.obs_sigma, time_budget=args.distill_timeout,
                                   seg_eta=args.sm_seg_eta, max_segments=args.sm_max_segments,
                                   grammar=args.sm_grammar, max_tests=args.sm_max_tests,
                                   **({"dagger_rounds": args.dagger_rounds, "gamma": spec.gamma,
                                       "eval_episodes": args.eval_episodes} if args.dagger_rounds > 0 else {}))
    else:
        raise SystemExit(f"unsupported distiller {args.distiller}")
    if sma is None:
        # No hypothesis survived: the table exploded on the FIRST iteration, so there was
        # never a candidate to fall back to.  Report a clean failure row instead of a crash.
        why = f"DISTILL TIMEOUT (budget {args.distill_timeout:g}s)"
        print(f"\n  Distilled ({args.distiller}) in {time.time()-t0:.1f}s   FAILED: no hypothesis ({why})")
        print(f"RESULT,{args.env},{args.distiller},"
              f"{args.qbn_bits if args.distiller == 'qbn' else args.K},"
              f"0,{tret:.3f},{tstd:.3f},{rret:.3f},{rstd:.3f},nan,nan,nan,0,"
              f"{time.time()-t0:.1f},nan,{args.action_map}")
        return 2
    distill_s = time.time() - t0
    print(f"\n  Distilled ({args.distiller}) in {distill_s:.1f}s   |Q|={len(sma.partition_rules)}")
    if args.save_fsc:
        import pickle
        with open(args.save_fsc, "wb") as fh:
            pickle.dump(sma, fh)
        print(f"  FSC saved -> {args.save_fsc}")
    if args.print_fsc:
        print("\n" + describe_fsc(sma))
    sret, sstd = student_eval(sma, Env, GAMMA, H, n=args.eval_episodes, seed=args.seed)
    print(f"  Student return : {sret:.3f} ± {sstd:.3f}")
    if args.reach_mc:
        def _s_step(q, obs):
            o = np.asarray(obs).flatten()
            return sma._predict_action(q, o), sma.id_to_label[sma._predict_label(q, o)][0]
        _print_reach_mc("student", reach_mc(lambda: sma.initial_state, _s_step, Env, args.env, GAMMA, H,
                                            n=args.eval_episodes, seed=args.seed), args.eval_episodes)
    _phat = None
    if args.phat_eta is not None:                         # eta-discrepancy rate of the deployed FSC
        from discrepancy import episode_max_gaps
        from gymnasium import spaces as _sp
        _asp = Env().action_space; _disc = isinstance(_asp, _sp.Discrete)
        _rng = 2.0 if _disc else float(np.max(np.asarray(_asp.high, float).ravel()
                                              - np.asarray(_asp.low, float).ravel()))
        from discrepancy import phat_line
        _phat = phat_line(model, sma, Env, H, args.phat_n, _disc, _rng, args.phat_eta, seed=1000 + args.seed)
        print(_phat)                                      # p_hat (same as before) + step_rate + mean_err

    # ── Stage 3: verify (the SAME FSC) at each requested grid ─────────
    param = args.qbn_bits if args.distiller == "qbn" else args.K      # recorded in the RESULT line
    multi = len(cw_list) > 1
    _grid_lines = {}                                  # per-grid lines for --out-dir split logs

    def _pl(g, line):
        print(line); _grid_lines.setdefault(str(g), []).append(line)

    # RESULT,env,distiller,param,Q,teacher,teacher_sd,random,random_sd,student,student_sd,
    #        v_cert,certified,distill_s,verify_s,action_map[,cw]   (action_map kept in its old
    #        position so positional parsers are unaffected; the trailing cw is added ONLY in
    #        multi-grid mode and uses 'x' (not ',') for anisotropic widths to stay CSV-safe).
    def _rline(gcw, res, verify_s):
        tail = ""
        if multi:
            cwtag = "x".join(f"{x:g}" for x in gcw) if isinstance(gcw, list) else f"{gcw:g}"
            tail = f",{cwtag}"
        return (f"RESULT,{args.env},{args.distiller},{param},{len(sma.partition_rules)},"
                f"{tret:.3f},{tstd:.3f},{rret:.3f},{rstd:.3f},{sret:.3f},{sstd:.3f},"
                f"{res['v_cert']:.4f},{int(res['certified'])},{distill_s:.1f},{verify_s:.1f},"
                f"{args.action_map}{tail}")

    def _write_grid(gcw, res, verify_s):
        """DISTILL-ONCE: one log per grid, as if run alone, written as soon as that grid is verified (a run
        killed on a later, finer grid keeps the grids it finished)."""
        if not (args.out_dir and multi and args.cell_widths):
            return
        cli = dict(zip([str(_parse_cw(c)) for c in args.cell_widths], args.cell_widths))
        os.makedirs(args.out_dir, exist_ok=True)
        fn = os.path.join(args.out_dir, f"{args.out_tag}_cw{cli.get(str(gcw), str(gcw))}_s{args.seed}.log")
        with open(fn, "w") as fh:
            fh.write(f"# distill-once-verify-many  grid={gcw}  distilled_in={distill_s:.1f}s  "
                     f"|Q|={len(sma.partition_rules)}\n  Student return : {sret:.3f} ± {sstd:.3f}\n")
            for ln in ([_phat] if _phat else []) + _MC_LINES + _grid_lines.get(str(gcw), []) + [_rline(gcw, res, verify_s)]:
                fh.write(ln + "\n")
    sweep = []                                        # (cw, res, verify_s) per grid
    if args.no_verify:                                # return-only pass: skip the IMDP certificate
        print("\n  STAGE 3 — SKIPPED (--no-verify): reporting Student return only, v_cert=nan")
        sweep.append((cw_list[0], {"v_cert": float("nan"), "certified": False}, 0.0))
    else:
        for gcw in cw_list:
            print(f"\n  STAGE 3 — pessimistic grid certificate (cw={gcw}, threshold={args.threshold})")
            t_ver = time.time()
            res = formal_verify_grid(sma, spec, threshold=args.threshold, cell_width=gcw,
                                     tol=args.verify_tol, verbose=not multi, upper=args.upper)
            verify_s = time.time() - t_ver
            print(f"  cw={gcw}  V_cert={res['v_cert']:.4f}  "
                  f"{'CERTIFIED ✓' if res['certified'] else 'NOT ✗'}  ({verify_s:.1f}s)")
            _pl(gcw, f"VERIFY_INFO cw={gcw} q_raw={res.get('q_raw')} q_min={res.get('q_min')} "
                  f"cells={res.get('cells')}")
            if args.upper:
                _vu = res.get("v_ub")
                _pl(gcw, f"VERIFY_UB cw={gcw} v_cert={res['v_cert']:.4f} v_ub="
                         + (f"{_vu:.4f}" if _vu is not None else "nan"))
            for _sn, _sv in (res.get("cert_sets") or {}).items():   # e.g. train / test initial ranges
                _pl(gcw, f"VERIFY_SPLIT cw={gcw} split={_sn} v_cert={_sv:.4f}")
            if args.reach and getattr(spec, "goal_cell", None) is not None:
                for _ln in reach_cert_lines(sma, spec, gcw, args.goal_radii, args.upper):
                    _pl(gcw, _ln)
            sweep.append((gcw, res, verify_s))
            _write_grid(gcw, res, verify_s)

    print("\n" + "=" * 60)
    print(f"  SUMMARY — {spec.name}")
    print("=" * 60)
    print(f"  Random  : {rret:>8.3f} ± {rstd:.2f}")
    print(f"  Student : {sret:>8.3f} ± {sstd:.2f}   (|Q|={len(sma.partition_rules)}, distiller={args.distiller})")
    print(f"  Teacher : {tret:>8.3f} ± {tstd:.2f}")
    if multi:
        print(f"  V_cert vs grid (|Q|={len(sma.partition_rules)}, finer ->):")
        for gcw, res, vs in sweep:
            print(f"     cw={str(gcw):<16} V_cert={res['v_cert']:>8.4f}  "
                  f"{'CERT' if res['certified'] else 'not '}  ({vs:.1f}s)")
    else:
        res = sweep[0][1]
        print(f"  V_cert  : {res['v_cert']:>8.3f}   {'CERTIFIED ✓' if res['certified'] else 'NOT ✗'}")

    for gcw, res, verify_s in sweep:                  # per-grid logs were written as each grid finished
        print(_rline(gcw, res, verify_s))
    return 0 if all(res["certified"] for _, res, _ in sweep) else 1


def student_eval_rnn(model, Env, gamma, H, n=100, seed=0):
    rng = np.random.default_rng(seed); R = []; He = eval_horizon(gamma, H)
    for _ in range(n):
        e = _mk_env(Env, He); obs, _ = e.reset(seed=int(rng.integers(0, 1_000_000)))
        lstm, es, g, d = None, True, 0.0, 1.0
        for _ in range(He):
            a, lstm = model.predict(obs.reshape(1, -1), state=lstm,
                                    episode_start=np.array([es]), deterministic=True); es = False
            obs, r, term, trunc, _ = e.step(a); g += d * r; d *= gamma
            if term or trunc: break
        R.append(g)
    return float(np.mean(R)), float(np.std(R))


if __name__ == "__main__":
    import sys
    sys.exit(main())
