"""make_prob_tables.py — probabilistic certificates, one table per teacher, one row per method (mean +- sd over seeds).

  venv/bin/python make_prob_tables.py     -> exhibits/prob/tab_prob_{rnn,pw}.tex, preview.tex

Properties (all over an unbounded horizon: the controller runs with no step limit):
  Roomba       P(reach the goal without touching the stairs)         cell width 0.05
  Light-Dark   P(reach ||x|| <= R), R = 0.5, 1, 1.5, 2                 cell width 0.05 x 0.15
  Thermostat   P(never leave the safe band [0.3, 0.7])                 cell width 0.005
Rows = properties; per method three sub-columns: sim (fraction of rollouts with the event within 200 steps; reference
only), P_low, P_up (sound bounds from the interval-MDP abstraction); plus the teacher's sim.  Thermostat: P_up is trivially 1 (no upper bound is computed for safety) and no simulated
rate was recorded.  Sources: RNN logs/v3_big_ub + logs/v3_big_mc (Roomba, Light-Dark), logs/v3 (Thermostat);
planner logs/pw_base (everything).
"""
import glob, os, re
from collections import defaultdict
import numpy as np

import psm_select
from exhibit_data import PAT, SEL_NN, SEL_PW, METH, TEX, TXT, TMC_P, TREF
from latex_style import fmt_table

OUT = "exhibits/prob"
os.makedirs(OUT, exist_ok=True)
DAG = r"$^\dagger$: our reimplementations, modified as described in Sec.~\ref{sec:baselines}."
RUB = re.compile(r"^REACH_UB cw=.*? p_reach=(\S+) p_reach_ub=(\S+) radius=(\S+)", re.M)
RMC = re.compile(r"^REACH_MC who=(\S+) event=reach radius=(\S+) p=(\S+) n=\d+", re.M)
RSAFE = re.compile(r"^REACH_INFO cw=.*? p_reach=\S+ p_safe=(\S+)", re.M)
MAIN_BIG = ("0.05", "0.05,0.15")
_rad = lambda r: r if r == "native" else f"{float(r):g}"


def collect(ub_globs, mc_globs, safe_glob, sel):
    """(env, method, radius) -> lists: lo, up (main grid), sim; (env, 'teacher', radius) -> sim; thermostat safety."""
    B = defaultdict(lambda: defaultdict(list))
    for f in sorted(g for p in ub_globs for g in glob.glob(p)):
        mt = PAT.match(os.path.basename(f))
        if not mt or mt["cw"] not in MAIN_BIG:
            continue
        m = psm_select.remap(mt["env"], mt["m"], sel, mt["cfg"])
        if m is None:
            continue
        for lo, up, r in RUB.findall(open(f, errors="ignore").read()):
            d = B[(mt["env"], m, _rad(r))]; d["lo"].append(float(lo))
            if up != "nan":
                d["up"].append(float(up))
    for f in sorted(g for p in mc_globs for g in glob.glob(p)):        # simulations do not depend on the grid,
        mt = PAT.match(os.path.basename(f))                            # so read one width per controller
        if not mt or mt["cw"] not in ("0.1", "0.1,0.3", "0.05", "0.05,0.15"):
            continue
        m = psm_select.remap(mt["env"], mt["m"], sel, mt["cfg"])
        if m is None:
            continue
        key = (mt["env"], m, mt["s"])
        if key in collect.seen:
            continue
        collect.seen.add(key)
        for who, r, p in RMC.findall(open(f, errors="ignore").read()):
            B[(mt["env"], m if who == "student" else "teacher", _rad(r))]["sim"].append(float(p))
    for f in sorted(glob.glob(safe_glob)):
        mt = PAT.match(os.path.basename(f))
        m = psm_select.remap(mt["env"], mt["m"], sel, mt["cfg"]) if mt else None
        s = RSAFE.search(open(f, errors="ignore").read()) if m else None
        if s:
            B[("thermostat", m, "safe")]["lo"].append(float(s[1]))
    return B


def uniform_psim(n=2000, seed=0, cache=f"{OUT}/uniform_psim.json"):
    """Event frequencies of a uniformly random policy (same events and 200-step window as the students' P_sim);
    environment-only, so the same for both teachers.  Cached: delete the file to recompute."""
    import json
    if os.path.exists(cache):
        return {tuple(k.split("|")): v for k, v in json.load(open(cache)).items()}
    from bench_specs import SPECS
    from pipeline_bench import reach_mc
    out = {}
    for env in ("roomba_bumper", "lightdark"):
        spec, M, _, H = SPECS[env]
        Env = M.__dict__[[k for k in M.__dict__ if k.endswith("Env")][0]]
        asp = Env().action_space; rng = np.random.default_rng(seed)
        step = lambda st, obs: (rng.uniform(asp.low, asp.high).astype(np.float32), st)
        for (_, r), p in reach_mc(lambda: None, step, Env, env, spec.gamma, H, n=n, seed=seed).items():
            out[(env, _rad(r))] = p
    json.dump({"|".join(k): v for k, v in out.items()}, open(cache, "w"), indent=1)
    return out


UNIF = uniform_psim()
TEACHERS = [
    ("rnn", "RNN teacher", METH, SEL_NN,
     ["logs/v3_big_ub/*.log"], ["logs/v3_big_mc/*.log"], "logs/v3/thermostat_*_cw0.005_s*.log"),
    ("pw", "POMCPOW planner teacher (40 simulations per step)", ["qrcD", "psmD"], SEL_PW,
     ["logs/pw_base/*.log"], ["logs/pw_base/*.log"], "logs/pw_base/thermostat_*_cw0.005_s*.log"),
]
PROPS = [("Roomba", r"goal, never the stairs", "roomba_bumper", "native"),
         ("Light-Dark", r"reach $\lVert x\rVert\le 0.5$", "lightdark", "0.5"),
         ("", r"reach $\lVert x\rVert\le 1$", "lightdark", "1"),
         ("", r"reach $\lVert x\rVert\le 1.5$", "lightdark", "1.5")]
# Thermostat safety (P(never leave [0.3, 0.7]) >= 1.00 for every method and both teachers at cell width <= 0.08) is not
# in the table; its row was ("Thermostat", r"never leave $[0.3, 0.7]$", "thermostat", "safe")


def cell(v, bold=False, d=2):
    if not v:
        return "--"
    c = rf"{np.mean(v):.{d}f}\,$\pm$\,{np.std(v):.{d}f}"
    return rf"\textbf{{{c}}}" if bold else c


def best(B, env, meths, r, fld):
    v = {m: round(float(np.mean(B[(env, m, r)][fld])), 2) for m in meths if B[(env, m, r)][fld]}
    if len(v) < 2:
        return set()
    top = max(v.values()); return {m for m in v if v[m] == top}


for tag, tname, meths, sel, ubg, mcg, safeg in TEACHERS:
    collect.seen = set()
    B = collect(ubg, mcg, safeg, sel)
    n = len(meths)
    # rows = properties; per method three sub-columns: sim | P_low | P_up
    L = [r"\begin{table}[t]", r"\centering", r"\begin{tabular}{@{}llrr" + "ccc" * n + "@{}}", r"\toprule",
         r" & & Teacher & Uniform & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{TEX[m]}}}" for m in meths) + r" \\",
         "".join(rf"\cmidrule(lr){{{5 + 3 * i}-{7 + 3 * i}}}" for i in range(n)),
         r"Domain & Property & $P_{\mathrm{sim}}$ & $P_{\mathrm{sim}}$ & "
         + " & ".join(r"$P_{\mathrm{sim}}$ & $P_{\mathrm{low}}$ & $P_{\mathrm{up}}$" for _ in meths)
         + r" \\"]
    missing = []; n_ref = {}
    for dom, prop, env, r in PROPS:
        L.append(r"\midrule" if dom else r"\addlinespace[1pt]")
        bs, bl = best(B, env, meths, r, "sim"), best(B, env, meths, r, "lo")
        tsim = B[(env, "teacher", r)]["sim"]
        cells = []
        for m in meths:
            d = B[(env, m, r)]
            if not d["lo"]:
                missing.append(f"{dom or 'Light-Dark'} {TXT[m]}")
            cells += [r"n/m\textsuperscript{b}" if r == "safe" else cell(d["sim"], m in bs),
                      cell(d["lo"], m in bl),
                      r"1\textsuperscript{a}" if r == "safe" and d["lo"] else cell(d["up"])]
        # dedicated 10,000-rollout runs (teacher_eval.py), within the students' 200-step window, where present
        t10k = TMC_P.get((env, "teacher", r, 200)) if tag == "rnn" else None
        u10k = TMC_P.get((env, "uniform", r, 200))
        tcell = r"n/m\textsuperscript{b}" if r == "safe" else (f"{t10k:.2f}" if t10k is not None else
                                                                 f"{np.mean(tsim):.2f}" if tsim else "--")
        ucell = f"{u10k:.2f}" if u10k is not None else f"{UNIF[(env, r)]:.2f}" if (env, r) in UNIF else "--"
        if t10k is not None:
            n_ref["t"] = TREF[env]["teacher"][2]
        if u10k is not None:
            n_ref["u"] = TREF[env]["uniform"][2]
        L.append(f"{dom} & {prop} & {tcell} & {ucell} & " + " & ".join(cells) + r" \\")
    n_r = sorted({len(B[(e, m, r)]["lo"]) for _, _, e, r in PROPS for m in meths if B[(e, m, r)]["lo"]})
    L += [r"\bottomrule", r"\end{tabular}",
          rf"\caption{{Probabilistic certificates, {tname}: mean\,$\pm$\,sd over "
          + "/".join(map(str, n_r)) + r" held-out seeds. $P_{\mathrm{low}}$, $P_{\mathrm{up}}$: sound lower and upper "
          r"bounds on the probability of the property when the controller runs with no step limit, from the "
          r"interval-MDP abstraction (cell width $0.05$ for Roomba, $0.05\times0.15$ for Light-Dark). Goal cells count only if they lie entirely inside the goal for the lower bound and if they "
          r"may overlap it for the upper bound; stairs cells count as soon as they may overlap "
          r"for the lower bound and only if they lie entirely inside for the upper bound. $P_{\mathrm{sim}}$: fraction of 100--200 "
          r"rollouts with the event within 200 steps, for reference (the only number available for the teacher"
          + (", " + f"{n_ref['t']:,}".replace(",", "{,}") + " rollouts" if n_ref.get("t") else "") + r"; Uniform: a uniformly random policy, "
          + (f"{n_ref['u']:,}".replace(",", "{,}") if n_ref.get("u") else r"2{,}000") + r" rollouts). "
          r"Bold: the best mean $P_{\mathrm{sim}}$ and $P_{\mathrm{low}}$. "
          + (r"QBN$^\dagger$ cannot distil a planner. " if tag == "pw" else "")
          + (r"--: not available (" + ", ".join(missing) + "). " if missing else "") + DAG + "}",
          rf"\label{{tab:prob_{tag}}}", r"\end{table}"]
    open(f"{OUT}/tab_prob_{tag}.tex", "w").write(fmt_table("\n".join(L)))      # house style: table*, full width
    print(f"-> {OUT}/tab_prob_{tag}.tex   seeds {n_r}" + (f"   missing {missing}" if missing else ""))

open(f"{OUT}/preview.tex", "w").write("\n".join([
    r"\documentclass[twocolumn]{article}", r"\usepackage[margin=1.9cm]{geometry}",
    r"\usepackage{booktabs,graphicx,amsmath,amssymb}", r"\begin{document}", r"\section{x}\label{sec:baselines}",
    r"\input{tab_prob_rnn}", r"\input{tab_prob_pw}", "x", r"\end{document}", ""]))
