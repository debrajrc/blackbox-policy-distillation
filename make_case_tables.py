"""make_case_tables.py — the case-study tables, one pair per teacher, both families in each:
memory size (T-maze -> Combination corridor k = 2, 3, 4) and evidence strength (signal-to-noise 1.5 -> 0.75 -> 0.4).

  venv/bin/python make_case_tables.py     -> exhibits/case_studies/tab_cs_{rnn,pw}{,_cost}.tex

  values: Teacher | Uniform | V_sim | V_low | width = V_up - V_low      (mean +- sd over 10 held-out seeds)
  cost  : action error | |Q| | time = distillation + verification
RNN tables: QRC, PSM†, QBN†.  Planner tables: QRC, PSM† (QBN† needs weights and hidden state).  Every row is always
present; "--" = not available yet (a pending run), and the caption says which.  Data: exhibit_data.py.
"""
import os

from exhibit_data import METH, TEX, TXT, PLAIN, FSX, FSX_PW, nn, pw, tu
from exhibit_tables import f2, metric_cells, grouped_table
from latex_style import fmt_table

OUT = "exhibits/case_studies"
os.makedirs(OUT, exist_ok=True)
DAG = r"$^\dagger$: our reimplementations, modified as described in Sec.~\ref{sec:baselines}."
SEEDS = r"mean\,$\pm$\,sd over 10 held-out seeds (the spread between distilled controllers)"
FAMILIES = [
    (r"Corridor: T-maze and the combination corridor ($k$ cues, at least $2^k$ memory states)",
     [("tmaze", r"T-maze$^{\ast}$ ($k{=}1$)")] + [(f"combo_k{k}", rf"$k{{=}}{k}$") for k in (2, 3, 4)]),
    (r"Evidence: signal-to-noise $\beta/\sigma$",
     [("evidence", r"SNR $1.5^{\ast}$"), ("evidence_b0.15", r"SNR $0.75$"), ("evidence_b0.08", r"SNR $0.4$")]),
    ("",                                              # no section title: just a rule above these rows
     [("thermostat", "Thermostat"), ("roomba_bumper", "Roomba"), ("lightdark", "Light-Dark")]),
]
OTHER = ("thermostat", "roomba_bumper", "lightdark")
_RNN = {**FSX, **{(k, m): nn[(k, m)] for k in OTHER for m in METH if (k, m) in nn}}
_PW = {**FSX_PW, **{(k, m): pw[(k, m)] for k in OTHER for m in ("qrcD", "psmD") if (k, m) in pw}}
SHORT = {"tmaze": "T-maze", "combo_k2": "k=2", "combo_k3": "k=3", "combo_k4": "k=4", "evidence": "SNR 1.5",
         "evidence_b0.15": "SNR 0.75", "evidence_b0.08": "SNR 0.4", "thermostat": "Thermostat",
         "roomba_bumper": "Roomba", "lightdark": "Light-Dark"}
TEACHERS = [
    ("rnn", "RNN teacher", _RNN, METH, "200"),
    ("pw", "POMCPOW planner teacher (40 simulations per step)", _PW, ["qrcD", "psmD"], "100"),
]
VALUES = [("sim", {}), ("low", {}), ("width", {"higher": False})]


def _refkey(D, k, meths=("qrcD", "psmD", "qbnD")):
    """(k, method) of any method with runs (teacher / uniform are pooled per benchmark), else None."""
    return next(((k, m) for m in meths if (k, m) in D), None)
COSTS = [("err", {"d": 3, "higher": False}), ("q", {"higher": False}), ("time", {"higher": False, "time": True})]


def build(tag, tname, D, meths, n_eval):
    vrows, crows, pending = [], [], {}
    for fhead, keys in FAMILIES:
        if fhead:
            vrows.append(("HDR", fhead)); crows.append(("HDR", fhead))
        else:
            vrows.append("MID"); crows.append("MID")
        for k, lab in keys:
            if not any((k, m) in D for m in meths):       # not run yet: keep the row
                pending.setdefault("not run yet", []).append(SHORT[k])
                vrows.append((lab, ["--", "--"], ["--"] * (len(meths) * len(VALUES))))
                crows.append((lab, [], ["--"] * (len(meths) * len(COSTS))))
                continue
            v = [metric_cells(D, k, meths, w, **kw) for w, kw in VALUES]
            c = [metric_cells(D, k, meths, w, **kw) for w, kw in COSTS]
            for grp, name in ((v[2], "width"), (c[0], "action error")):
                miss = [TEX[m] for m, x in zip(meths, grp) if x == "--"]
                if miss:
                    pending.setdefault(f"{name} of {', '.join(miss)}", []).append(SHORT[k])
            t, u = tu(D[_refkey(D, k)])
            vrows.append((lab, [f2(t), f2(u)], sum(v, [])))
            crows.append((lab, [], sum(c, [])))
    pend = (r" --: not available yet (" + "; ".join(f"{w}: {', '.join(ks)}" for w, ks in pending.items()) + ").") \
        if pending else ""
    common = (f"{tname}. " + SEEDS + r". Cell width $0.005$ (Roomba $0.05$, Light-Dark $0.05\times0.15$). $^{\ast}$Main benchmarks (the T-maze has its own constants; "
              r"the combination corridor reads $k$ cues in sequence while the teacher's action does not change; "
              r"Evidence reveals the goal side only through a noisy reading at every step, $\sigma=0.20$, "
              r"$\beta=0.30, 0.15, 0.08$). ")
    noqbn = r"QBN$^\dagger$ needs weights and hidden state, so it cannot distil a planner. " if tag == "pw" else ""
    grouped_table(f"{OUT}/tab_cs_{tag}.tex",
                  [r"Return $V_{\mathrm{sim}}$", r"Lower bound $V_{\mathrm{low}}$", r"Width $V_{\mathrm{up}}-V_{\mathrm{low}}$"],
                  ["Teacher", "Uniform"], vrows,
                  common + rf"$V_{{\mathrm{{sim}}}}$: measured return ({n_eval} episodes). $V_{{\mathrm{{low}}}}$, "
                  r"$V_{\mathrm{up}}$: sound lower and upper bounds on the return from one interval-MDP abstraction; "
                  r"width per seed. Teacher: the teacher's return; Uniform: a uniformly random policy. " + noqbn
                  + r"Bold: the best mean (highest return and bound, smallest width). Sizes and times in "
                  rf"Table~\ref{{tab:cs_{tag}_cost}}." + pend + " " + DAG, f"tab:cs_{tag}", meths=meths)
    grouped_table(f"{OUT}/tab_cs_{tag}_cost.tex",
                  ["Action error", r"Memory states $|Q|$", "Time (s)"], [], crows,
                  common + r"Action error: mean per-step $\lVert\pi(h_t)-\hat\pi(h_t)\rVert$ over the histories of 100 "
                  r"teacher rollouts, divided by the action range. $|Q|$: memory states after minimisation. Time: "
                  r"distillation plus verification of the lower bound, wall-clock on one CPU core"
                  + (r"; distillation includes the planner's searches" if tag == "pw" else "") + ". " + noqbn
                  + r"Bold: the smallest mean." + pend + " " + DAG, f"tab:cs_{tag}_cost", meths=meths)
    return pending


# ── compact layout: one row per method, mean +- sd; values (V_sim, [V_low, V_up], Err.) and cost (|Q|, times) ──
import numpy as np
from exhibit_data import vals


def _mean(D, k, m, what):
    v = vals(D, k, m, what) if (k, m) in D else np.array([])
    return float(np.mean(v)) if len(v) else None


def _best(D, k, meths, what, higher, d):
    v = {m: round(_mean(D, k, m, what), d) for m in meths if _mean(D, k, m, what) is not None}
    if len(v) < 2:
        return set()
    top = max(v.values()) if higher else min(v.values())
    return {m for m in v if v[m] == top}


def _num(x, d):
    if x is None:
        return "--"
    if d == "t":                                       # time: integer seconds, thousands separator
        return f"{x:,.0f}".replace(",", "{,}") if x >= 10 else f"{x:.1f}"
    return f"{x:.{d}f}".replace("-", "$-$")


def _sd(D, k, m, what):
    v = vals(D, k, m, what) if (k, m) in D else np.array([])
    return float(np.std(v)) if len(v) else None


def _pm(D, k, m, what, d, bold=False):
    """mean +- sd (the whole cell bold when best); '--' when missing."""
    mu = _mean(D, k, m, what)
    if mu is None:
        return "--"
    if d == "t":                                       # times: the sd takes the mean's precision
        d = 0 if mu >= 10 else 1
        fm = lambda v: f"{v:,.{d}f}".replace(",", "{,}")
        x, sd = fm(mu), fm(_sd(D, k, m, what))
    else:
        x, sd = _num(mu, d), _num(_sd(D, k, m, what), d)
    cell = rf"{x}\,$\pm$\,{sd}"
    return rf"\textbf{{{cell}}}" if bold else cell


# compact tables: (file suffix, header cells, column spec, one cell per method row, bold rule, caption body)
def _vup(D, k, m):
    return float(np.mean(D[(k, m)]["vub"])) if (k, m) in D and D[(k, m)]["vub"] else None


def _vup_cell(D, k, m):
    if _vup(D, k, m) is None:
        return "--"
    sd = float(np.std(D[(k, m)]["vub"]))
    return _num(_vup(D, k, m), 2) + rf"\,$\pm$\,{_num(sd, 2)}"


def build_long(tag, tname, D, meths, n_eval):
    planner = tag == "pw"
    specs = [
        ("long", "l" + "c" * 4, [r"$V_{\mathrm{sim}}$", r"$V_{\mathrm{low}}$", r"$V_{\mathrm{up}}$", "Err."],
         lambda k, m, bs: [_pm(D, k, m, "sim", 2, m in bs["sim"]), _pm(D, k, m, "low", 2, m in bs["low"]),
                           _vup_cell(D, k, m), _pm(D, k, m, "err", 3, m in bs["err"])],
         rf"$V_{{\mathrm{{sim}}}}$: measured return ({n_eval} episodes); $V_{{\mathrm{{low}}}}$, $V_{{\mathrm{{up}}}}$: sound "
         r"lower and upper bounds on the return (cell width $0.005$; Roomba $0.05$, Light-Dark $0.05\times0.15$); Err.: action error (mean per-step distance to "
         r"the teacher's action over the histories of 100 teacher rollouts, divided by the action range). Bold: the "
         r"best mean per task (highest $V_{\mathrm{sim}}$ and $V_{\mathrm{low}}$, lowest error; $V_{\mathrm{up}}$ is "
         r"not ranked). Sizes and times in Table~\ref{tab:cs_" + tag + r"_long_cost}. "),
        ("long_cost", "l" + "c" * 3, [r"$|Q|$", "Distillation (s)", "Verification (s)"],
         lambda k, m, bs: [_pm(D, k, m, "q", 0, m in bs["q"]), _pm(D, k, m, "ds", "t", m in bs["ds"]),
                           _pm(D, k, m, "vs", "t", m in bs["vs"])],
         r"$|Q|$: memory states after minimisation; times: wall-clock per run on one CPU core; verification computes "
         r"the lower bound $V_{\mathrm{low}}$" + (r"; distillation includes the planner's searches (every query "
                                                    r"replans); for Roomba and Light-Dark, verification also includes "
                                                    r"the upper bound (about $1.1\times$)" if planner else "")
         + r". Bold: the smallest mean. "),
    ]
    for suffix, cols, heads, row, cap in specs:
        ncol = 2 + len(heads)
        L = [r"\begin{table*}[t]", r"\centering", rf"\begin{{tabular}}{{@{{}}l{cols}@{{}}}}", r"\toprule",
             "Task & Method & " + " & ".join(heads) + r" \\"]
        pending = {}
        for fhead, keys in FAMILIES:
            L += [r"\midrule"] + ([rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{{fhead.split(':')[0]}}}}} \\"] if fhead else [])
            for ki, (k, lab) in enumerate(keys):
                if ki:
                    L.append(r"\addlinespace[2pt]")
                if not any((k, m) in D for m in meths):
                    pending.setdefault("not run yet", []).append(SHORT[k])
                bs = {w: _best(D, k, meths, w, h, d) for w, h, d in
                      (("sim", True, 2), ("low", True, 2), ("err", False, 3), ("q", False, 0), ("ds", False, 0),
                       ("vs", False, 0))}
                t, u = (f"{x:.2f}".replace("-", "$-$") for x in tu(D[_refkey(D, k)])) if _refkey(D, k) else ("--", "--")
                if len(meths) >= 3:                   # name / teacher / uniform on the three method rows
                    sub = ["", rf"\quad\textit{{teacher {t}}}", rf"\quad\textit{{uniform {u}}}"]
                else:                                 # two method rows: teacher and uniform share the second
                    sub = ["", rf"\quad\textit{{teacher {t}, uniform {u}}}"]
                for i, m in enumerate(meths):
                    if (k, m) in D and suffix == "long":
                        if _vup(D, k, m) is None:
                            pending.setdefault(r"$V_{\mathrm{up}}$", []).append(SHORT[k])
                        if _mean(D, k, m, "err") is None:
                            pending.setdefault("Err.", []).append(f"{SHORT[k]} {TEX[m]}")
                    task = lab if i == 0 else (sub[i] if i < len(sub) else "")
                    L.append(f"{task} & {TEX[m]} & " + " & ".join(row(k, m, bs)) + r" \\")
        pend = ""
        if pending:
            pend = r"--: not available yet (" + "; ".join(f"{w}: {', '.join(dict.fromkeys(ks))}"
                                                         for w, ks in pending.items()) + "). "
        L += [r"\bottomrule", r"\end{tabular}",
              rf"\caption{{{tname}: the two case-study families (Corridor: T-maze$^{{\ast}}$ and the combination "
              r"corridor, which reads $k$ cues in sequence and needs at least $2^k$ memory states; Evidence: per-step "
              r"signal-to-noise $\beta/\sigma$), then Thermostat, Roomba and Light-Dark; mean\,$\pm$\,sd over 10 held-out seeds (the spread between distilled "
              r"controllers); under each task, the return of the teacher and of a uniformly random policy. " + cap
              + r"$^{\ast}$Main benchmarks. "
              + (r"QBN$^\dagger$ cannot distil a planner (no weights or hidden state). " if planner else "")
              + pend + DAG + "}", rf"\label{{tab:cs_{tag}_{suffix}}}", r"\end{table*}"]
        open(f"{OUT}/tab_cs_{tag}_{suffix}.tex", "w").write("\n".join(L) + "\n")
        print("->", f"{OUT}/tab_cs_{tag}_{suffix}.tex")

# ── method-major layout (the main-text tables): rows = tasks, a column group per method, metrics as sub-columns ──
def build_bym(tag, tname, D, meths, n_eval):
    planner = tag == "pw"
    specs = [
        ("long", ["Teacher", "Uniform"],
         [("sim", r"$V_{\mathrm{sim}}$", 2, True), ("low", r"$V_{\mathrm{low}}$", 2, True),
          ("up", r"$V_{\mathrm{up}}$", 2, None)],
         rf"$V_{{\mathrm{{sim}}}}$: measured return ({n_eval} episodes); $V_{{\mathrm{{low}}}}$, $V_{{\mathrm{{up}}}}$: sound "
         r"lower and upper bounds on the return (cell width $0.005$; Roomba $0.05$, Light-Dark $0.05\times0.15$). "
         r"Teacher, Uniform: the return of the teacher and of a uniformly random policy. Bold: the best mean per task "
         r"(highest $V_{\mathrm{sim}}$ and $V_{\mathrm{low}}$; $V_{\mathrm{up}}$ is not ranked). Action error in "
         r"Table~\ref{tab:cs_" + tag + r"_long_err}; sizes and times in Table~\ref{tab:cs_" + tag + r"_long_cost}. "),
        ("long_err", [], [("err", "Err.", 3, False)],
         r"Action error: mean per-step distance between the teacher's and the controller's action over the "
         r"histories of 100 teacher rollouts, divided by the action range. Bold: the lowest mean. "),
        ("long_cost", [],
         [("q", r"$|Q|$", 0, False), ("ds", r"Distill.\ (s)", "t", False), ("vs", r"Verif.\ (s)", "t", False)],
         r"$|Q|$: memory states after minimisation; times: wall-clock per run on one CPU core; verification computes "
         r"the lower bound $V_{\mathrm{low}}$" + (r"; distillation includes the planner's searches (every query "
                                                    r"replans); for Roomba and Light-Dark, verification also includes "
                                                    r"the upper bound (about $1.1\times$)" if planner else "")
         + r". Bold: the smallest mean. "),
    ]
    for suffix, refs, mets, cap in specs:
        nm, nr = len(mets), len(refs)
        ncol = 1 + nr + nm * len(meths)
        L = [r"\begin{table}[t]", r"\centering", r"\begin{tabular}{@{}l" + "r" * nr + "c" * (nm * len(meths)) + "@{}}",
             r"\toprule",
             " & " * (1 + nr) + " & ".join(rf"\multicolumn{{{nm}}}{{c}}{{{TEX[m]}}}" for m in meths) + r" \\",
             "".join(rf"\cmidrule(lr){{{2 + nr + nm * i}-{1 + nr + nm * (i + 1)}}}" for i in range(len(meths))),
             "Task & " + "".join(f"{r} & " for r in refs) + " & ".join(h for _ in meths for _, h, _, _ in mets) + r" \\"]
        if nm == 1:                                   # e.g. the action-error table: one column per method
            L = [r"\begin{table}[t]", r"\centering", r"\begin{tabular}{@{}l" + "c" * len(meths) + "@{}}", r"\toprule",
                 "Task & " + " & ".join(TEX[m] for m in meths) + r" \\"]
        pending = {}
        for fhead, keys in FAMILIES:
            L += [r"\midrule"] + ([rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{{fhead.split(':')[0]}}}}} \\"] if fhead else [])
            for k, lab in keys:
                have = any((k, m) in D for m in meths)
                if not have:
                    pending.setdefault("not run yet", []).append(SHORT[k])
                if have:                                      # partial: runs still in progress
                    ns = {m: (len(D[(k, m)]["vc"]) if (k, m) in D else 0) for m in meths}
                    if min(ns.values()) < 10:
                        pending.setdefault("seeds so far", []).append(
                            f"{SHORT[k]}: " + ", ".join(f"{TEX[m]} {n}/10" for m, n in ns.items() if n < 10))
                bs = {w: _best(D, k, meths, w, hi, (0 if d == "t" else d)) for w, _, d, hi in mets if hi is not None}
                cells = []
                for m in meths:
                    for w, _, d, hi in mets:
                        if w == "up":
                            cells.append(_vup_cell(D, k, m))
                            if (k, m) in D and _vup(D, k, m) is None:
                                pending.setdefault(r"$V_{\mathrm{up}}$", []).append(SHORT[k])
                        else:
                            cells.append(_pm(D, k, m, w, d, m in bs.get(w, set())))
                            if w == "err" and (k, m) in D and _mean(D, k, m, "err") is None:
                                pending.setdefault("Err.", []).append(f"{SHORT[k]} {TEX[m]}")
                rc = []
                if refs:
                    rc = [(f"{x:.2f}".replace("-", "$-$")) for x in tu(D[_refkey(D, k)])] if _refkey(D, k) \
                        else ["--", "--"]
                L.append(f"{lab} & " + "".join(f"{c} & " for c in rc) + " & ".join(cells) + r" \\")
        pend = ""
        if pending:
            pend = r"--: not available yet (" + "; ".join(f"{w}: {', '.join(dict.fromkeys(ks))}"
                                                         for w, ks in pending.items()) + "). "
        L += [r"\bottomrule", r"\end{tabular}",
              rf"\caption{{{tname}: the two case-study families (Corridor: T-maze$^{{\ast}}$ and the combination "
              r"corridor, which reads $k$ cues in sequence and needs at least $2^k$ memory states; Evidence: per-step "
              r"signal-to-noise $\beta/\sigma$), then Thermostat, Roomba and Light-Dark; mean\,$\pm$\,sd over 10 held-out seeds "
              r"(the spread between distilled controllers). " + cap + r"$^{\ast}$Main benchmarks. "
              + (r"QBN$^\dagger$ cannot distil a planner (no weights or hidden state). " if planner else "")
              + pend + DAG + "}", rf"\label{{tab:cs_{tag}_{suffix}}}", r"\end{table}"]
        txt = "\n".join(L)
        open(f"{OUT}/tab_cs_{tag}_{suffix}.tex", "w").write((fmt_table(txt) if nm > 1 else txt + "\n"))  # wide: table*
        print("->", f"{OUT}/tab_cs_{tag}_{suffix}.tex")


for t in TEACHERS:
    print(f"   {t[0]}: pending -> {build(*t) or 'none'}")
    build_bym(*t)          # method-major (main text); build_long = the one-row-per-method variant
for old in ("tab_cs_tmaze", "tab_cs_tmaze_cost", "tab_cs_evidence", "tab_cs_evidence_cost"):   # earlier layout
    if os.path.exists(f"{OUT}/{old}.tex"):
        os.remove(f"{OUT}/{old}.tex")
