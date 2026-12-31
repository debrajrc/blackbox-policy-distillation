"""make_gap_table.py — certified bounds on the return lost by deploying a controller instead of the recurrent teacher
(paper: Table 16; Theorem 4.6), standalone.

  venv/bin/python make_gap_table.py      -> exhibits/supp/tab_gap_rnn.tex

With probability at least 1 - delta, for every controller at once (one teacher sample serves them all):

    T - V_up - eps  <=  V^teacher - V^controller  <=  T - V_low + eps,
    eps = 2 W_max sqrt(log(2/delta) / (2N)) + lambda^H W_max,        W_max = R_max / (1 - lambda),

where T is the mean return of the teacher over N rollouts of H steps (logs/teacher_eval; N, H and lambda are read
from those logs) and [V_low, V_up] is the certified interval of the controller at the cell width of Table 1.
Mean +- sd over the ten held-out seeds; bold: the smallest upper bound per task.
"""
import glob, math, os, re
import numpy as np

from exhibit_data import METH, TEX, FSX, nn, vals
from latex_style import fmt_table

DELTA = 0.05
# largest |reward|: 1 on the one-dimensional tasks; Roomba +-10 at the goal / stairs; Light-Dark a bump of at
# most 1 plus the terminal bonus of 30
R_MAX = {"roomba_bumper": 10.0, "lightdark": 31.0}
OUT = "exhibits/supp"
GROUPS = [("Corridor", [("tmaze", "$k=1$"), ("combo_k2", "$k=2$"), ("combo_k3", "$k=3$"), ("combo_k4", "$k=4$")]),
          ("Evidence", [("evidence", "SNR 1.5"), ("evidence_b0.15", "SNR 0.75"), ("evidence_b0.08", "SNR 0.4")]),
          ("", [("thermostat", "Thermostat"), ("roomba_bumper", "Roomba"), ("lightdark", "Light-Dark")])]
D = {**FSX, **{(k, m): nn[(k, m)] for k in ("thermostat", "roomba_bumper", "lightdark") for m in METH if (k, m) in nn}}
TE = re.compile(r"^TEACHER_EVAL task=(\S+) who=teacher n=(\d+) H=(\d+) gamma=(\S+) mean=(\S+)", re.M)
ref = {}
for f in glob.glob("logs/teacher_eval/*.log"):
    for task, n, H, g, mean in TE.findall(open(f, errors="ignore").read()):
        ref[task] = (float(mean), int(n), int(H), float(g))


def eps_of(task):
    _, n, H, g = ref[task]
    w = R_MAX.get(task, 1.0) / (1.0 - g)
    return 2.0 * w * math.sqrt(math.log(2.0 / DELTA) / (2.0 * n)) + g ** H * w


def num(x):
    return f"{x:.2f}".replace("-", "$-$")


def cell(v, bold=False):
    c = rf"{num(float(np.mean(v)))}\,$\pm$\,{num(float(np.std(v)))}"
    return rf"\textbf{{{c}}}" if bold else c


rows, ns, hs = [], set(), set()
for gi, (group, keys) in enumerate(GROUPS):
    if gi:
        rows.append(r"\midrule")
    for i, (k, lab) in enumerate(keys):
        T, n, H, _ = ref[k]; e = eps_of(k); ns.add(n); hs.add(H)
        lo = {m: T - np.array(D[(k, m)]["vub"], float) - e for m in METH}
        hi = {m: T - vals(D, k, m, "low") + e for m in METH}
        best = min(round(float(np.mean(hi[m])), 2) for m in METH)
        head = (rf"\multirow{{{len(keys)}}}{{*}}{{{group}}}" if i == 0 else "") + f" & {lab}" if group else \
            rf"\multicolumn{{2}}{{l}}{{{lab}}}"
        rows.append(head + f" & {e:.2f} & " + " & ".join(
            cell(lo[m]) + " & " + cell(hi[m], round(float(np.mean(hi[m])), 2) == best) for m in METH) + r" \\")

assert len(ns) == 1 and len(hs) == 1, (ns, hs)
N, H = ns.pop(), hs.pop()
tex = "\n".join([
    r"\begin{table}[t]", r"\centering",
    r"\begin{tabular}{ll r " + " ".join(["rr"] * len(METH)) + "}", r"\toprule",
    " & & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{TEX[m]}}}" for m in METH) + r" \\",
    " ".join(rf"\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}" for i in range(len(METH))),
    r"\multicolumn{2}{l}{Task} & $\varepsilon$ & " + " & ".join([r"Gap $\geq$ & Gap $\leq$"] * len(METH)) + r" \\",
    r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
    r"\caption{Certified bounds on the return lost by deploying each controller instead of the recurrent teacher, "
    r"$V^{\pi}-V^{\hat\pi}$ (Theorem~4.6), as mean\,$\pm$\,sd over ten seeds. The teacher's return is estimated from "
    rf"$N={N:,}$ rollouts of $H={H}$ steps, and the bounds hold for all controllers simultaneously with probability "
    rf"at least ${1 - DELTA:g}$ ($\delta={DELTA:g}$). A negative lower bound means the controller may outperform the "
    r"teacher; a positive one certifies that it does not. $\varepsilon$ is dominated by its sampling term "
    r"$2W_{\max}\sqrt{\log(2/\delta)/2N}$, which is large on Roomba and Light-Dark because their terminal rewards "
    r"make $W_{\max}$ large. Bold marks the smallest upper bound per task.}".replace(f"{N:,}", f"{N:,}".replace(",", "{,}")),
    r"\label{tab:gap_rnn}", r"\end{table}"])
os.makedirs(OUT, exist_ok=True)
open(f"{OUT}/tab_gap_rnn.tex", "w").write(fmt_table(tex))
print(f"-> {OUT}/tab_gap_rnn.tex   N={N} H={H} delta={DELTA}   eps: " +
      ", ".join(f"{k}={eps_of(k):.2f}" for _, keys in GROUPS for k, _ in keys))
