"""make_bh_select.py — the B_h selection table (paper: Table 15), standalone.

  venv/bin/python make_bh_select.py      -> exhibits/supp/tab_bh_select.tex

Criterion: return of QRC WITHOUT aggregation rounds (round 0 of QRC_DAGGER_TRACE) on the selection seeds 0-2, over the
training horizon H, for B_h = 1..8 (logs/ablate_bh_s012).  The width used (underlined) is the one the held-out
certify logs were run with (logs/v3/<task>_qrcD_b<B_h>_cw0.005_s3.log).
"""
import glob, os, re
from collections import defaultdict
import numpy as np
from latex_style import fmt_table

TASKS = {"tmaze": "T-maze", "evidence": "Evidence", "thermostat": "Thermostat"}
OUT = "exhibits/supp"
PAT = re.compile(r"^(?P<env>.+?)_qrcD_b(?P<b>\d+)_cw[\d.,]+_s(?P<s>\d+)\.log$")
R0 = re.compile(r"r0\([^)]*\)\):Q=\d+:ret=([-\d.]+)")

crit = defaultdict(list)                                    # (task, B_h) -> per-seed round-0 return
for f in glob.glob("logs/ablate_bh_s012/*.log"):
    mt = PAT.match(os.path.basename(f))
    h = R0.search(open(f, errors="ignore").read()) if mt and mt["env"] in TASKS else None
    if h:
        crit[(mt["env"], int(mt["b"]))].append(float(h[1]))
widths = sorted({b for _, b in crit})
used = {}
for k in TASKS:
    g = glob.glob(f"logs/v3/{k}_qrcD_b*_cw0.005_s3.log")
    if g:
        used[k] = int(re.search(r"_qrcD_b(\d+)_", g[0])[1])

L = [r"\begin{table*}[t]", r"\centering", r"\begin{tabular}{@{}l" + "c" * len(widths) + "@{}}", r"\toprule",
     rf" & \multicolumn{{{len(widths)}}}{{c}}{{Bottleneck width $B_h$}} \\", rf"\cmidrule(lr){{2-{1 + len(widths)}}}",
     "Benchmark & " + " & ".join(str(b) for b in widths) + r" \\", r"\midrule"]
for k, name in TASKS.items():
    mean = {b: round(float(np.mean(crit[(k, b)])), 2) for b in widths if crit[(k, b)]}
    top = max(mean.values())
    cells = []
    for b in widths:
        v = crit[(k, b)]
        c = rf"{np.mean(v):.2f}\,$\pm$\,{np.std(v):.2f}" if v else "--"
        c = rf"\textbf{{{c}}}" if v and mean[b] == top else c
        cells.append(rf"\underline{{{c}}}" if used.get(k) == b else c)
    L.append(f"{name} & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Selection of the bottleneck width $B_h$. Return of QRC without aggregation rounds on the three "
      r"selection seeds, over the training horizon $H$. Bold marks the best mean and underline the width used.}",
      r"\label{tab:bh_select}", r"\end{table*}"]
os.makedirs(OUT, exist_ok=True)
open(f"{OUT}/tab_bh_select.tex", "w").write(fmt_table("\n".join(L)))
print(f"-> {OUT}/tab_bh_select.tex   widths used: {used}")
