"""exhibit_tables.py — LaTeX table helpers shared by make_exhibits.py and make_case_tables.py: mean +- sd cells, best-mean
bolding at the displayed precision, and a grouped table (methods repeated under each metric group)."""
import numpy as np

from latex_style import fmt_table
from exhibit_data import METH, TEX, vals


# ── formatting helpers ──────────────────────────────────────────────────────────────────────────
def f2(x, d=2):
    return f"{x:.{d}f}".replace("-", "$-$")


def pm(v, d=2):
    v = np.asarray(v, float)
    return f"{v.mean():.{d}f}\\,$\\pm$\\,{v.std():.{d}f}".replace("-", "$-$") if len(v) else "--"


def pmt(v):                                         # times: integers at or above 10 s, thousands separator
    v = np.asarray(v, float)
    if not len(v):
        return "--"
    d = 0 if v.mean() >= 10 else 1
    fm = lambda x: f"{x:,.{d}f}".replace(",", "{,}")
    return f"{fm(v.mean())}\\,$\\pm$\\,{fm(v.std())}"


def disp(v, d):
    return round(float(np.mean(v)), d)


def bold_set(cells, higher=True, d=2):
    """methods whose displayed mean is best (ties at the displayed precision all count)."""
    dv = {m: disp(v, d) for m, v in cells.items() if len(v)}
    if len(dv) < 2:
        return set()
    top = max(dv.values()) if higher else min(dv.values())
    return {m for m in dv if dv[m] == top}


def B(x, on):
    return rf"\textbf{{{x}}}" if on else x


def grouped_table(path, groups, refs, rows, caption, label, meths=METH, star=True):
    """groups: list of header strings; rows: list of (name, [ref cells], [cells: len(groups)*len(meths)]) or
    the string 'MID' for a \\midrule."""
    n = len(meths); o = 2 + len(refs)
    L = [r"\begin{table}[t]", r"\centering", r"\begin{tabular}{@{}l" + "r" * len(refs) + "c" * (n * len(groups)) + "@{}}",
         r"\toprule",
         " & " * (1 + len(refs)) + " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{g}}}" for g in groups) + r" \\",
         "".join(rf"\cmidrule(lr){{{o + n * i}-{o - 1 + n * (i + 1)}}}" for i in range(len(groups))),
         r"Benchmark & " + "".join(f"{r} & " for r in refs) + " & ".join(" & ".join(TEX[m] for m in meths) for _ in groups)
         + r" \\", r"\midrule"]
    ncol = 1 + len(refs) + n * len(groups)
    for r in rows:
        if r == "MID":
            L.append(r"\midrule")
        elif r[0] == "HDR":                          # section header spanning the table, e.g. the teacher
            L.append(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\emph{{{r[1]}}}}} \\")
        else:
            L.append(f"{r[0]} & " + "".join(f"{c} & " for c in r[1]) + " & ".join(r[2]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    open(path, "w").write(fmt_table("\n".join(L)))
    print("->", path)


def metric_cells(D, k, meths, what, d=2, higher=True, time=False):
    cells = {m: (vals(D, k, m, what) if (k, m) in D else np.array([])) for m in meths}
    bs = bold_set(cells, higher, 0 if what == "q" else d) if not time else \
        bold_set({m: v for m, v in cells.items()}, higher, 0)
    out = []
    for m in meths:
        v = cells[m]
        s = (pmt(v) if time else pm(v, 0 if what == "q" else d)) if len(v) else "--"
        out.append(B(s, m in bs))
    return out
