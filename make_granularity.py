"""make_granularity.py — effect of the verification grid: the certified interval [V_low, V_up] against cell width, per
method, one panel per benchmark, for both teachers.

  venv/bin/python make_granularity.py     -> exhibits/granularity/{rnn,pw}_<benchmark>.pdf, {rnn,pw}_legend.pdf,
                                             fig_gran_{rnn,pw}.tex (wrappers), preview.tex

Benchmarks: T-maze, Evidence, Thermostat (cell widths 0.64 -> 0.0025) and Roomba (0.1, 0.05, 0.025).
Raw returns; grey lines = the teacher (dotted) and uniform random (solid).  Per method:
a band from mean V_low to mean V_up over the 10 held-out seeds (V_low: filled markers, V_up: thin line, hollow
markers; one marker per verified cell width), and the measured
return V_sim dashed.  The x axis runs from coarse (left) to fine (right).  Each panel spans [u - 0.6(t-u), u + 1.45(t-u)] (t, u = teacher,
uniform); bounds outside it (coarse grids) are clipped to the frame.
Data: RNN logs/v3_ub + logs/rnn_big_sweep; planner logs/pw_base (exhibit_data.sweep / pw_sweep / big_sweep).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from exhibit_data import (nn, pw, sweep, pw_sweep, big_sweep, SWEEP_CWS, BIG_CWS, METH, COL, TXT, TEX, tu)

OUT = "exhibits/granularity"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
PLOT_TITLE = {"tmaze": r"Corridor ($k=1$)", "evidence": r"Evidence ($\mathrm{SNR}=1.5$)"}   # panel titles in the figures
BENCH = [("tmaze", "T-maze"), ("evidence", "Evidence"), ("thermostat", "Thermostat"), ("roomba_bumper", "Roomba")]
TEACH = {"rnn": dict(ref=nn, line=sweep, big=big_sweep["nn"], meths=METH, name="RNN teacher"),
         "pw": dict(ref=pw, line=pw_sweep, big=big_sweep["pw"], meths=["qrcD", "psmD"],
                    name="POMCPOW planner teacher")}
DAG = r"$^\dagger$: our reimplementations, modified as described in Sec.~\ref{sec:baselines}."


def curve(T, k, m):
    """cell widths and mean V_low, V_up, V_sim (raw returns) at each width (only widths with all three)."""
    cws = BIG_CWS[k] if k in BIG_CWS else SWEEP_CWS
    src = T["big"] if k in BIG_CWS else T["line"]
    if (k, m) not in T["ref"]:
        return None
    t, u = tu(T["ref"][(k, m)])
    xs, lo, up, sim, simsd = [], [], [], [], []
    for cw in cws:
        d = src.get(cw, {}).get((k, m))
        if not d or not d["vub"] or len(d["vub"]) != len(d["vc"]):
            continue
        xs.append(float(cw.split(",")[0])); lo.append(np.mean(d["vc"]))
        up.append(np.mean(d["vub"])); sim.append(np.mean(d["ret"])); simsd.append(np.std(d["ret"]))
    return (np.array(xs), np.array(lo), np.array(up), np.array(sim), np.array(simsd)) if xs else None


def panel(tag, k, title, only=None):
    """one benchmark; all methods overlaid, or only=<method> for a single-method panel (same y range)."""
    T = TEACH[tag]
    fig, ax = plt.subplots(figsize=(2.2, 1.8))
    t, u = tu(T["ref"][(k, "qrcD")])                  # one teacher / uniform reference per benchmark
    YLO, YHI = u - 0.6 * (t - u), u + 1.45 * (t - u)  # same framing in every panel, in the panel's own units
    ax.axhline(t, color="#888888", lw=0.8, ls=":", zorder=1)
    ax.axhline(u, color="#bbbbbb", lw=0.8, ls="-", zorder=1)
    n = {}
    for m in ([only] if only else T["meths"]):
        c = curve(T, k, m)
        if c is None:
            continue
        xs, lo, up, sim, simsd = c
        n[m] = len(xs)
        lo_c, up_c = np.clip(lo, YLO, YHI), np.clip(up, YLO, YHI)
        ax.fill_between(xs, lo_c, up_c, color=COL[m], alpha=0.12, lw=0, zorder=2)
        ax.plot(xs, lo_c, "-o", color=COL[m], lw=1.3, ms=2.5, zorder=4)
        ax.plot(xs, up_c, "-o", color=COL[m], lw=0.7, ms=2.5, mfc="white", mew=0.7, zorder=3)
        ax.axhline(float(np.mean(sim)), color=COL[m], lw=0.8, ls="--", alpha=0.8, zorder=3)
    ax.set_xscale("log"); ax.invert_xaxis(); ax.set_ylim(YLO, YHI)
    ticks = [0.1, 0.05, 0.025] if k in BIG_CWS else [0.64, 0.16, 0.04, 0.01, 0.0025]
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{t:g}" for t in ticks]))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("cell width", fontsize=7); ax.set_ylabel("return", fontsize=7)
    title = PLOT_TITLE.get(k, title)
    ax.tick_params(labelsize=6); ax.set_title(f"{TXT[only]}: {title}" if only else title, fontsize=8)
    ax.grid(color="#eeeeee", lw=0.5, which="major")
    f = f"{tag}_{k}_{only}.pdf" if only else f"{tag}_{k}.pdf"
    fig.savefig(f"{OUT}/{f}", bbox_inches="tight", pad_inches=0.02); plt.close(fig)
    return f if n else None


def legend(tag):
    T = TEACH[tag]
    fig = plt.figure(figsize=(6.8, 0.3)); h = []
    for m in T["meths"]:
        h.append(matplotlib.patches.Patch(color=COL[m], alpha=0.35, label=f"{TXT[m]}: band $[V_{{low}}, V_{{up}}]$"))
    h += [matplotlib.lines.Line2D([], [], color="#444444", lw=1.3, marker="o", ms=2.5, label="$V_{low}$"),
          matplotlib.lines.Line2D([], [], color="#444444", lw=0.7, marker="o", ms=2.5, mfc="white", mew=0.7,
                                  label="$V_{up}$"),
          matplotlib.lines.Line2D([], [], color="#444444", lw=0.8, ls="--", label="$V_{sim}$"),
          matplotlib.lines.Line2D([], [], color="#888888", lw=0.8, ls=":", label="teacher"),
          matplotlib.lines.Line2D([], [], color="#bbbbbb", lw=0.8, label="uniform")]
    fig.legend(handles=h, loc="center", ncol=len(h), frameon=False, fontsize=7, handlelength=1.6, columnspacing=1.0)
    f = f"{tag}_legend.pdf"
    fig.savefig(f"{OUT}/{f}", bbox_inches="tight", pad_inches=0.01); plt.close(fig)
    return f


def wrapper(tag, items, leg):
    T = TEACH[tag]
    L = [f"% Effect of the cell width, {T['name']}: one block per panel -- move blocks to re-arrange.",
         r"% \granw: width of one panel (0.24 fits 4 per row).",
         r"\providecommand{\granw}{0.24\textwidth}", r"\begin{figure*}[t]", r"\centering"]
    for i, (f, title, k) in enumerate(items):
        L += [f"% --- {title}", r"\begin{subfigure}[t]{\granw}", r"\centering",
              rf"\includegraphics[width=\linewidth]{{granularity/{f}}}", rf"\caption{{{title}}}",
              rf"\label{{fig:gran_{tag}_{k}}}", r"\end{subfigure}" + (r"\hfill" if i < len(items) - 1 else "")]
    L += [r"\par\smallskip", rf"\includegraphics[width=0.95\textwidth]{{granularity/{leg}}}",
          rf"\caption{{Effect of the verification grid, {T['name']}: the certified interval "
          r"$[V_{\mathrm{low}}, V_{\mathrm{up}}]$ (band) against the cell width, from coarse (left) to fine (right), "
          r"with the measured return $V_{\mathrm{sim}}$ (dashed); means over 10 held-out seeds of the same controllers "
          r"at every width. Grey lines: the return of the teacher (dotted) and of a uniformly random policy (solid); "
          r"bounds beyond the frame (coarse grids) are drawn at its edge. "
          r"T-maze, Evidence and Thermostat: cell widths $0.64$ to $0.0025$; Roomba: $0.1$, $0.05$, $0.025$. "
          + (r"QBN$^\dagger$ cannot distil a planner. " if tag == "pw" else "") + DAG + "}",
          rf"\label{{fig:gran_{tag}}}", r"\end{figure*}"]
    open(f"{OUT}/fig_gran_{tag}.tex", "w").write("\n".join(L) + "\n")
    print("->", f"{OUT}/fig_gran_{tag}.tex")


def legend_generic(tag):
    fig = plt.figure(figsize=(6.0, 0.3))
    h = [matplotlib.patches.Patch(color="#666666", alpha=0.25, label="band $[V_{low}, V_{up}]$"),
         matplotlib.lines.Line2D([], [], color="#444444", lw=1.3, marker="o", ms=2.5, label="$V_{low}$"),
         matplotlib.lines.Line2D([], [], color="#444444", lw=0.7, marker="o", ms=2.5, mfc="white", mew=0.7,
                                 label="$V_{up}$"),
         matplotlib.lines.Line2D([], [], color="#444444", lw=0.8, ls="--", label="$V_{sim}$"),
         matplotlib.lines.Line2D([], [], color="#888888", lw=0.8, ls=":", label="teacher"),
         matplotlib.lines.Line2D([], [], color="#bbbbbb", lw=0.8, label="uniform")]
    fig.legend(handles=h, loc="center", ncol=len(h), frameon=False, fontsize=7, handlelength=1.6, columnspacing=1.0)
    f = f"{tag}_legend_generic.pdf"
    fig.savefig(f"{OUT}/{f}", bbox_inches="tight", pad_inches=0.01); plt.close(fig)
    return f


def wrapper_bymethod(tag, grid, leg):
    """one row per method, one column per benchmark (each method in its own panel: no overlapping bands)."""
    T = TEACH[tag]
    L = [f"% Effect of the cell width, {T['name']}, one panel per method and benchmark: one row per method.",
         r"% \granw: width of one panel (0.24 fits 4 per row).", r"\providecommand{\granw}{0.24\textwidth}",
         r"\begin{figure*}[t]", r"\centering"]
    for m, files in grid:
        L.append(f"% --- {TXT[m]}")
        L += [rf"\includegraphics[width=\granw]{{granularity/{f}}}" + (r"\hfill" if j < len(files) - 1 else "")
              for j, f in enumerate(files)]
        L.append(r"\par\smallskip")
    L += [rf"\includegraphics[width=0.8\textwidth]{{granularity/{leg}}}",
          rf"\caption{{Effect of the verification grid, {T['name']}, one row per method: the certified interval "
          r"$[V_{\mathrm{low}}, V_{\mathrm{up}}]$ (band) against the cell width, from coarse (left) to fine (right), "
          r"with the measured return $V_{\mathrm{sim}}$ (dashed); means over 10 held-out seeds of the same controllers "
          r"at every width. Grey lines: the return of the teacher (dotted) and of a uniformly random policy (solid); "
          r"panels of one benchmark share the vertical range; bounds beyond the frame (coarse grids) are drawn at its "
          r"edge. T-maze, Evidence and Thermostat: cell widths $0.64$ to $0.0025$; Roomba: $0.1$, $0.05$, $0.025$. "
          + (r"QBN$^\dagger$ cannot distil a planner. " if tag == "pw" else "") + DAG + "}",
          rf"\label{{fig:gran_{tag}_bymethod}}", r"\end{figure*}"]
    open(f"{OUT}/fig_gran_{tag}_bymethod.tex", "w").write("\n".join(L) + "\n")
    print("->", f"{OUT}/fig_gran_{tag}_bymethod.tex")


def stats_by_width(T, k, m):
    """cell width -> (V_low mean, sd, V_up mean, sd, V_sim mean, sd) over seeds (widths with V_up for every seed)."""
    cws = BIG_CWS[k] if k in BIG_CWS else SWEEP_CWS
    src = T["big"] if k in BIG_CWS else T["line"]
    out = {}
    for cw in cws:
        d = src.get(cw, {}).get((k, m))
        if not d or not d["vub"] or len(d["vub"]) != len(d["vc"]):
            continue
        out[f"{float(cw.split(',')[0]):g}"] = (np.mean(d["vc"]), np.std(d["vc"]), np.mean(d["vub"]), np.std(d["vub"]),
                                              np.mean(d["ret"]), np.std(d["ret"]))
    return out


def _ld_ref(tag):
    t, u = tu(TEACH[tag]["ref"][("lightdark", "qrcD")])
    return f"{t:.2f}, uniform {u:.2f}"


def gran_tables(tag):
    """the plotted values with their spread: per benchmark and method two rows, V_low and V_up, mean +- sd over seeds
    at every cell width; V_sim +- sd on the first row."""
    from latex_style import fmt_table
    T = TEACH[tag]
    pm = lambda mu, sd: f"{mu:.2f}\\,$\\pm$\\,{sd:.2f}".replace("-", "$-$")
    for suffix, benches, cws in (("", [b for b in BENCH if b[0] not in BIG_CWS], SWEEP_CWS),
                                 ("_roomba", [b for b in BENCH if b[0] == "roomba_bumper"], BIG_CWS["roomba_bumper"]),
                                 ("_lightdark", [("lightdark", "Light-Dark")], BIG_CWS["lightdark"])):   # table only
        nc = len(cws); keys = [f"{float(x.split(',')[0]):g}" for x in cws]
        L = [r"\begin{table}[t]", r"\centering", r"\begin{tabular}{@{}lllr" + "c" * nc + "@{}}", r"\toprule",
             r" & & & & " + rf"\multicolumn{{{nc}}}{{c}}{{cell width}} \\", rf"\cmidrule(lr){{5-{4 + nc}}}",
             r"Benchmark & Method & Bound & $V_{\mathrm{sim}}$ & "
             + " & ".join("$" + c.replace(",", r"\times") + "$" for c in cws) + r" \\"]
        for k, title in benches:
            L.append(r"\midrule")
            for i, m in enumerate(T["meths"]):
                st = stats_by_width(T, k, m)
                if i:
                    L.append(r"\addlinespace[2pt]")
                vsim = pm(np.mean([v[4] for v in st.values()]), np.mean([v[5] for v in st.values()])) if st else "--"
                for j, (lab, a, b) in enumerate(((r"$V_{\mathrm{low}}$", 0, 1), (r"$V_{\mathrm{up}}$", 2, 3))):
                    cells = [pm(st[w][a], st[w][b]) if w in st else "--" for w in keys]
                    L.append(f"{title if i == 0 and j == 0 else ''} & {TEX[m] if j == 0 else ''} & {lab} & "
                             f"{vsim if j == 0 else ''} & " + " & ".join(cells) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}",
              (rf"\caption{{Effect of the verification grid on Light-Dark ({T['name']}; not plotted): lower and upper bound"
               if suffix == "_lightdark" else
               rf"\caption{{Values plotted in Figure~\ref{{fig:gran_{tag}_bymethod}} ({T['name']}" + (", Roomba" if suffix else "")
               + r"): lower and upper bound")
              + r" $V_{\mathrm{low}}$, $V_{\mathrm{up}}$ at every cell width and the measured "
              r"return $V_{\mathrm{sim}}$; mean\,$\pm$\,sd over 10 held-out seeds (the spread between distilled "
              r"controllers; the same controllers at every width). "
              + (r"Cells are $0.1\times0.3$ ($1{,}600$ cells) and $0.05\times0.15$ ($6{,}400$ cells) on $(x_0, x_1)$, "
                 r"finer on $x_0$, the axis along which the observation noise changes; a finer grid is out of reach "
                 r"(several hours per controller already at $0.05\times0.15$). Teacher " + _ld_ref(tag) + ". "
                 if suffix == "_lightdark" else "") + DAG + "}",
              rf"\label{{tab:gran_{tag}{suffix}}}", r"\end{table}"]
        txt = "\n".join(L)                         # 9 widths: table*, full width; Roomba (3 widths): natural size
        open(f"{OUT}/tab_gran_{tag}{suffix}.tex", "w").write(fmt_table(txt) if not suffix else txt + "\n")
        print("->", f"{OUT}/tab_gran_{tag}{suffix}.tex")

for tag in TEACH:
    gran_tables(tag)
for tag in TEACH:
    grid = [(m, [f for k, title in BENCH if (f := panel(tag, k, title, only=m))]) for m in TEACH[tag]["meths"]]
    wrapper_bymethod(tag, grid, legend_generic(tag))
for tag in TEACH:
    items = [(f, title, k) for k, title in BENCH if (f := panel(tag, k, title))]
    wrapper(tag, items, legend(tag))
    print(f"   {tag}: panels {[i[2] for i in items]}")
open(f"{OUT}/preview.tex", "w").write("\n".join([
    r"\documentclass[twocolumn]{article}", r"\usepackage[margin=1.9cm]{geometry}",
    r"\usepackage{graphicx,amsmath,amssymb,subcaption,booktabs}", r"\graphicspath{{../}}", r"\begin{document}",
    r"\section{x}\label{sec:baselines}", r"\input{fig_gran_rnn}", r"\input{fig_gran_pw}",
    r"\input{fig_gran_rnn_bymethod}", r"\input{fig_gran_pw_bymethod}", r"\input{tab_gran_rnn}",
    r"\input{tab_gran_rnn_roomba}", r"\input{tab_gran_pw}", r"\input{tab_gran_pw_roomba}",
    r"\input{tab_gran_rnn_lightdark}", r"\input{tab_gran_pw_lightdark}", "x", r"\end{document}", ""]))
