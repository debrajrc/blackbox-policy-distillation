"""latex_style.py — one house style for every generated LaTeX table:
table* (full width), no font-size / tabcolsep tweaks, the tabular scaled with \\resizebox{\\hsize}{!}{...}.
Used by every report_*.py that writes a table:  txt = fmt_table(txt)."""
import re


def fmt_table(txt: str) -> str:
    lines = []
    for ln in txt.splitlines():
        s = ln.strip()
        if s in (r"\small", r"\scriptsize", r"\footnotesize") or s.startswith(r"\setlength{\tabcolsep}"):
            continue
        if s.startswith(r"\resizebox{"):                 # drop any earlier resizebox wrapper
            continue
        ln = ln.replace(r"\centering\small", r"\centering").replace(r"\centering\scriptsize", r"\centering")
        ln = ln.replace(r"\end{tabular}}", r"\end{tabular}")
        lines.append(ln)
    out = "\n".join(lines)
    out = re.sub(r"\\begin\{table\}", r"\\begin{table*}", out)
    out = re.sub(r"\\end\{table\}", r"\\end{table*}", out)
    out = out.replace(r"\begin{tabular}", "\\resizebox{\\hsize}{!}{%\n\\begin{tabular}", 1) \
        if r"\begin{tabular}" in out else out
    out = out.replace(r"\end{tabular}", "\\end{tabular}%\n}", 1)
    return out + ("\n" if not out.endswith("\n") else "")
