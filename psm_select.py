"""psm_select.py — PSM† with its action GRAMMAR treated as a hyperparameter (like K): per benchmark,
the grammar ('sm' = paper grammar, 'smx' = affine over the full observation + unbounded switch
trees) and K are the ones with the best mean return on the SELECTION seeds.  The selection
(`key fam K ...` lines in logs/psm_grammar*.tsv) is read by every report: logs of the selected family AND K are reported as method 'psm' (or 'psmD' for
the counterexample-round variants smD / smxD); every other PSM log is dropped.  Matching K matters:
a directory can hold certificates of several K, which must not be pooled.  Keys without an entry
keep the paper grammar (any K)."""


def load(path):
    sel = {}
    if path:
        for ln in open(path):
            p = ln.split()
            if len(p) >= 2 and not ln.startswith("#"):
                sel[p[0]] = (p[1], p[2] if len(p) >= 3 else None)
    return sel


def remap(key, method, sel, cfg=None):
    """Reported method: 'psm' / 'psmD' for the selected PSM grammar and K, None to drop any other
    PSM log, unchanged for every non-PSM method.  Without a selection (sel is None) nothing changes."""
    base = method[:-1] if method in ("smD", "smxD") else method
    if sel is None or base not in ("sm", "smx"):
        return method
    fam, k = sel.get(key, ("sm", None))
    if base != fam or (k is not None and cfg is not None and cfg != k):
        return None
    return "psmD" if method.endswith("D") else "psm"
