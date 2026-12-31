"""exhibit_data.py — the data behind exhibits/ (AAMAS 2027 exhibits plan), parsed straight from the logs.

Standalone copy of make_paper_tables.py's loader (that script runs on import), so the old paper/ pipeline is
untouched.  Every per-setting entry is a dict of per-seed lists (10 held-out seeds, 3-12):
  ret  measured return V_sim (200 episodes)     ret_sd  per-episode sd of that return
  vc   certified lower bound V_low              vub     certified upper bound V_up (absent where not run)
  t, u teacher / uniform return                 q       memory states after minimisation
  ds, vs  distillation / verification time (s; verification = lower bound only, from the original runs)
  err  action error (mean |a - a_hat| / range over teacher histories)

Sources
  nn   RNN teacher, 9 benchmarks: logs/v3_ub + logs/v3_big_ub (u, ds, vs, q, err from logs/v3 + logs/v3_big)
  pw   planner teacher, 9 benchmarks: logs/v3_pw (small) + logs/v3_pw_fix (Roomba, Light-Dark); no V_up yet
  fs   tasks that need more memory: logs/variants/<variant>/cert (+ V_up from logs/variants_ub/<variant> when present)
  sweep[cw]  RNN teacher at every cell width of the sweep (1-D benchmarks), V_up from logs/v3_ub, times from logs/v3
"""
import glob, os, re
from collections import defaultdict
import numpy as np

import psm_select

PAT = re.compile(r"^(?P<env>.+?)_(?P<m>qrcD|qbnD|smxD|smD)_(?P<cfg>[A-Za-z0-9.]+)_cw(?P<cw>[\d.,]+)_s(?P<s>\d+)\.log$")
METH = ["qrcD", "psmD", "qbnD"]
TEX = {"qrcD": "QRC", "psmD": r"PSM$^\dagger$", "qbnD": r"QBN$^\dagger$"}
TXT = {"qrcD": "QRC", "psmD": "PSM†", "qbnD": "QBN†"}
COL = {"qrcD": "#2a78d6", "psmD": "#eb6834", "qbnD": "#1baf7a"}          # validated categorical slots 1-3
ENV_NAME = {"tmaze": "T-maze", "evidence": "Evidence", "thermostat": "Thermostat",
            "roomba_bumper": "Roomba", "lightdark": "Light-Dark",
            "combo_k2": r"Combo $k{=}2$", "combo_k3": r"Combo $k{=}3$", "combo_k4": r"Combo $k{=}4$",
            "evidence_b0.15": r"Evidence, SNR $0.75$", "evidence_b0.08": r"Evidence, SNR $0.4$"}
PLAIN = {"tmaze": "T-maze", "evidence": "Evidence", "thermostat": "Thermostat",
         "roomba_bumper": "Roomba", "lightdark": "Light-Dark", "combo_k2": "Combo k=2", "combo_k3": "Combo k=3",
         "combo_k4": "Combo k=4", "evidence_b0.15": "Evidence SNR 0.75", "evidence_b0.08": "Evidence SNR 0.4"}
MAIN = ["tmaze", "evidence", "thermostat", "roomba_bumper", "lightdark"]
ONED = MAIN[:3]                                           # the 1-D benchmarks (cell-width sweep)
SWEEP_CWS = ["0.64", "0.32", "0.16", "0.08", "0.04", "0.02", "0.01", "0.005", "0.0025"]
MAIN_CWS = {"0.005", "0.05", "0.05,0.15"}
VARIANTS = ["combo_k2", "combo_k3", "combo_k4", "evidence_b0.15", "evidence_b0.08"]
SNR = {"evidence": 1.5, "evidence_b0.15": 0.75, "evidence_b0.08": 0.4}            # beta / sigma, sigma = 0.20
MEM_LB = {"tmaze": 2, "combo_k2": 4, "combo_k3": 8, "combo_k4": 16}                # 2^k at the final decision
FLDS = ("ret", "ret_sd", "vc", "vub", "t", "u", "q", "ds", "vs", "err", "phat")
UB = re.compile(r"^VERIFY_UB cw=.*? v_cert=\S+ v_ub=(\S+)", re.M)
PH = re.compile(r"^PHAT eta_frac=\S+ p_hat=(\S+) n=\d+ step_rate=\S+ mean_err=(\S+)", re.M)


def load(paths, sel, cws, key_of=lambda f, mt: mt["env"]):
    """(key, method) -> {field: [per-seed values]}, seeds kept aligned via d['seed']."""
    D = defaultdict(lambda: defaultdict(list))
    for f in sorted(g for p in paths for g in glob.glob(p)):
        mt = PAT.match(os.path.basename(f))
        if not mt or mt["cw"] not in cws:
            continue
        key = key_of(f, mt)
        m = psm_select.remap(key, mt["m"], sel, mt["cfg"])
        if m is None:
            continue
        txt = open(f, errors="ignore").read()
        r = re.findall(r"^RESULT,.*$", txt, re.M)
        if not r:
            continue
        p = r[-1].split(","); q = re.search(r"VERIFY_INFO cw=\S+ q_raw=(\d+) q_min=(\d+)", txt)
        d = D[(key, m)]
        d["seed"].append(int(mt["s"]))
        d["ret"].append(float(p[9])); d["ret_sd"].append(float(p[10])); d["vc"].append(float(p[11]))
        d["t"].append(float(p[5])); d["u"].append(float(p[7]))
        d["q"].append(float(q[2]) if q else float(p[4])); d["ds"].append(float(p[13])); d["vs"].append(float(p[14]))
        ub = UB.search(txt)
        if ub and ub[1] != "nan":
            d["vub"].append(float(ub[1]))
        ph = PH.search(txt)
        if ph:
            d["phat"].append(float(ph[1])); d["err"].append(float(ph[2]))
    return D


def _by_seed(d):
    return {s: i for i, s in enumerate(d["seed"])}


def _merge_vub(D, U):
    """Copy V_up from rerun logs U into D, matched seed by seed; only when every seed of D has one (a setting with
    reruns still missing stays without V_up, so widths are never computed from mismatched seeds)."""
    for k, d in D.items():
        u = U.get(k)
        if not u or not u["vub"] or len(u["vub"]) != len(u["seed"]):
            continue
        us = dict(zip(u["seed"], u["vub"]))
        if all(sd in us for sd in d["seed"]):
            d["vub"] = [us[sd] for sd in d["seed"]]


def _graft(D, orig, flds):
    """Replace fields of D by the original runs' values, matched seed by seed (same controllers)."""
    for k, d in D.items():
        o = orig.get(k)
        if not o:
            continue
        oi = _by_seed(o)
        for fld in flds:
            if o[fld] and len(o[fld]) == len(o["seed"]):
                d[fld] = [o[fld][oi[s]] for s in d["seed"] if s in oi]


SEL_NN = psm_select.load("logs/psm_grammar.tsv")
# RNN teacher at the main grid: reruns with the corrected verifier + V_up; the uniform return (unseeded), the times
# (the reruns add the upper-bound pass), |Q| (the minimisation guard can fire on other seeds) and the action error
# (logged only in the original runs) come from the original runs of the SAME controllers
nn = load(["logs/v3_ub/*.log", "logs/v3_big_ub/*.log"], SEL_NN, MAIN_CWS)
_nn_orig = load(["logs/v3/*.log", "logs/v3_big/*.log"], SEL_NN, MAIN_CWS)
_graft(nn, _nn_orig, ("u", "ds", "vs", "q", "err", "phat"))

# the cell-width sweep (1-D benchmarks): V_low, V_up from logs/v3_ub; verification times (lower bound only) from logs/v3
sweep = {}
for cw in SWEEP_CWS:
    S = load(["logs/v3_ub/*.log"], SEL_NN, {cw}); _graft(S, load(["logs/v3/*.log"], SEL_NN, {cw}), ("u", "vs"))
    sweep[cw] = S

# planner teacher
SEL_PW = psm_select.load("logs/psm_grammar_pw.tsv")
for _f in sorted(glob.glob("logs/pw_big/psm_grammar_*.tsv")):
    if "_all_" not in _f:
        SEL_PW.update(psm_select.load(_f))
# 1-D benchmarks: logs/v3_pw (verification times = lower bound only), V_up from the P1 rerun of the SAME controllers
# (logs/pw_base).  Roomba / Light-Dark: logs/pw_base only -- its planner rollouts for --reach-mc ran before
# distillation and advanced the planner's random stream, so those are new controllers (same configs and seeds);
# their verification times include the upper-bound pass.
_PW_NEW = ("roomba_bumper", "lightdark")
pw = load([f for f in glob.glob("logs/v3_pw/*.log") if not os.path.basename(f).startswith(_PW_NEW)]
          + [f for f in glob.glob("logs/pw_base/*.log") if os.path.basename(f).startswith(_PW_NEW)], SEL_PW, MAIN_CWS)
_merge_vub(pw, load(["logs/pw_base/*.log"], SEL_PW, MAIN_CWS))
PW_KEYS = [k for k in MAIN if (k, "qrcD") in pw and (k, "psmD") in pw]
# planner cell-width sweep (P1): V_low and V_up at every width, T-maze / Evidence / Thermostat
pw_sweep = {cw: load(["logs/pw_base/*.log"], SEL_PW, {cw}) for cw in SWEEP_CWS}
# Roomba / Light-Dark at several widths, both teachers (RNN: logs/rnn_big_sweep; planner: logs/pw_base)
BIG_CWS = {"roomba_bumper": ["0.1", "0.05", "0.025"], "lightdark": ["0.1,0.3", "0.05,0.15"]}
big_sweep = {t: {cw: load([src], sel, {cw}) for cw in sorted({c for v in BIG_CWS.values() for c in v})}
             for t, src, sel in (("nn", "logs/rnn_big_sweep/*.log", SEL_NN), ("pw", "logs/pw_base/*.log", SEL_PW))}

# tasks that need more memory; T-maze and Evidence (SNR 1.5) are the main benchmarks (same rows as Table 4)
_fkey = lambda f, mt: f.split(os.sep)[2]
fs = load(["logs/variants/*/cert/*.log"], psm_select.load("logs/psm_grammar_variants.tsv"), {"0.005"}, _fkey)
_merge_vub(fs, load(["logs/variants_ub/*/*.log"], psm_select.load("logs/psm_grammar_variants.tsv"), {"0.005"}, _fkey))
# R1 reruns (same controllers): the action error (PHAT, identical in every width's log) and the other 8 widths
_rkey = lambda f, mt: f.split(os.sep)[2]
var_sweep = {cw: load(["logs/rnn_var/*/*.log"], psm_select.load("logs/psm_grammar_variants.tsv"), {cw}, _rkey)
             for cw in SWEEP_CWS}
var_sweep["0.005"] = fs
_graft(fs, var_sweep["0.64"], ("err", "phat"))     # the coarsest width finishes first: the most complete PHAT source
# Combo V_up: the combo spec had no reward-peak hook before 8 Oct, so logs/variants_ub and logs/rnn_var carry v_ub=nan;
# the R1c rerun (logs/rnn_var_ub, same controllers, all 9 widths) has it
# (+ logs/rnn_var_ub005: the same controllers at 0.005 only, the faster way to the main-width V_up)
_merge_vub(fs, load(["logs/rnn_var_ub/*/*.log", "logs/rnn_var_ub005/*/*.log"],
                    psm_select.load("logs/psm_grammar_variants.tsv"), {"0.005"}, _rkey))
for _cw in SWEEP_CWS:
    _ub = load(["logs/rnn_var_ub/*/*.log"], psm_select.load("logs/psm_grammar_variants.tsv"), {_cw}, _rkey)
    for _k, _d in _ub.items():
        if _k not in var_sweep[_cw] or len(_d["vc"]) > len(var_sweep[_cw][_k]["vc"]):
            var_sweep[_cw][_k] = _d

# planner teacher on the variants (P2: logs/pw_var/<variant>/cert; PSM selection per variant in psm_grammar.tsv)
SEL_PWV = {}
for _f in glob.glob("logs/pw_var/*/psm_grammar.tsv"):
    _p = open(_f).read().split()
    if len(_p) >= 3:
        SEL_PWV[_f.split(os.sep)[2]] = (_p[1], _p[2])
pwv = load(["logs/pw_var/*/cert/*.log"], SEL_PWV, {"0.005"}, lambda f, mt: f.split(os.sep)[2])
FS_ROWS = ["tmaze", "combo_k2", "combo_k3", "combo_k4", "evidence", "evidence_b0.15", "evidence_b0.08"]


# ── one teacher / uniform reference per benchmark: every run re-evaluates the same teacher (and the uniform policy),
#    so pool those evaluations over all methods' runs; per-method references would make identical controllers
#    normalise differently (T-maze: every controller certifies 18.7598)
def _pool_refs(D, ref=None):
    for key in {k for k, _ in D}:
        src = ref if ref is not None else D
        T = [x for (k, m), d in src.items() if k == key for x in d["t"]]
        U = [x for (k, m), d in src.items() if k == key for x in d["u"]]
        for (k, m), d in D.items():
            if k == key and T:
                d["t_ref"], d["u_ref"] = float(np.mean(T)), float(np.mean(U))


_pool_refs(nn); _pool_refs(pw); _pool_refs(fs); _pool_refs(pwv)
FSX = {**{k: v for k, v in fs.items() if k[0] in VARIANTS}, **{(k, m): nn[(k, m)] for k in ("tmaze", "evidence") for m in METH}}
FSX_PW = {**{k: v for k, v in pwv.items() if k[0] in VARIANTS},
          **{(k, m): pw[(k, m)] for k in ("tmaze", "evidence") for m in ("qrcD", "psmD") if (k, m) in pw}}
for _cw in SWEEP_CWS:
    _pool_refs(sweep[_cw], ref=nn)


# ── dedicated reference runs (teacher_eval.py -> logs/teacher_eval/<task>.log: 10,000 rollouts of 400 steps) replace
#    the pooled values where present: the RNN teacher in the RNN datasets, the uniform policy (environment-only) in all
TE = re.compile(r"^TEACHER_EVAL task=(\S+) who=(\S+) n=(\d+) H=(\d+) gamma=\S+ mean=(\S+) sd=(\S+) se=(\S+)", re.M)
TMC = re.compile(r"^TEACHER_MC task=(\S+) who=(\S+) event=\S+ radius=(\S+) within=(\d+) p=(\S+) n=\d+", re.M)


def teacher_refs(pattern="logs/teacher_eval/*.log"):
    """{task: {"teacher"|"uniform": (mean, se, n, H)}} and {(task, who, radius, within): p}."""
    ref, mc = {}, {}
    for f in glob.glob(pattern):
        txt = open(f, errors="ignore").read()
        for task, who, n, H, mean, sd, se in TE.findall(txt):
            ref.setdefault(task, {})[who] = (float(mean), float(se), int(n), int(H))
        for task, who, rad, w, p in TMC.findall(txt):
            mc[(task, who, f"{float(rad):g}" if rad != "native" else rad, int(w))] = float(p)
    return ref, mc


TREF, TMC_P = teacher_refs()


def _apply_refs(D, teacher):
    for (k, m), d in D.items():
        r = TREF.get(k, {})
        if "t_ref" not in d and d.get("t"):
            d["t_ref"], d["u_ref"] = float(np.mean(d["t"])), float(np.mean(d["u"]))
        if teacher and "teacher" in r:
            d["t_ref"] = r["teacher"][0]
        if "uniform" in r:
            d["u_ref"] = r["uniform"][0]


for _D in [nn, fs, *sweep.values(), *var_sweep.values(), *big_sweep["nn"].values()]:
    _apply_refs(_D, teacher=True)
for _D in [pw, pwv, *pw_sweep.values(), *big_sweep["pw"].values()]:
    _apply_refs(_D, teacher=False)


# ── per-seed derived quantities ─────────────────────────────────────────────────────────────────
def tu(d):
    return (d["t_ref"], d["u_ref"]) if "t_ref" in d else (float(np.mean(d["t"])), float(np.mean(d["u"])))


def norm(d, fld):
    t, u = tu(d); return (np.array(d[fld], float) - u) / (t - u)


def width(d):
    return (np.array(d["vub"], float) - np.array(d["vc"], float)) if d["vub"] else np.array([])


def nwidth(d):
    t, u = tu(d); return width(d) / (t - u)


def total(d):
    return np.array(d["ds"], float) + np.array(d["vs"], float)


def vals(D, k, m, what):
    """Per-seed values of one metric: nlow, nsim, nwidth, low, sim, width, q, time, err, vs, ds."""
    d = D[(k, m)]
    return {"nlow": lambda: norm(d, "vc"), "nsim": lambda: norm(d, "ret"), "nwidth": lambda: nwidth(d),
            "nup": lambda: norm(d, "vub") if d["vub"] else np.array([]),
            "low": lambda: np.array(d["vc"], float), "sim": lambda: np.array(d["ret"], float),
            "width": lambda: width(d), "q": lambda: np.array(d["q"], float), "time": lambda: total(d),
            "err": lambda: np.array(d["err"], float), "vs": lambda: np.array(d["vs"], float),
            "ds": lambda: np.array(d["ds"], float)}[what]()


HIGHER = {"nlow": True, "nsim": True, "nup": True, "low": True, "sim": True, "nwidth": False, "width": False, "q": False,
          "time": False, "err": False, "vs": False, "ds": False}


def wtl(D, keys, base, what, alpha=0.05):
    """Strict wins / ties / losses of QRC against `base` (Welch's t-test, p < alpha); ties never count as wins."""
    from scipy.stats import ttest_ind
    W = T = L = 0; per = {}
    for k in keys:
        if (k, base) not in D or (k, "qrcD") not in D:
            continue
        a, b = vals(D, k, "qrcD", what), vals(D, k, base, what)
        if len(a) < 2 or len(b) < 2:
            continue
        if np.allclose(a, a[0]) and np.allclose(b, b[0]):
            res = 0 if np.isclose(a[0], b[0]) else (1 if (a[0] > b[0]) == HIGHER[what] else -1)
        else:
            pv = ttest_ind(a, b, equal_var=False).pvalue
            better = (a.mean() > b.mean()) == HIGHER[what]
            res = 0 if not (pv < alpha) else (1 if better else -1)
        per[k] = res; W += res == 1; T += res == 0; L += res == -1
    return W, T, L, per
