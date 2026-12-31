# Black-Box Distillation of POMDP Controllers into Certified Symbolic Policies

This repository contains the code and the experiment logs behind every table and figure of the experiments
(Section 5 and Appendix D): the ten tasks — the corridor (k = 1, the T-maze, and the combination corridor
k = 2, 3, 4), Evidence (signal-to-noise 1.5, 0.75, 0.4), Thermostat, Roomba and Light-Dark — and the three
methods, QRC, PSM† and QBN†.

**Authors:** Debraj Chakraborty, Dominik Wagner, Leon Witzman, Luke Ong

<!-- Published at AAMAS 2027; see [Citation](#citation). -->

## Contents

| Path | What it is |
|---|---|
| `qrc.py` | QRC: the recurrent controller with ternary memory, extraction of the s-MA, aggregation rounds (Section 3) |
| `fsc_verify_grid.py` | the interval-MDP certificate: sound lower / upper bounds on the return and on reach–avoid probabilities (Section 4.1) |
| `discrepancy.py` | action error and η-discrepancy rate of a distilled controller (Section 4.2) |
| `statemachine.py` | PSM†, our adaptation of the state-machine student of Inala et al. (2020) |
| `qbn.py`, `hidden_state_cluster.py` | QBN†, our adaptation of Koul et al. (2019); the observation-driven extractor shared with QRC |
| `dagger_fsc.py` | the aggregation (counterexample) rounds shared by QBN† and PSM† |
| `pomcpow.py`, `pomcpow_spec.py` | the POMCPOW planner teacher and its distillation / certification driver |
| `pipeline_bench.py` | the recurrent-teacher driver: distil, evaluate, certify (one run = one task, method, configuration, seed) |
| `bench_specs.py` | the benchmark registry: dynamics, observation model, reward and certificate hooks of each task |
| `heaven_hell.py`, `combo_corridor.py`, `evidence_corridor.py`, `thermostat.py`, `roomba2d.py`, `roomba_bumper.py`, `lightdark.py` | the environments (Gymnasium); each also trains its recurrent teacher (`--train`) |
| `teacher_eval.py` | teacher and uniform-policy reference returns and event rates (10,000 rollouts) |
| `run_certify_best.sh` | runs a configuration file over seeds and cell widths (wraps the two drivers) |
| `make_case_tables.py`, `make_granularity.py`, `make_prob_tables.py`, `make_bh_select.py`, `make_gap_table.py` | regenerate the tables and figures from the logs |
| `exhibit_data.py`, `exhibit_tables.py`, `psm_select.py`, `latex_style.py` | log parsing and table formatting used by the scripts above |
| `configs/` | the configuration of every run (`task method configuration`), selected on seeds 0–2 |
| `logs/` | the logs of every run the paper reports (seeds 3–12, and seeds 0–2 for Table 15) |
| `rppo_*_s0.zip` | the ten recurrent teachers that were distilled |

Names used in configuration files and log names:

| Name | Meaning |
|---|---|
| `tmaze` | Corridor, k = 1 (the T-maze; environment `heaven_hell.py`) |
| `combo_k2`, `combo_k3`, `combo_k4` | Corridor, k = 2, 3, 4 (the combination corridor) |
| `evidence`, `evidence_b0.15`, `evidence_b0.08` | Evidence at signal-to-noise 1.5, 0.75, 0.4 (β = 0.30, 0.15, 0.08) |
| `thermostat`, `roomba_bumper`, `lightdark` | Thermostat, Roomba, Light-Dark |
| `qrcD` | QRC, with its four aggregation rounds |
| `qbnD` | QBN† |
| `smD`, `smxD` | PSM† with its original / unrestricted grammar (selected per task; `logs/psm_grammar*.tsv`) |
| `b<B_h>`, `k<K>` | bottleneck width, number of modes |
| `cw<width>`, `s<seed>` | cell width of the abstraction, seed |

## Setup

CPU only. The experiments ran with Python 3.12 on Linux (x86-64) and the package versions of `requirements.txt`;
the reporting scripts were also run with Python 3.14 on macOS.

```bash
python -m venv venv && source venv/bin/activate && pip install -r requirements.txt
```

### Docker

Alternatively, build an image with the same package versions (Python 3.12, CPU-only PyTorch):

```bash
docker build -t qrc-aamas2027 .
docker run --rm -v "$PWD/exhibits:/app/exhibits" qrc-aamas2027      # regenerates every table and figure into ./exhibits
docker run --rm -it qrc-aamas2027 bash                              # a shell for the commands of Section 2
```

To keep the logs of runs started in the container, mount a folder and point `OUT` at it, for example
`docker run --rm -it -v "$PWD/logs_new:/app/logs_new" qrc-aamas2027 bash` and `OUT=logs_new/v3`.

A prebuilt image is archived on Zenodo: [ZENODO-LINK](https://doi.org/10.5281/zenodo.20084734). Download `qrc-aamas2027.tar.gz` from that page, then load
and run it:

```bash
docker load -i qrc-aamas2027.tar.gz
mkdir -p exhibits && docker run --rm -v "$PWD/exhibits:/app/exhibits" qrc-aamas2027
```

The image contains the code, the logs and the teachers, so it needs no checkout of this repository.

## 1. Regenerate the tables and figures from the logs (minutes)

```bash
python make_case_tables.py && python make_granularity.py && python make_prob_tables.py && python make_bh_select.py && python make_gap_table.py
```

| Paper | Output | Logs read |
|---|---|---|
| Table 1 (returns, recurrent teacher) | `exhibits/case_studies/tab_cs_rnn_long.tex` | `v3`, `v3_ub`, `v3_big`, `v3_big_ub`, `variants`, `variants_ub`, `rnn_var*`, `teacher_eval` |
| Table 2 (action error, recurrent teacher) | `exhibits/case_studies/tab_cs_rnn_long_err.tex` | as Table 1 |
| Table 3 (probabilistic certificates, recurrent teacher) | `exhibits/prob/tab_prob_rnn.tex` | `v3_big_ub`, `v3_big_mc`, `teacher_eval` |
| Figure 2, Tables 8–10 (cell width, recurrent teacher) | `exhibits/granularity/rnn_{tmaze,evidence,thermostat}_{qrcD,psmD,qbnD}.pdf`, `rnn_legend_generic.pdf`, `fig_gran_rnn_bymethod.tex`, `tab_gran_rnn{,_roomba,_lightdark}.tex` | `v3`, `v3_ub`, `rnn_big_sweep`, `teacher_eval` |
| Table 4 (size and time, recurrent teacher) | `exhibits/case_studies/tab_cs_rnn_long_cost.tex` | as Table 1 |
| Tables 5, 6, 7 (returns, action error, size and time; planner teacher) | `exhibits/case_studies/tab_cs_pw_long{,_err,_cost}.tex` | `v3_pw`, `pw_base`, `pw_var`, `teacher_eval` (uniform policy) |
| Figure 3, Tables 11–13 (cell width, planner teacher) | `exhibits/granularity/pw_{tmaze,evidence,thermostat}_{qrcD,psmD}.pdf`, `pw_legend_generic.pdf`, `fig_gran_pw_bymethod.tex`, `tab_gran_pw{,_roomba,_lightdark}.tex` | `v3_pw`, `pw_base`, `teacher_eval` |
| Table 14 (probabilistic certificates, planner teacher) | `exhibits/prob/tab_prob_pw.tex` | `pw_base`, `teacher_eval` |
| Table 15 (selection of B_h) | `exhibits/supp/tab_bh_select.tex` | `ablate_bh_s012`, `v3` |
| Table 16 (bounds on the return lost against the teacher) | `exhibits/supp/tab_gap_rnn.tex` | as Table 1 |

The scripts also write a few alternative layouts of the same numbers (for example `tab_cs_rnn.tex`); the paper uses
the files listed above. Captions and row labels are generated and differ in wording from the paper.

Measured returns V_sim are discounted returns over rollouts long enough for the discounted tail to be negligible
(200 steps at discount 0.95, 400 on the combination corridor at 0.97), and the simulated event rates P_sim count
the event within 200 steps. Teacher and uniform-policy references come from `teacher_eval.py`.

Every log is plain text. A run ends with a `RESULT,...` line (task, method, parameter, |Q|, teacher, uniform,
measured return V_sim ± sd, V_low, ..., distillation and verification seconds); `VERIFY_UB` carries V_up,
`REACH_INFO` / `REACH_UB` the probability bounds, `REACH_MC` the simulated event rates and `PHAT` the action error.
Runs that distil once and verify at several cell widths write one log per width (`..._cw<width>_s<seed>.log`)
plus the distillation log (`..._distill_s<seed>.log`).

## 2. Re-run the experiments (cluster scale)

Every run below is `run_certify_best.sh` on one configuration file; it runs each configuration on each seed of
`SSEEDS` (one CPU core per run, `JOBS` in parallel, `PERRUN` seconds wall-clock cap) and writes to `OUT`.
Distillation and certification are deterministic given the seed on one machine (the uniform-policy baseline printed
by each run is not seeded; the tables use `teacher_eval.py` instead). Across platforms, network training differs in
the last floating-point digits, so a re-run of QRC or QBN† can give a slightly different controller than the shipped
log (on Thermostat, seed 3: 32 instead of 36 memory states, V_low 19.13 instead of 19.18 at cell width 0.01); PSM†
re-runs reproduced the shipped log exactly. Wall-clock times per run are in Tables 4 and 7; the
longest (combination corridor k = 4, QBN†, cell width 0.005) take up to 10 h.

```bash
export SSEEDS="3 4 5 6 7 8 9 10 11 12"
W9="0.64 0.32 0.16 0.08 0.04 0.02 0.01 0.005 0.0025"
```

### Recurrent teacher (`ORACLE=nn`)

```bash
# T-maze, Evidence, Thermostat: lower bounds and action error at every cell width; then upper bounds
ORACLE=nn DISTILL_ONCE=1 CONFIGFILE=configs/v3.tsv OUT=logs/v3 CWS="$W9" REACH=1 EXTRA="--phat-eta 0.25 --phat-n 100" PERRUN=43200 JOBS=50 ./run_certify_best.sh
ORACLE=nn DISTILL_ONCE=1 CONFIGFILE=configs/v3_ub.tsv OUT=logs/v3_ub CWS="$W9" EXTRA="--upper" PERRUN=43200 JOBS=50 ./run_certify_best.sh

# Roomba and Light-Dark at the main grid: lower bounds, upper bounds and probability certificates, simulated rates
ORACLE=nn ENVS=roomba_bumper CONFIGFILE=configs/v3_big.tsv OUT=logs/v3_big CWS=0.05 REACH=1 EXTRA="--phat-eta 0.25 --phat-n 100" JOBS=30 ./run_certify_best.sh
ORACLE=nn ENVS=lightdark CONFIGFILE=configs/v3_big.tsv OUT=logs/v3_big CWS=0.05,0.15 REACH=1 EXTRA="--goal-radii 0.5,1,1.5,2,3 --phat-eta 0.25 --phat-n 100" PERRUN=43200 JOBS=30 ./run_certify_best.sh
ORACLE=nn ENVS=roomba_bumper CONFIGFILE=configs/v3_big_ub.tsv OUT=logs/v3_big_ub CWS=0.05 EXTRA="--upper --reach" JOBS=30 ./run_certify_best.sh
ORACLE=nn ENVS=lightdark CONFIGFILE=configs/v3_big_ub.tsv OUT=logs/v3_big_ub CWS=0.05,0.15 EXTRA="--upper --reach --goal-radii 0.5,1.0,1.5,2.0" PERRUN=43200 JOBS=30 ./run_certify_best.sh
ORACLE=nn CONFIGFILE=configs/v3_big_mc.tsv OUT=logs/v3_big_mc NOVERIFY=1 EXTRA="--reach-mc" JOBS=30 ./run_certify_best.sh

# Roomba and Light-Dark at every cell width (Tables 9, 10)
ORACLE=nn ENVS=roomba_bumper DISTILL_ONCE=1 CONFIGFILE=configs/rnn_big_sweep.tsv OUT=logs/rnn_big_sweep CWS="0.1 0.05 0.025" REACH=1 EXTRA="--upper --phat-eta 0.25 --reach-mc" PERRUN=86400 JOBS=30 ./run_certify_best.sh
ORACLE=nn ENVS=lightdark DISTILL_ONCE=1 CONFIGFILE=configs/rnn_big_sweep.tsv OUT=logs/rnn_big_sweep CWS="0.1,0.3 0.05,0.15" REACH=1 EXTRA="--upper --phat-eta 0.25 --reach-mc --goal-radii 0.5,1.0,1.5,2.0" PERRUN=86400 JOBS=30 ./run_certify_best.sh

# Combination corridor and Evidence variants (v = combo_k2, combo_k3, combo_k4, evidence_b0.15, evidence_b0.08):
#   export COMBO_BITS=<k> (combo_k<k>) or EV_BETA=<beta> (evidence_b<beta>) first
ORACLE=nn CONFIGFILE=configs/variants__$v.tsv OUT=logs/variants/$v/cert CWS=0.005 SM_TIMEOUT=3600 PERRUN=14400 JOBS=30 ./run_certify_best.sh
ORACLE=nn CONFIGFILE=configs/variants_ub__$v.tsv OUT=logs/variants_ub/$v CWS=0.005 EXTRA="--upper" PERRUN=43200 JOBS=30 ./run_certify_best.sh
ORACLE=nn DISTILL_ONCE=1 CONFIGFILE=configs/rnn_var__$v.tsv OUT=logs/rnn_var/$v CWS="0.64 0.32 0.16 0.08 0.04 0.02 0.01 0.0025" EXTRA="--upper --phat-eta 0.25" PERRUN=86400 JOBS=30 ./run_certify_best.sh
ORACLE=nn DISTILL_ONCE=1 CONFIGFILE=configs/rnn_var_ub__$v.tsv OUT=logs/rnn_var_ub/$v CWS="$W9" EXTRA="--upper --phat-eta 0.25" PERRUN=86400 JOBS=30 ./run_certify_best.sh   # Combo only
ORACLE=nn CONFIGFILE=configs/rnn_var_ub005__$v.tsv OUT=logs/rnn_var_ub005/$v CWS=0.005 EXTRA="--upper" PERRUN=86400 JOBS=30 ./run_certify_best.sh   # Combo only

# Table 15: QRC at B_h = 1..8 on the selection seeds
SSEEDS="0 1 2" ORACLE=nn CONFIGFILE=configs/ablate_bh_s012.tsv OUT=logs/ablate_bh_s012 CWS=0.005 EXTRA="--phat-eta 0.25" JOBS=50 ./run_certify_best.sh

# teacher and uniform-policy references (10,000 rollouts of 400 steps per task)
for t in tmaze combo_k2 combo_k3 combo_k4 evidence evidence_b0.15 evidence_b0.08 thermostat roomba_bumper lightdark; do
  python teacher_eval.py --task $t --n 10000 --H 400 > logs/teacher_eval/$t.log; done
```

### Planner teacher (`ORACLE=pomcpow`; 40 simulations per step, depth 20, 100 particles, planner seed 0)

The distiller receives 15 planner rollouts (60 with the recurrent teacher), since every planner step replans.

```bash
ORACLE=pomcpow CONFIGFILE=configs/v3_pw.tsv OUT=logs/v3_pw CWS="$W9" EXTRA="--phat-eta 0.25 --phat-n 100" JOBS=16 ./run_certify_best.sh
ORACLE=pomcpow ENVS="tmaze evidence" CONFIGFILE=configs/pw_base.tsv OUT=logs/pw_base CWS="$W9" EXTRA="--upper --phat-eta 0.25" PERRUN=86400 JOBS=40 ./run_certify_best.sh
ORACLE=pomcpow ENVS=thermostat CONFIGFILE=configs/pw_base.tsv OUT=logs/pw_base CWS="$W9" EXTRA="--upper --phat-eta 0.25 --also-reach" PERRUN=86400 JOBS=20 ./run_certify_best.sh
ORACLE=pomcpow ENVS=roomba_bumper CONFIGFILE=configs/pw_base.tsv OUT=logs/pw_base CWS="0.1 0.05 0.025" EXTRA="--upper --phat-eta 0.25 --also-reach --reach-mc" PERRUN=86400 JOBS=20 ./run_certify_best.sh
ORACLE=pomcpow ENVS=lightdark CONFIGFILE=configs/pw_base.tsv OUT=logs/pw_base CWS="0.1,0.3 0.05,0.15" EXTRA="--upper --phat-eta 0.25 --also-reach --reach-mc --goal-radii 0.5,1.0,1.5,2.0" PERRUN=86400 JOBS=20 ./run_certify_best.sh
# variants (export COMBO_BITS / EV_BETA as above)
ORACLE=pomcpow CONFIGFILE=configs/pw_var__$v.tsv OUT=logs/pw_var/$v/cert CWS="$W9" EXTRA="--upper --phat-eta 0.25" PERRUN=86400 JOBS=40 ./run_certify_best.sh
```

### Configuration selection and teachers

Configurations were selected by mean return on student seeds 0–2 and are fixed in `configs/`; the held-out seeds
3–12 are never used for selection. QRC and QBN†: bottleneck width B_h ∈ {2,…,7} (Table 15 shows the criterion for
QRC). PSM†: the number of modes K ∈ {2, 4, 8, 16} (up to 64 on the combination corridor) and the grammar (original
`smD` or unrestricted `smxD`).

The teachers are included. To retrain one (RecurrentPPO, single-layer LSTM with 64 units, teacher seed 0; the step counts are those stored in the included teachers):

```bash
python heaven_hell.py --train --seed 0 --timesteps 1000000 --model rppo_heaven_hell_L10_s0
COMBO_BITS=2 python combo_corridor.py --train --seed 0 --timesteps 600000     # -> rppo_combo_corridor_k2_s0
COMBO_BITS=3 python combo_corridor.py --train --seed 0 --timesteps 1200000    # -> rppo_combo_corridor_k3_s0
COMBO_BITS=4 python combo_corridor.py --train --seed 0 --timesteps 2000000    # -> rppo_combo_corridor_k4_s0
python evidence_corridor.py --train --seed 0 --timesteps 1000000              # -> rppo_evidence_corridor_s0
EV_BETA=0.15 python evidence_corridor.py --train --seed 0 --timesteps 600000  # -> rppo_evidence_corridor_beta0p15_s0
EV_BETA=0.08 python evidence_corridor.py --train --seed 0 --timesteps 600000  # -> rppo_evidence_corridor_beta0p08_s0
python thermostat.py --train --seed 0 --timesteps 400000 --model rppo_thermostat_s0
python roomba2d.py --train --seed 0 --timesteps 600000 --model rppo_roomba2d_bumper_s0
python lightdark.py --train --seed 0 --timesteps 400000 --model rppo_lightdark_s0
```

<!-- ## Citation

```bibtex
@inproceedings{chakraborty2027blackbox,
  title     = {Black-Box Distillation of {POMDP} Controllers into Certified Symbolic Policies},
  author    = {Chakraborty, Debraj and Wagner, Dominik and Witzman, Leon and Ong, Luke},
  booktitle = {Proceedings of the 26th International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2027)},
  address   = {Hanoi, Vietnam},
  publisher = {IFAAMAS},
  year      = {2027}
}
``` -->

## Use of AI tools

An AI coding assistant was used to help write, debug and clean-up the code in this repository. The authors are
responsible for the code and for the reported results.


