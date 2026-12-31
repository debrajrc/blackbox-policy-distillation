#!/usr/bin/env bash
# run_certify_best.sh — distil and certify the configurations of one configuration file.
# For every "task method configuration" line of CONFIGFILE and every seed of SSEEDS it runs the driver
# (pipeline_bench.py for the recurrent teacher, pomcpow_spec.py for the planner) and verifies the controller
# at each cell width of CWS.  The RESULT line of each log carries the distillation and verification times.
#
#   ORACLE=nn CONFIGFILE=configs/v3.tsv OUT=logs/v3 CWS="0.01 0.005" SSEEDS="3 4" JOBS=8 ./run_certify_best.sh
#   ENVS="thermostat" METHODS="qrcD" ...        # only some tasks / methods of the file
# Output: $OUT/<task>_<method>_<cfg>_cw<width>_s<seed>.log   (README.md lists the reported runs)
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NO_SMA_PRINT=1 CUDA_VISIBLE_DEVICES=""
PY="${PY:-}"; [ -n "$PY" ] || { [ -x venv/bin/python ] && PY="venv/bin/python -u" || PY="python3 -u"; }
TO="$(command -v timeout || command -v gtimeout)"
JOBS="${JOBS:-8}"; PERRUN="${PERRUN:-28800}"          # 8h/run (fine big-domain grids are the long pole)
ORACLE="${ORACLE:-nn}"                                # nn | pomcpow
OUT="${OUT:-logs/certify_best}"; mkdir -p "$OUT"
# NOVERIFY=1: distil and roll out only, no verification
NOVERIFY="${NOVERIFY:-}"; NV=""; [ -n "$NOVERIFY" ] && NV="--no-verify"
REACH="${REACH:-}"; [ -n "$REACH" ] && NV="$NV --reach"
EXTRA="${EXTRA:-}"; [ -n "$EXTRA" ] && NV="$NV $EXTRA"   # REACH=1: also the reach-avoid certificate; EXTRA="...": extra driver flags
SSEEDS="${SSEEDS:-0}"                                 # seeds to run
TSEED="${TSEED:-0}"; PSEED="${PSEED:-0}"
# hyperparameters of the reported runs
EPOCHS="${EPOCHS:-400}"; DAGGER="${DAGGER:-4}"
EVAL_EPISODES="${EVAL_EPISODES:-200}"      # rollouts for teacher/uniform/student return (inf-horizon,
                                           # horizon auto from gamma)
AMAP="${AMAP:-linear}"
SIMS="${SIMS:-40}"; PARTICLES="${PARTICLES:-100}"; DEPTH="${DEPTH:-20}"   # planner: simulations per step, particles, depth
if [ "$ORACLE" = pomcpow ]; then CLUSTER_EPS="${CLUSTER_EPS:-15}"      # teacher rollouts given to the distiller
else CLUSTER_EPS="${CLUSTER_EPS:-60}"; fi
ENVS_FILTER="${ENVS:-}"; METHODS_FILTER="${METHODS:-}"

# granularity sweep per env (override for ALL envs with CWS="..."). Big domains are anisotropic
# (comma = per-dim); small 1-D/2-D envs default to cw 0.01 with a x2 bracket around it.
cw_for() {
  [ -n "${CWS:-}" ] && { echo "$CWS"; return; }
  case "$1" in
    roomba_bumper) echo "0.1 0.05 0.025" ;;
    lightdark)     echo "0.1,0.3 0.05,0.15" ;;
    *)             echo "0.02 0.01 0.005" ;;
  esac
}

# distiller flags of a (method, configuration): qrcD = QRC, qbnD = QBN†, smD / smxD = PSM† with its original /
# unrestricted grammar; all with the aggregation rounds
flags_for() {
  local method=$1 n; n="$(echo "$2" | tr -dc '0-9')"
  case "$method" in
    qrcD)  echo "--distiller qrc --qbn-bits $n --qbn-epochs $EPOCHS --dagger-rounds $DAGGER" ;;
    qbnD)  echo "--distiller qbn --qbn-bits $n --qbn-epochs $EPOCHS --dagger-rounds $DAGGER" ;;   # QBN + QRC's CE rounds
    smD)   echo "--distiller statemachine --K $n --dagger-rounds $DAGGER ${SM_TIMEOUT:+--distill-timeout $SM_TIMEOUT}" ;;   # PSM + CE rounds
    smxD)  echo "--distiller statemachine --K $n --sm-grammar affine --sm-max-tests ${SMX_TESTS:-64} --dagger-rounds $DAGGER ${SM_TIMEOUT:+--distill-timeout $SM_TIMEOUT}" ;;
  esac
}

# CONFIGFILE: the "task method configuration" lines to run
[ -n "${CONFIGFILE:-}" ] || { echo "set CONFIGFILE=configs/<run>.tsv"; exit 1; }
  BEST="$(awk 'NF>=3 && $1!~/^#/{print $1, $2, $3}' "$CONFIGFILE")"
[ -n "$BEST" ] || { echo "!! no configs parsed"; exit 1; }
_throttle() { while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 2; done ; }

while read -r env method cfg; do
  [ -z "$env" ] && continue
  [ -n "$ENVS_FILTER" ]    && ! echo " $ENVS_FILTER "    | grep -q " $env "    && continue
  [ -n "$METHODS_FILTER" ] && ! echo " $METHODS_FILTER " | grep -q " $method " && continue
  M=""
  if [ "$ORACLE" = nn ]; then
    BASE="$($PY -c "from bench_specs import SPECS; print(SPECS['$env'][2])" 2>/dev/null)"
    for cand in "${BASE}_s${TSEED}" "${BASE}"; do
      [ -n "$cand" ] && [ -f "${cand}.zip" ] && { M="$cand"; break; }
    done
    [ -z "$M" ] && { echo "!! skip $env $method: no teacher (${BASE}_s${TSEED}.zip)"; continue; }
  fi
  DA="$(flags_for "$method" "$cfg")"
  # cell width(s) to run: GRIDFILE (lines "task method cfg width") overrides CWS
  if [ -n "${GRIDFILE:-}" ] && [ -f "$GRIDFILE" ]; then
    CWS_RUN="$(awk -v e="$env" -v m="$method" '$1==e && $2==m {print $4}' "$GRIDFILE")"
    [ -z "$CWS_RUN" ] && CWS_RUN="$(cw_for "$env")"      # fallback if this (env,method) not in file
  else
    CWS_RUN="$(cw_for "$env")"
  fi
  [ -n "$NOVERIFY" ] && CWS_RUN="$(echo $CWS_RUN | awk '{print $1}')"   # returns are grid-independent
  if [ "$ORACLE" = pomcpow ] && [ -z "$NOVERIFY" ]; then
    # DISTILL-ONCE-VERIFY-MANY: planner distillation is grid-independent and expensive (every
    # query REPLANS), so distil ONCE per (env,method,cfg,seed) and verify every grid in
    # one process.  pomcpow_spec writes the per-width logs itself.
    CWS_JOINED="$(echo $CWS_RUN | tr ' ' ';')"
    for ss in $SSEEDS; do
      log="$OUT/${env}_${method}_${cfg}_distill_s${ss}.log"
      if [ -n "${SKIP_DONE:-}" ] && [ -f "$log" ] && grep -q '^RESULT' "$log"; then continue; fi
      echo "== certify $env $method $cfg  cws=[$CWS_RUN]  s=$ss  (distill-once) =="
      ( $TO "$PERRUN" $PY pomcpow_spec.py --env "$env" --distill --action-map "$AMAP" \
          --sims "$SIMS" --depth "$DEPTH" --particles "$PARTICLES" --cluster-episodes "$CLUSTER_EPS" \
          --planner-seed "$PSEED" --seed "$ss" \
          --cell-widths "$CWS_JOINED" --out-dir "$OUT" --out-tag "${env}_${method}_${cfg}" $DA ${EXTRA:-} \
          > "$log" 2>&1 ) &
      _throttle
    done
  elif [ -n "${DISTILL_ONCE:-}" ] && [ "$ORACLE" != pomcpow ] && [ -z "$NOVERIFY" ]; then
    # DISTILL_ONCE=1 (NN teacher): distil once per seed, verify every grid of CWS in one process;
    # pipeline_bench writes the usual per-grid logs <env>_<method>_<cfg>_cw<grid>_s<seed>.log itself
    for ss in $SSEEDS; do
      log="$OUT/${env}_${method}_${cfg}_distill_s${ss}.log"
      if [ -n "${SKIP_DONE:-}" ] && [ -f "$log" ] && grep -q '^RESULT' "$log"; then continue; fi
      echo "== certify $env $method $cfg  cws=[$CWS_RUN]  s=$ss  (distill-once) =="
      ( $TO "$PERRUN" $PY pipeline_bench.py --env "$env" --model "$M" --action-map "$AMAP" \
          --seed "$ss" --cluster-episodes "$CLUSTER_EPS" --eval-episodes "$EVAL_EPISODES" $NV \
          --cell-widths $CWS_RUN --out-dir "$OUT" --out-tag "${env}_${method}_${cfg}" $DA > "$log" 2>&1 ) &
      _throttle
    done
  else
    for cw in $CWS_RUN; do
      for ss in $SSEEDS; do
        log="$OUT/${env}_${method}_${cfg}_cw${cw}_s${ss}.log"
        # SKIP_DONE=1: resume — keep runs that already finished (their log has a RESULT line)
        if [ -n "${SKIP_DONE:-}" ] && [ -f "$log" ] && grep -q '^RESULT' "$log"; then continue; fi
        echo "== certify $env $method $cfg  cw=$cw  s=$ss =="
        if [ "$ORACLE" = pomcpow ]; then
          ( $TO "$PERRUN" $PY pomcpow_spec.py --env "$env" --distill --action-map "$AMAP" \
              --sims "$SIMS" --depth "$DEPTH" --particles "$PARTICLES" --cluster-episodes "$CLUSTER_EPS" \
              --planner-seed "$PSEED" --seed "$ss" $NV \
              --cell-width "$cw" $DA > "$log" 2>&1 ) &
        else
          ( $TO "$PERRUN" $PY pipeline_bench.py --env "$env" --model "$M" --action-map "$AMAP" \
              --seed "$ss" --cluster-episodes "$CLUSTER_EPS" --eval-episodes "$EVAL_EPISODES" $NV \
              --cell-width "$cw" $DA > "$log" 2>&1 ) &
        fi
        _throttle
      done
    done
  fi
done <<< "$BEST"
wait
echo "=== done -> logs in $OUT/ ==="
