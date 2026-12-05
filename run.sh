#!/usr/bin/env bash
# Reproduce every number and figure of the paper: progress display, no sleep, and resume after an error.
#   bash /path/to/risk-based-authentication-friction-control/run.sh            run, skipping steps already finished
#   bash /path/to/risk-based-authentication-friction-control/run.sh --from 8   start at step 8 (earlier steps are taken as done)
#   bash /path/to/risk-based-authentication-friction-control/run.sh --fresh    redo everything
# A finished step is skipped on the next run. A step is redone automatically if its script was changed since it
# finished, and then every later step is redone too. Log: work/run.log
set -Eeuo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
if [ -z "${RUN_AWAKE:-}" ] && command -v caffeinate >/dev/null 2>&1; then
  export RUN_AWAKE=1; exec caffeinate -dims bash "$ROOT/run.sh" "$@"
fi
mkdir -p "$ROOT/work/.done" "$ROOT/results"
LOG="$ROOT/work/run.log"
exec > >(tee -a "$LOG") 2>&1
echo; echo "######## run started $(date '+%Y-%m-%d %H:%M:%S')  args: ${*:-none} ########"
FROM=0
case "${1:-}" in
  --fresh) rm -f "$ROOT"/work/.done/* 2>/dev/null || true; FROM=1 ;;
  --from)  FROM="${2:?give a step number, e.g. --from 8}" ;;
  "") ;;
  *) echo "unknown option $1"; exit 2 ;;
esac
TOTAL=15; N=0; NAME="start"; REDO_REST=0
sig(){ if [ $# -eq 0 ]; then echo none; else cat "$@" | shasum | cut -d' ' -f1; fi; }
trap 'echo; echo "!!!! FAILED at step $N/$TOTAL: $NAME  (after $((SECONDS/60)) min). Nothing after this step ran."; echo "!!!! The error is in the lines above. Full log: $LOG"; echo "!!!! After the fix, run the same command again: finished steps are skipped."' ERR
# step "name" "usual time" function [files whose change forces a redo]
step(){
  N=$((N+1)); NAME="$1"; local eta="$2" fn="$3"; shift 3
  local mark="$ROOT/work/.done/step_$N" s; s="$(cd "$ROOT" && sig "$@")"
  if [ "$FROM" -gt 1 ] && [ "$N" -lt "$FROM" ]; then echo "$s" > "$mark"; echo "---- [step $N/$TOTAL] $NAME: skipped (--from $FROM)"; return 0; fi
  if [ "$FROM" -gt 0 ] && [ "$N" -ge "$FROM" ]; then REDO_REST=1; fi
  if [ "$REDO_REST" -eq 0 ] && [ -f "$mark" ] && [ "$(cat "$mark")" = "$s" ]; then
    echo "---- [step $N/$TOTAL] $NAME: already done, skipped"; return 0
  fi
  REDO_REST=1
  echo; echo "==== [step $N/$TOTAL] $NAME   ($(date '+%H:%M:%S'), $((SECONDS/60)) min so far; usually takes $eta) ===="
  ( trap - ERR; cd "$ROOT" && "$fn" )
  echo "$s" > "$mark"; echo "---- step $N/$TOTAL done ($(date '+%H:%M:%S'))"
}
[ -n "${RUN_AWAKE:-}" ] && echo "Sleep is blocked while this runs (caffeinate)." || echo "caffeinate not found: keep the laptop awake yourself."
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate

s1(){ pip install -q -r requirements.txt
      python -c "import numpy,scipy,pandas,pyarrow,sklearn,lightgbm,torch,numba,matplotlib; print('packages ok')"; }
s2(){ if [ -f data/derived/sub.parquet ] || [ -f work/sub.parquet ]; then SKIP_LOGIN=1 bash data/download.sh; else bash data/download.sh; fi; [ -f data/second/creditcard.csv ] || { echo "data/second/creditcard.csv is missing"; false; }; }
s3(){ cd work; if [ -f sub.parquet ]; then echo "sub.parquet already here"; elif [ -f ../data/derived/sub.parquet ]; then cp ../data/derived/sub.parquet sub.parquet; echo "sub.parquet taken from data/derived"; else python ../src/extract_rba.py ../data/rba/rba-dataset.zip sub.parquet; fi; }
s4(){ cd work; rm -rf parts scores.npz; python ../src/feats.py; }
s5(){ cd work; python -W ignore ../src/train.py; }
s6(){ cd work; python -W ignore ../src/evalc.py > evalc.log; tail -n 3 evalc.log; }
s7(){ cd work; python -W ignore ../src/poison.py poison.json; }
s8(){ cd work; python ../src/theory_checks.py theory.json; }
s9(){ cd work; python ../src/experiments.py experiments.json; }
s10(){ cd work; python ../src/robustness.py robust.json; }
s11(){ python -W ignore src/card.py data/second/creditcard.csv work/card.json; }
s12(){ cd work; python ../src/realism.py realism.json; }
s13(){ cd work; python ../src/burnin.py burnin.json; }
s14(){ cd work; python ../src/make_figures.py figs; }
s15(){ python src/compare.py; }

step "Python environment and packages" "1-3 min" s1 requirements.txt
step "Public data sets (downloaded only if missing)" "seconds, or 5-20 min for a first download" s2 data/download.sh
step "User sample of the login data" "seconds if work/sub.parquet exists, else about 10 min" s3 src/extract_rba.py
step "Features (with realistic poison rows) and simulated attackers" "1-2 min" s4 src/feats.py
step "Train the five scorers, three seeds (one line per epoch; resumes if interrupted)" "8-15 min" s5 src/train.py
step "AUC and calibration tables" "under 1 min" s6 src/evalc.py
step "Poisoning experiments: inflation, cost curve, mirror, sustained, cap" "10-20 min" s7 src/poison.py src/ctrl.py
step "Identity, delay, contamination, Eq. (3) and cost-law checks" "about 2 min" s8 src/theory_checks.py src/poison.py src/ctrl.py
step "Rule comparison and users" "3-6 min" s9 src/experiments.py
step "Robustness: all seeds, 20 attack times, BAS settings (one line per scorer)" "5-8 min" s10 src/robustness.py src/experiments.py
step "Card-transaction data: rules, attack, BAS" "3-5 min" s11 src/card.py
step "Real versus simulated attackers" "under 1 min" s12 src/realism.py
step "Cold-start check (rebuilds features twice)" "5-10 min" s13 src/burnin.py src/feats.py
step "Figures 1-4" "1-2 min" s14 src/make_figures.py src/experiments.py src/poison.py
REDO_REST=1
step "Compare this run with the committed results" "seconds" s15 src/compare.py

trap - ERR
echo; echo "==== FINISHED all $TOTAL steps in $((SECONDS/60)) min ($(date '+%H:%M:%S')). Read the RESULT line just above. ===="
echo "If it says MATCH, your machine reproduced the results in results/ and the figures in figures/."
echo "To adopt this run as the reference:  cp work/{experiments,theory,results,robust,card,poison,realism,burnin}.json results/ && cp work/figs/*.png figures/"
