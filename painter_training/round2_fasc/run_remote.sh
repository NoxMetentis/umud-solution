#!/usr/bin/env bash
# run_remote.sh (brief 05a): the WHOLE segmentation job on a fresh Linux GPU box (also usable as a Kaggle GPU kernel payload).
# Contract: env OUT_DIR (required), MAX_MINUTES (default 150). Kaggle token: env KAGGLE_API_TOKEN, else the file
# $KAGGLE_TOKEN_FILE (default /root/.kaggle/access_token). Never echoes the token. No `set -x` anywhere.
# Writes: OUT_DIR/STATE (download|clean|train_apo|train_fasc|infer|DONE|FAILED), OUT_DIR/FAILED_STAGE on failure, OUT_DIR/job.log,
# on success OUT_DIR/result.tar (maps/, maps_val/, weights/, logs/, results.csv, SHA256SUMS.txt), OUT_DIR/SHA256SUMS.txt, OUT_DIR/DONE.
: "${OUT_DIR:?OUT_DIR is required}"
mkdir -p "$OUT_DIR"
exec > >(tee -a "$OUT_DIR/job.log") 2>&1
echo "BOOT $(date -u +%Y-%m-%dT%H:%M:%SZ) run_remote.sh"
START=$(date +%s)
set +x
set -u

SEG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${MODE:-round1}"  # round1 = brief 05a behaviour (default, unchanged); round2 = brief 06b fascicle variants
case "$MODE" in round1|round2) ;; *) echo "FAILED unknown MODE=$MODE"; echo "FAILED" > "$OUT_DIR/STATE"; echo "download" > "$OUT_DIR/FAILED_STAGE"; exit 1;; esac
MAX_MINUTES="${MAX_MINUTES:-150}"
PYTHON="${PYTHON:-python3}"
COMP="${KAGGLE_COMP:-umud-challenge-muscle-architecture-in-ultrasound-data}"
WORK="${WORK_DIR:-$OUT_DIR/work}"
DATA_DIR="${DATA_DIR:-$WORK/data}"
DL_DIR="$WORK/download"
CLEAN_DIR="$WORK/clean"
SIZE="${SIZE:-768}"
APO_ENCODER="${APO_ENCODER:-tu-convnext_small}"
FASC_ENCODER="${FASC_ENCODER:-tu-convnext_small}"
APO_EPOCHS="${APO_EPOCHS:-40}"
FASC_EPOCHS="${FASC_EPOCHS:-30}"
BS="${BS:-8}"
WEIGHTS="${WEIGHTS:-imagenet}"
CLEAN_LIMIT="${CLEAN_LIMIT:-0}"
TEST_LIMIT="${TEST_LIMIT:-0}"
N_VAL="${N_VAL:-20}"
HB_INTERVAL="${HB_INTERVAL:-30}"
INSTALL_DEPS="${INSTALL_DEPS:-1}"
INCLUDE_WEIGHTS="${INCLUDE_WEIGHTS:-1}"
INFER_RESERVE_MIN="${INFER_RESERVE_MIN:-8}"
DL_MIN_MBPS="${DL_MIN_MBPS:-5}"
DL_GATE_SECS="${DL_GATE_SECS:-300}"
DL_DEADLINE_SECS="${DL_DEADLINE_SECS:-1200}"
DL_POLL="${DL_POLL:-5}"
TOKEN_FILE="${KAGGLE_TOKEN_FILE:-/root/.kaggle/access_token}"
STAGE="download"
CHILD=""
HB_PID=""
export PYTHONUNBUFFERED=1

now_s() { echo $(( $(date +%s) - START )); }
set_state() { STAGE="$1"; echo "$1" > "$OUT_DIR/STATE"; echo "STATE $1 elapsed=$(now_s)s"; }

kill_tree() { # $1 = pid
  [ -n "${1:-}" ] || return 0
  pkill -TERM -P "$1" 2>/dev/null || true
  kill -TERM "$1" 2>/dev/null || true
}
hb_stop() { if [ -n "$HB_PID" ]; then kill_tree "$HB_PID"; HB_PID=""; fi; }
hb_start() { # $1 = stage label for the bash-side heartbeat
  hb_stop
  local st="$1"
  ( while true; do sleep "$HB_INTERVAL"; echo "HEARTBEAT stage=$st step=0/0 loss=nan dice=nan elapsed=$(now_s)s eta=?"; done ) &
  HB_PID=$!
}
fail() { # $1 = reason
  hb_stop
  kill_tree "$CHILD"
  echo "FAILED stage=$STAGE reason=$1 elapsed=$(now_s)s"
  echo "$STAGE" > "$OUT_DIR/FAILED_STAGE"
  echo "FAILED" > "$OUT_DIR/STATE"
  trap - EXIT
  exit 1
}
on_exit() {
  rc=$?
  hb_stop
  kill_tree "$CHILD"
  if [ "$(cat "$OUT_DIR/STATE" 2>/dev/null)" != "DONE" ] && [ "$(cat "$OUT_DIR/STATE" 2>/dev/null)" != "FAILED" ]; then
    echo "$STAGE" > "$OUT_DIR/FAILED_STAGE"
    echo "FAILED" > "$OUT_DIR/STATE"
    echo "FAILED stage=$STAGE reason=unexpected_exit rc=$rc"
  fi
}
trap on_exit EXIT
trap 'fail "signal"' TERM INT HUP

run_stage() { # $1 = state name, rest = command. Child runs in background so a signal reaches our trap at once.
  local st="$1"; shift
  set_state "$st"
  if [ "${FAIL_AT:-}" = "$st" ]; then set -- bash -c 'echo "injected failure for the smoke test"; exit 3'; fi
  "$@" &
  CHILD=$!
  wait "$CHILD"
  local rc=$?
  CHILD=""
  [ "$rc" -eq 0 ] || fail "command exited rc=$rc: $1"
}

echo "OUT_DIR=$OUT_DIR MAX_MINUTES=$MAX_MINUTES SIZE=$SIZE APO=$APO_ENCODER/$APO_EPOCHS FASC=$FASC_ENCODER/$FASC_EPOCHS BS=$BS WEIGHTS=$WEIGHTS"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "no nvidia-smi (CPU run)"
df -P "$OUT_DIR" | tail -1
set_state download
rm -f "$OUT_DIR/FAILED_STAGE" "$OUT_DIR/DONE"
mkdir -p "$WORK" "$DL_DIR" "$DATA_DIR"

# ---------------------------------------------------------------- dependencies (pip NOT quiet; torch comes from the image)
if [ "$INSTALL_DEPS" = "1" ]; then
  hb_start download
  echo "pip install -r requirements.txt (PEP 668: --break-system-packages first)"
  if ! "$PYTHON" -m pip install --break-system-packages -r "$SEG_DIR/requirements.txt"; then
    echo "retrying pip without --break-system-packages"
    "$PYTHON" -m pip install -r "$SEG_DIR/requirements.txt" || fail "pip install failed"
  fi
  hb_stop
fi

# ---------------------------------------------------------------- Kaggle token (never printed)
if [ -z "${KAGGLE_API_TOKEN:-}" ] && [ -f "$TOKEN_FILE" ]; then
  KAGGLE_API_TOKEN="$(tr -d '\r\n' < "$TOKEN_FILE")"
fi
[ -n "${KAGGLE_API_TOKEN:-}" ] || fail "no Kaggle token (env KAGGLE_API_TOKEN or $TOKEN_FILE)"
export KAGGLE_API_TOKEN
command -v kaggle >/dev/null 2>&1 || fail "kaggle CLI not found"

# ---------------------------------------------------------------- download (K3 guard: speed gate + total deadline)
echo "downloading competition $COMP (gate: >= ${DL_MIN_MBPS} MB/s average after ${DL_GATE_SECS}s, deadline ${DL_DEADLINE_SECS}s)"
kaggle competitions download -c "$COMP" -p "$DL_DIR" &
CHILD=$!
DL_T0=$(date +%s)
LAST_HB=0
while kill -0 "$CHILD" 2>/dev/null; do
  sleep "$DL_POLL"
  el=$(( $(date +%s) - DL_T0 ))
  bytes=$(du -sb "$DL_DIR" 2>/dev/null | cut -f1)
  bytes="${bytes:-0}"
  if [ $(( el - LAST_HB )) -ge "$HB_INTERVAL" ]; then
    LAST_HB=$el
    echo "HEARTBEAT stage=download step=$(( bytes / 1000000 ))/0 loss=nan dice=nan elapsed=$(now_s)s eta=?"
    echo "DOWNLOAD MB=$(( bytes / 1000000 )) avg_MBps=$(awk -v b="$bytes" -v e="$el" 'BEGIN{printf "%.2f", (e>0? b/e/1e6 : 0)}')"
  fi
  if [ "$el" -ge "$DL_GATE_SECS" ]; then
    slow=$(awk -v b="$bytes" -v e="$el" -v m="$DL_MIN_MBPS" 'BEGIN{print ((b/e/1e6) < m) ? 1 : 0}')
    if [ "$slow" = "1" ]; then
      kill_tree "$CHILD"
      fail "download too slow: ${bytes} bytes in ${el}s (< ${DL_MIN_MBPS} MB/s)"
    fi
  fi
  if [ "$el" -ge "$DL_DEADLINE_SECS" ]; then
    kill_tree "$CHILD"
    fail "download deadline ${DL_DEADLINE_SECS}s exceeded"
  fi
done
wait "$CHILD"
rc=$?
CHILD=""
[ "$rc" -eq 0 ] || fail "kaggle download rc=$rc"
echo "download finished: $(du -sb "$DL_DIR" | cut -f1) bytes in $(( $(date +%s) - DL_T0 ))s"

n_zip=0
hb_start download
for z in "$DL_DIR"/*.zip; do
  [ -f "$z" ] || continue
  n_zip=$((n_zip + 1))
  echo "extracting $z"
  "$PYTHON" -m zipfile -e "$z" "$DATA_DIR" || { hb_stop; fail "unzip failed for $z"; }
done
hb_stop
[ "$n_zip" -gt 0 ] || fail "no zip found in $DL_DIR"
TEST_DIR="$(find "$DATA_DIR" -type d -name test_set_v2 | head -1)"
[ -n "$TEST_DIR" ] || fail "test_set_v2 directory not found after extraction"
echo "data ready: $DATA_DIR test_dir=$TEST_DIR"

# ================================================================ MODE=round2 (brief 06b): fascicle-only, three stacked variants
# V1 = gauss target + BCE/0.2 Dice + dup-mean + EMA at SIZE1; V2 = V1 + SIZE2 + stem skip; V3 = V2 with V3_ENCODER.
# Every variant's train/infer is a SOFT stage: a failure or budget stop is recorded in VARIANTS.csv and the run continues; the
# pack ships every variant whose maps verified. FAILED only if no variant produced maps (or a hard stage failed).
if [ "$MODE" = "round2" ]; then
  SIZE1="${SIZE1:-768}"
  SIZE2="${SIZE2:-1024}"
  VARIANTS="${VARIANTS:-v1 v2 v3}"
  V1_ENCODER="${V1_ENCODER:-tu-convnext_small}"
  V2_ENCODER="${V2_ENCODER:-tu-convnext_small}"
  V3_ENCODER="${V3_ENCODER:-tu-efficientnetv2_rw_s}"
  V1_EPOCHS="${V1_EPOCHS:-$FASC_EPOCHS}"; V2_EPOCHS="${V2_EPOCHS:-$FASC_EPOCHS}"; V3_EPOCHS="${V3_EPOCHS:-$FASC_EPOCHS}"
  V1_BS="${V1_BS:-$BS}"; V2_BS="${V2_BS:-4}"; V3_BS="${V3_BS:-4}"  # audit 07 F1: bs 6 at 1024 needs ~1.42x round-1 memory; bs 4 = 0.94x
  V1_MIN="${V1_MIN:-40}"; V2_MIN="${V2_MIN:-70}"; V3_MIN="${V3_MIN:-70}"
  SIGMA="${SIGMA:-1.5}"; SIGMA2="${SIGMA2:-2.0}"  # audit 07 F5: V1 keeps SIGMA; V2/V3 (1024 px) use SIGMA2 (about equal physical line width)
  DICE_W="${DICE_W:-0.2}"; EMA="${EMA:-0.999}"; DUP_MODE="${DUP_MODE:-mean}"  # DUP_MODE=mean acts as a "dup-union" (audit 07 F4)
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  DUP_NOTE=""; [ "$DUP_MODE" = "mean" ] && DUP_NOTE=" (dup-union)"
  CLEAN1="$WORK/clean_s$SIZE1"
  CLEAN2="$WORK/clean_s$SIZE2"
  echo "ROUND2 variants=[$VARIANTS] SIZE1=$SIZE1 SIZE2=$SIZE2 enc=$V1_ENCODER/$V2_ENCODER/$V3_ENCODER epochs=$V1_EPOCHS/$V2_EPOCHS/$V3_EPOCHS bs=$V1_BS/$V2_BS/$V3_BS min=$V1_MIN/$V2_MIN/$V3_MIN sigma=$SIGMA/$SIGMA2/$SIGMA2 dice_w=$DICE_W ema=$EMA dup=$DUP_MODE$DUP_NOTE alloc=$PYTORCH_CUDA_ALLOC_CONF"
  echo "variant,encoder,size,stem_skip,budget_min,train_status,infer_status" > "$OUT_DIR/VARIANTS.csv"

  injected() { case ",${FAIL_AT:-}," in *",$1,"*) return 0;; esac; return 1; }
  soft_stage() { # $1 = state name, rest = command. Returns the rc; never ends the run.
    local st="$1"; shift
    set_state "$st"
    if injected "$st"; then set -- bash -c 'echo "injected failure for the smoke test"; exit 3'; fi
    "$@" &
    CHILD=$!
    wait "$CHILD"
    local rc=$?
    CHILD=""
    [ "$rc" -eq 0 ] || echo "SOFT_FAIL stage=$st rc=$rc (later variants continue; finished variants are still shipped)"
    return "$rc"
  }
  budget_left2() { awk -v mx="$MAX_MINUTES" -v el="$(now_s)" -v rs="$INFER_RESERVE_MIN" 'BEGIN{printf "%.2f", mx - el/60.0 - rs - 2}'; }

  if injected clean; then run_stage clean bash -c 'echo "injected failure for the smoke test"; exit 3'; fi
  run_stage clean "$PYTHON" -u "$SEG_DIR/clean.py" --data-root "$DATA_DIR" --out "$CLEAN1" --sets fasc --size "$SIZE1" \
    --dup-mode "$DUP_MODE" --limit "$CLEAN_LIMIT" --hb-interval "$HB_INTERVAL"
  HR_OK=1
  [ "$SIZE2" = "$SIZE1" ] && CLEAN2="$CLEAN1"
  OKV=""
  train_variant() { # $1 = state name, $2 = batch size, $3 = budget (min); reads the loop variables v enc cdir ep stem sig
    soft_stage "$1" "$PYTHON" -u "$SEG_DIR/train.py" --clean-dir "$cdir" --task fasc --encoder "$enc" --weights "$WEIGHTS" \
      --epochs "$ep" --bs "$2" --max-minutes "$3" --out "$OUT_DIR" --hb-interval "$HB_INTERVAL" --variant "$v" \
      --target gauss --sigma "$sig" --dice-w "$DICE_W" --ema "$EMA" $stem
  }
  pack_round2() { # ships every variant in $OKV; result.tar.tmp then mv -> never a half tar; never writes DONE (audit 07 F2)
    hb_start pack
    for c in "$CLEAN1" "$CLEAN2"; do
      [ -d "$c/fasc" ] || continue
      d="$OUT_DIR/logs/clean/fasc_$(basename "$c")"
      mkdir -p "$d"
      for f in stats.json index.csv dropped_duplicates.csv dup_mean.csv; do [ -f "$c/fasc/$f" ] && cp "$c/fasc/$f" "$d/$f"; done
    done
    if [ -d "$CLEAN1/overlays" ] && [ ! -d "$OUT_DIR/logs/clean/overlays" ]; then cp -r "$CLEAN1/overlays" "$OUT_DIR/logs/clean/overlays"; fi
    echo "variant,status,model,epochs,val_dice,train_s,infer_s" > "$OUT_DIR/results.csv"
    for v in $OKV; do tail -n +2 "$OUT_DIR/results_$v.csv" | sed "s/^/$v,ok,/" >> "$OUT_DIR/results.csv"; done
    cp "$OUT_DIR/job.log" "$OUT_DIR/logs/job_at_pack.log"
    if [ "${SMOKE_PLANT_TOKEN:-0}" = "1" ]; then echo "planted: $KAGGLE_API_TOKEN" >> "$OUT_DIR/logs/job_at_pack.log"; fi
    leak=$(grep -rIlF -- "$KAGGLE_API_TOKEN" "$OUT_DIR/logs" "$OUT_DIR/results.csv" "$OUT_DIR/VARIANTS.csv" "$OUT_DIR"/maps_*/MANIFEST.csv 2>/dev/null | wc -l)
    [ "$leak" -eq 0 ] || fail "secret scan: token found in $leak shipped file(s)"
    echo "SECRET_SCAN ok (0 files contain the token)"
    if [ -d "$OUT_DIR/weights" ]; then
      extra=$(find "$OUT_DIR/weights" -type f ! -path '*/weights/v*/fasc_best.pt' | wc -l)
      [ "$extra" -eq 0 ] || fail "unexpected files in weights/ ($extra)"
    fi
    PACK=(logs results.csv VARIANTS.csv)
    for v in $OKV; do PACK+=("maps_$v"); [ -d "$OUT_DIR/maps_val_$v" ] && PACK+=("maps_val_$v"); done
    if [ "$INCLUDE_WEIGHTS" = "1" ] && [ -d "$OUT_DIR/weights" ]; then PACK+=(weights); fi
    rm -f "$OUT_DIR/result.tar.tmp"
    (cd "$OUT_DIR" && find "${PACK[@]}" -type f -print0 | sort -z | xargs -0 sha256sum --text > SHA256SUMS.txt) || fail "sha256sum failed"
    (cd "$OUT_DIR" && tar -cf result.tar.tmp "${PACK[@]}" SHA256SUMS.txt) || fail "tar failed"
    for v in $OKV; do
      n_test=$(( $(wc -l < "$OUT_DIR/maps_$v/MANIFEST.csv") - 1 ))
      n_png=$(cd "$OUT_DIR" && tar -tf result.tar.tmp | grep -c "^maps_$v/.*_fasc\.png$")
      echo "PACK $v maps_png_in_tar=$n_png expected=$n_test"
      [ "$n_test" -gt 0 ] && [ "$n_png" -eq "$n_test" ] || fail "tar has $n_png $v map PNGs, expected $n_test"
    done
    mv -f "$OUT_DIR/result.tar.tmp" "$OUT_DIR/result.tar" || fail "mv result.tar failed"
    (cd "$OUT_DIR" && sha256sum --text result.tar >> SHA256SUMS.txt)
    hb_stop
    echo "PACK_ROUND2 variants:${OKV} result.tar bytes=$(stat -c %s "$OUT_DIR/result.tar") files_in_sums=$(wc -l < "$OUT_DIR/SHA256SUMS.txt") elapsed=$(now_s)s"
    return 0
  }
  for v in $VARIANTS; do
    case "$v" in
      v1) enc="$V1_ENCODER"; sz="$SIZE1"; cdir="$CLEAN1"; ep="$V1_EPOCHS"; bs="$V1_BS"; vmin="$V1_MIN"; stem="";;
      v2) enc="$V2_ENCODER"; sz="$SIZE2"; cdir="$CLEAN2"; ep="$V2_EPOCHS"; bs="$V2_BS"; vmin="$V2_MIN"; stem="--stem-skip";;
      v3) enc="$V3_ENCODER"; sz="$SIZE2"; cdir="$CLEAN2"; ep="$V3_EPOCHS"; bs="$V3_BS"; vmin="$V3_MIN"; stem="--stem-skip";;
      *) fail "unknown variant $v";;
    esac
    if [ "$sz" != "$SIZE1" ] && [ ! -f "$CLEAN2/fasc/index.csv" ] && [ "$HR_OK" = "1" ]; then
      soft_stage clean_hr "$PYTHON" -u "$SEG_DIR/clean.py" --data-root "$DATA_DIR" --out "$CLEAN2" --sets fasc --size "$SIZE2" \
        --dup-mode "$DUP_MODE" --limit "$CLEAN_LIMIT" --hb-interval "$HB_INTERVAL" || HR_OK=0
    fi
    if [ "$sz" != "$SIZE1" ] && [ "$HR_OK" != "1" ]; then
      echo "$v,$enc,$sz,${stem:+1},0,SKIPPED_NO_CLEAN,SKIPPED" >> "$OUT_DIR/VARIANTS.csv"; continue
    fi
    TB="$(budget_left2)"
    VB="$(awk -v t="$TB" -v m="$vmin" 'BEGIN{printf "%.2f", (t < m ? t : m)}')"
    echo "variant $v budget: ${VB} min (cap ${vmin}, left ${TB})"
    # audit 07 F3: a variant with less than half of its planned minutes would ship an under-trained model -> skip it
    if ! awk -v t="$VB" -v m="$vmin" 'BEGIN{exit !(t >= 0.5 * m)}'; then
      echo "SKIPPED_TIME $v budget ${VB} min < 0.5 x ${vmin}"
      echo "$v,$enc,$sz,${stem:+1},$VB,SKIPPED_TIME,SKIPPED" >> "$OUT_DIR/VARIANTS.csv"; continue
    fi
    sig="$SIGMA"; [ "$v" != "v1" ] && sig="$SIGMA2"
    tstat=OK
    L0=$(wc -l < "$OUT_DIR/job.log")
    train_variant "train_fasc_$v" "$bs" "$VB" || tstat=FAILED
    # audit 07 F1: one retry at half batch, only after a CUDA OOM of THIS attempt with no checkpoint written
    if [ "$tstat" = "FAILED" ] && [ ! -f "$OUT_DIR/weights/$v/fasc_best.pt" ] && [ "$bs" -gt 2 ]; then
      sleep 1  # let the tee process substitution flush job.log
      if tail -n +$(( L0 + 1 )) "$OUT_DIR/job.log" | grep -qE "OutOfMemoryError|CUDA out of memory"; then
        TB="$(budget_left2)"
        VB="$(awk -v t="$TB" -v m="$vmin" 'BEGIN{printf "%.2f", (t < m ? t : m)}')"
        if awk -v t="$VB" -v m="$vmin" 'BEGIN{exit !(t >= 0.5 * m)}'; then
          bs=$(( bs / 2 ))
          echo "OOM_RETRY $v bs=$bs budget=$VB"
          tstat=OK_RETRY
          train_variant "train_fasc_${v}_retry" "$bs" "$VB" || tstat=FAILED
        else
          echo "OOM_RETRY_SKIPPED $v budget ${VB} min < 0.5 x ${vmin}"
        fi
      fi
    fi
    istat=SKIPPED
    if [ -f "$OUT_DIR/weights/$v/fasc_best.pt" ]; then
      istat=OK
      soft_stage "infer_$v" "$PYTHON" -u "$SEG_DIR/infer.py" --clean-dir "$cdir" --test-dir "$TEST_DIR" --weights-dir "$OUT_DIR/weights" \
        --weights-subdir "$v" --tasks fasc --train-json-dir "$OUT_DIR/logs" --out "$OUT_DIR" --n-val "$N_VAL" --limit "$TEST_LIMIT" \
        --hb-interval "$HB_INTERVAL" || istat=FAILED
    fi
    echo "$v,$enc,$sz,${stem:+1},$VB,$tstat,$istat" >> "$OUT_DIR/VARIANTS.csv"
    if [ "$istat" = "OK" ]; then OKV="$OKV $v"; set_state "pack_$v"; pack_round2; fi  # audit 07 F2: a later TERM still leaves a verified tar
  done
  echo "ROUND2 variants with verified maps:${OKV:- none}"
  cat "$OUT_DIR/VARIANTS.csv"
  STAGE=pack
  [ -n "$OKV" ] || fail "no variant produced maps"

  set_state pack
  pack_round2
  echo "result.tar bytes=$(stat -c %s "$OUT_DIR/result.tar") files_in_sums=$(wc -l < "$OUT_DIR/SHA256SUMS.txt") total_elapsed=$(now_s)s"
  echo "DONE" > "$OUT_DIR/STATE"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT_DIR/DONE"
  echo "DONE elapsed=$(now_s)s"
  trap - EXIT
  exit 0
fi

# ---------------------------------------------------------------- clean
run_stage clean "$PYTHON" -u "$SEG_DIR/clean.py" --data-root "$DATA_DIR" --out "$CLEAN_DIR" --size "$SIZE" \
  --limit "$CLEAN_LIMIT" --hb-interval "$HB_INTERVAL"

# ---------------------------------------------------------------- train (budget split: apo 40% of what is left, fasc the rest)
budget_left() { # minutes left for training after reserving inference + packing
  awk -v mx="$MAX_MINUTES" -v el="$(now_s)" -v rs="$INFER_RESERVE_MIN" 'BEGIN{printf "%.2f", mx - el/60.0 - rs - 2}'
}
TB="$(budget_left)"
echo "training budget now: ${TB} min"
awk -v t="$TB" 'BEGIN{exit !(t >= 3)}' || { STAGE=train_apo; fail "not enough time left for training (${TB} min)"; }
APO_BUDGET="$(awk -v t="$TB" 'BEGIN{printf "%.2f", t*0.4}')"
run_stage train_apo "$PYTHON" -u "$SEG_DIR/train.py" --clean-dir "$CLEAN_DIR" --task apo --encoder "$APO_ENCODER" --weights "$WEIGHTS" \
  --epochs "$APO_EPOCHS" --bs "$BS" --max-minutes "$APO_BUDGET" --out "$OUT_DIR" --hb-interval "$HB_INTERVAL"
TB="$(budget_left)"
echo "training budget for fasc: ${TB} min"
awk -v t="$TB" 'BEGIN{exit !(t >= 3)}' || { STAGE=train_fasc; fail "not enough time left for fascicle training (${TB} min)"; }
run_stage train_fasc "$PYTHON" -u "$SEG_DIR/train.py" --clean-dir "$CLEAN_DIR" --task fasc --encoder "$FASC_ENCODER" --weights "$WEIGHTS" \
  --epochs "$FASC_EPOCHS" --bs "$BS" --max-minutes "$TB" --out "$OUT_DIR" --hb-interval "$HB_INTERVAL"

# ---------------------------------------------------------------- infer
run_stage infer "$PYTHON" -u "$SEG_DIR/infer.py" --clean-dir "$CLEAN_DIR" --test-dir "$TEST_DIR" --weights-dir "$OUT_DIR/weights" \
  --train-json-dir "$OUT_DIR/logs" --out "$OUT_DIR" --n-val "$N_VAL" --limit "$TEST_LIMIT" --hb-interval "$HB_INTERVAL"

# ---------------------------------------------------------------- package
hb_start infer
mkdir -p "$OUT_DIR/logs/clean"
for s in apo fasc; do
  mkdir -p "$OUT_DIR/logs/clean/$s"
  for f in stats.json index.csv dropped_duplicates.csv; do [ -f "$CLEAN_DIR/$s/$f" ] && cp "$CLEAN_DIR/$s/$f" "$OUT_DIR/logs/clean/$s/$f"; done
done
[ -d "$CLEAN_DIR/overlays" ] && cp -r "$CLEAN_DIR/overlays" "$OUT_DIR/logs/clean/overlays"
cp "$OUT_DIR/job.log" "$OUT_DIR/logs/job_at_pack.log"

# secret scan (R5): the token must not appear in any shipped text file; SMOKE_PLANT_TOKEN is a smoke-test-only negative control
if [ "${SMOKE_PLANT_TOKEN:-0}" = "1" ]; then echo "planted: $KAGGLE_API_TOKEN" >> "$OUT_DIR/logs/job_at_pack.log"; fi
leak=$(grep -rIlF -- "$KAGGLE_API_TOKEN" "$OUT_DIR/logs" "$OUT_DIR/results.csv" "$OUT_DIR/maps/MANIFEST.csv" 2>/dev/null | wc -l)
[ "$leak" -eq 0 ] || fail "secret scan: token found in $leak shipped file(s)"
echo "SECRET_SCAN ok (0 files contain the token)"

# per-epoch checkpoint guard (K7): weights/ may contain only <task>_best.pt
extra=$(find "$OUT_DIR/weights" -type f ! -name 'apo_best.pt' ! -name 'fasc_best.pt' | wc -l)
[ "$extra" -eq 0 ] || fail "unexpected files in weights/ ($extra)"

PACK=(maps maps_val logs results.csv)
if [ "$INCLUDE_WEIGHTS" = "1" ]; then PACK+=(weights); fi
(cd "$OUT_DIR" && find "${PACK[@]}" -type f -print0 | sort -z | xargs -0 sha256sum --text > SHA256SUMS.txt) || fail "sha256sum failed"
(cd "$OUT_DIR" && tar -cf result.tar "${PACK[@]}" SHA256SUMS.txt) || fail "tar failed"
hb_stop
n_test=$(( $(wc -l < "$OUT_DIR/maps/MANIFEST.csv") - 1 ))
n_png=$(cd "$OUT_DIR" && tar -tf result.tar | grep -c '^maps/.*\.png$')
echo "PACK maps_png_in_tar=$n_png expected=$(( 2 * n_test ))"
[ "$n_png" -eq $(( 2 * n_test )) ] || fail "tar has $n_png map PNGs, expected $(( 2 * n_test ))"
(cd "$OUT_DIR" && sha256sum --text result.tar >> SHA256SUMS.txt)
echo "result.tar bytes=$(stat -c %s "$OUT_DIR/result.tar") files_in_sums=$(wc -l < "$OUT_DIR/SHA256SUMS.txt") total_elapsed=$(now_s)s"
echo "DONE" > "$OUT_DIR/STATE"
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT_DIR/DONE"
echo "DONE elapsed=$(now_s)s"
trap - EXIT
exit 0
