#!/bin/bash
# Overnight Voice Hat A GPU Run (2026-12-01, RTX 4050 + 78C Thermal Watchdog):
#   1) Extract & cache 50,000 commercial-clean clips (CV + ISSAI + FLEURS) once to disk
#   2) Train C=56 (~51K params, 45m) & C=96 (~142K params, 60m) with 32-multiple bucketing
#   3) Evaluate both with --cmvn on Common Voice test, FLEURS test, and new MediaSpeech TR (CC BY 4.0)
#   4) Export int8 TFLite models
set -u

WIN="/mnt/c/Users/erdem/OneDrive/Masaüstü/AI EĞİTİM"
VOICE="$WIN/voice"
OUT="$VOICE/artifacts/night_1201"
ST="$OUT/status.txt"
DATA="/mnt/d/ai-egitim-veri/asr_fleurs"
CACHE="/mnt/d/ai-egitim-veri/asr_cache_50k.pkl"
PY="/opt/tfgpu/bin/python"

mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2 TF_FORCE_GPU_ALLOW_GROWTH=true

say() {
  local msg="$1 ($(date '+%F %T'))"
  echo "$msg" | tee -a "$ST"
}

notify_ada() {
  printf '%s' "$1" | curl -s -m 3 -o /dev/null --data-binary @- http://127.0.0.1:47823/mesaj 2>/dev/null || true
}

gpu_temp() {
  nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -n1 | awk '{printf "%d", $1}'
}

cooldown() {
  local min_sec=${1:-75}
  say "COOLDOWN start (${min_sec}s min, GPU=$(gpu_temp)C)"
  sleep "$min_sec"
  local waited=0
  while true; do
    local t=$(gpu_temp)
    [ -z "$t" ] && break
    [ "$t" -le 64 ] && break
    [ "$waited" -ge 240 ] && break
    sleep 20
    waited=$((waited + 20))
  done
  say "COOLDOWN done (GPU=$(gpu_temp)C)"
}

WATCHDOG_PID=""
start_watchdog() {
  (
    while true; do
      sleep 15
      local t=$(gpu_temp)
      if [ -n "$t" ] && [ "$t" -ge 78 ]; then
        local pids=$(pgrep -f "train_asr_conv1d_gpu.py" || true)
        if [ -n "$pids" ]; then
          echo "THERMAL GUARD: GPU=${t}C >= 78C -> pausing voice train 25s ($(date '+%T'))" >> "$ST"
          kill -STOP $pids 2>/dev/null || true
          sleep 25
          kill -CONT $pids 2>/dev/null || true
        fi
      fi
    done
  ) &
  WATCHDOG_PID=$!
}

cleanup() {
  [ -n "$WATCHDOG_PID" ] && kill "$WATCHDOG_PID" 2>/dev/null || true
  local pids=$(pgrep -f "train_asr_conv1d_gpu.py" || true)
  [ -n "$pids" ] && kill -CONT $pids 2>/dev/null || true
}
trap cleanup EXIT

cd "$VOICE/scripts" || exit 1
start_watchdog
say "VOICE NIGHT 1201 START (GPU=$(gpu_temp)C)"

# 1) Train C=56 (~51K params) on 50k clips (45 min)
say "START Voice Conv1D C=56 (50k clips, 45m)"
nice -n 15 "$PY" train_asr_conv1d_gpu.py \
  --data "$DATA" --out "$OUT/c56" --train-limit 50000 --dev-limit 800 \
  --minutes 45 --batch 48 --lr 3e-3 --filters 56 --workers 8 --cache "$CACHE" \
  > "$OUT/train_c56.log" 2>&1
say "C=56 DONE exit=$? $(grep 'EVAL' "$OUT/train_c56.log" | tail -n 1) (GPU=$(gpu_temp)C)"
notify_ada "Voice Hat A C=56 (50k klip) bitti! 🎙️"
cooldown 75

# 2) Train C=96 (~142K params) on same cached 50k clips (60 min)
say "START Voice Conv1D C=96 (50k clips, 60m)"
nice -n 15 "$PY" train_asr_conv1d_gpu.py \
  --data "$DATA" --out "$OUT/c96" --train-limit 50000 --dev-limit 800 \
  --minutes 60 --batch 48 --lr 2.5e-3 --filters 96 --workers 8 --cache "$CACHE" \
  > "$OUT/train_c96.log" 2>&1
say "C=96 DONE exit=$? $(grep 'EVAL' "$OUT/train_c96.log" | tail -n 1) (GPU=$(gpu_temp)C)"
notify_ada "Voice Hat A C=96 (50k klip) bitti! 🎙️🔥"
cooldown 60

# 3) Official unseen evaluations with --cmvn (CV test, FLEURS test, new MediaSpeech TR)
say "START Official --cmvn Evaluations (CV, FLEURS, MediaSpeech TR)"
for cfg in c56 c96; do
  MOD="$OUT/$cfg/erdem_asr_conv1d.keras"
  [ ! -f "$MOD" ] && continue
  for ds_spec in \
    "cv:$VOICE/data/common_voice_quality_v1/test.jsonl:1000" \
    "fleurs:$DATA/fleurs_test.jsonl:743" \
    "mediaspeech:/mnt/d/ai-egitim-veri/mediaspeech_tr/test.jsonl:1000"
  do
    IFS=':' read -r dname dpath dlim <<< "$ds_spec"
    CUDA_VISIBLE_DEVICES="" "$PY" evaluate_asr.py \
      --model "$MOD" --data "$dpath" --limit "$dlim" --batch-size 32 --cmvn \
      --output "$OUT/$cfg/eval_${dname}.json" > "$OUT/$cfg/eval_${dname}.log" 2>&1
    say "EVAL $cfg/$dname exit=$? $(grep -E '\"cer\"|\"wer\"' "$OUT/$cfg/eval_${dname}.json" | tr '\n' ' ')"
  done
done

# 4) Export int8 TFLite (dynamic + full int8 size check)
CUDA_VISIBLE_DEVICES="" "$PY" - <<'PY' > "$OUT/export_tflite.log" 2>&1
import tensorflow as tf, numpy as np
from pathlib import Path
out = Path("/mnt/c/Users/erdem/OneDrive/Masaüstü/AI EĞİTİM/voice/artifacts/night_1201")
for cfg in ("c56", "c96"):
    mp = out / cfg / "erdem_asr_conv1d.keras"
    if not mp.exists():
        continue
    m = tf.keras.models.load_model(mp, compile=False)
    # Fixed-length wrapper for TFLite Micro (T=200 frames = 4s audio)
    inp = tf.keras.Input(shape=(200, 40), batch_size=1, name="features")
    fixed = tf.keras.Model(inp, m(inp))
    conv = tf.lite.TFLiteConverter.from_keras_model(fixed)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    def rep():
        rng = np.random.default_rng(0)
        for _ in range(60):
            yield [rng.standard_normal((1, 200, 40)).astype(np.float32)]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl = conv.convert()
    dst = out / cfg / f"voice_{cfg}_int8.tflite"
    dst.write_bytes(tfl)
    print(f"{cfg}: {len(tfl)/1024:.1f} KB ({m.count_params():,} params)")
PY
say "TFLITE EXPORT: $(cat "$OUT/export_tflite.log" | tr '\n' ' ')"
say "VOICE NIGHT 1201 ALL DONE!"
notify_ada "Voice Hat A (C=56 & C=96) eğitim + CV/FLEURS/MediaSpeech testleri ve int8 export bitti! 🎉"
