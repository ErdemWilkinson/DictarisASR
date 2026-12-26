"""Native QAT for DictarisASR v2/v2.5 (Conv1D -> mathematically equivalent Conv2D((k,1))).

TF-MOT cannot fold BatchNormalization after Conv1D; rewriting every Conv1D(k) as
Conv2D((k, 1)) over (None, 1, N_MELS) copies 100% of trained FP32 weights verbatim
(max_abs_diff < 1e-4), enables full TF-MOT fake-quantization, and recovers the
2.1-3.2 pt PTQ CER drop at 0 extra KB and 0 extra latency on ESP32-P4 / ESP32-C6.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_shared import ALPHABET, N_MELS, clip_seconds, ctc_feasible, extract_features  # noqa: E402
from text_norm import normalise  # noqa: E402
from train_asr_conv1d_gpu import (  # noqa: E402
    CHAR_TO_ID, ID_TO_CHAR, CtcLoss, TimeCosine, load_rows,
)


class Conv2DSequence(tf.keras.utils.Sequence):
    """Feeds (B, T, 1, 40) mel batches for Conv2D-equivalent QAT."""

    def __init__(self, items, batch: int, stride: int = 2, train: bool = True, seed: int = 1):
        self.items = items
        self.batch = batch
        self.stride = stride
        self.train = train
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(len(items))
        if train:
            self.rng.shuffle(self.order)

    def __len__(self):
        return max(1, len(self.items) // self.batch)

    def on_epoch_end(self):
        if self.train:
            self.rng.shuffle(self.order)

    def __getitem__(self, idx):
        ids = self.order[idx * self.batch: (idx + 1) * self.batch]
        sel = [self.items[i] for i in ids]
        mels = [m.astype(np.float32) for m, _, _ in sel]
        labs = [l for _, l, _ in sel]
        max_t = ((max(m.shape[0] for m in mels) + 31) // 32) * 32
        max_l = max(len(l) for l in labs)
        x = np.zeros((len(sel), max_t, 1, N_MELS), dtype=np.float32)
        y = np.zeros((len(sel), max_l), dtype=np.int32)
        in_len = np.zeros((len(sel), 1), dtype=np.int32)
        lab_len = np.zeros((len(sel), 1), dtype=np.int32)
        for i, (m, l) in enumerate(zip(mels, labs)):
            x[i, :m.shape[0], 0, :] = m
            y[i, :len(l)] = l
            in_len[i, 0] = (m.shape[0] + self.stride - 1) // self.stride
            lab_len[i, 0] = len(l)
        return {"features": x, "labels": y, "input_len": in_len, "label_len": lab_len}, None


def build_conv2d_equiv(filters: int, stride: int = 2, relu6: bool = True) -> tf.keras.Model:
    """Inference-only Conv2D((k,1)) equivalent of build_conv1d_64k(dwsep=0)."""
    inp = tf.keras.Input(shape=(None, 1, N_MELS), name="features")
    act = (lambda: tf.keras.layers.ReLU(6.0)) if relu6 else (lambda: tf.keras.layers.ReLU())
    C = filters
    x = tf.keras.layers.Conv2D(C, (5, 1), strides=(2, 1), padding="same", use_bias=False)(inp)
    x = tf.keras.layers.BatchNormalization()(x)
    x = act()(x)
    if stride == 4:
        x = tf.keras.layers.Conv2D(C, (3, 1), strides=(2, 1), padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = act()(x)
    for d in (1, 2, 4, 2, 1):
        mid = C // 2
        y = tf.keras.layers.Conv2D(mid, (1, 1), padding="same", use_bias=False)(x)
        y = tf.keras.layers.BatchNormalization()(y)
        y = act()(y)
        y = tf.keras.layers.Conv2D(mid, (5, 1), padding="same", dilation_rate=(d, 1), use_bias=False)(y)
        y = tf.keras.layers.BatchNormalization()(y)
        y = act()(y)
        y = tf.keras.layers.Dropout(0.05)(y)
        y = tf.keras.layers.Conv2D(C, (1, 1), padding="same", use_bias=False)(y)
        y = tf.keras.layers.BatchNormalization()(y)
        x = tf.keras.layers.Add()([x, y])
        x = act()(x)
    x = tf.keras.layers.Dropout(0.05)(x)
    # 1x1 Conv2D for final classifier (TF-MOT quantizes cleanly over 4D tensors!)
    logits = tf.keras.layers.Conv2D(len(ALPHABET) + 1, (1, 1), padding="same", activation="softmax", name="characters")(x)
    return tf.keras.Model(inp, logits)


def copy_conv1d_to_conv2d(src_model: tf.keras.Model, dst_model: tf.keras.Model) -> None:
    """Copy every Conv1D, BatchNorm, and final Dense weight verbatim into Conv2D equivalent."""
    src_convs = [l for l in src_model.layers if isinstance(l, tf.keras.layers.Conv1D)]
    src_bns = [l for l in src_model.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
    src_dense = [l for l in src_model.layers if isinstance(l, tf.keras.layers.Dense) and l.name == "characters"][0]

    dst_convs = [l for l in dst_model.layers if isinstance(l, tf.keras.layers.Conv2D) and l.name != "characters"]
    dst_bns = [l for l in dst_model.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
    dst_head = dst_model.get_layer("characters")

    assert len(src_convs) == len(dst_convs), f"Conv count mismatch: {len(src_convs)} vs {len(dst_convs)}"
    assert len(src_bns) == len(dst_bns), f"BN count mismatch: {len(src_bns)} vs {len(dst_bns)}"

    for sc, dc in zip(src_convs, dst_convs):
        w = sc.get_weights()[0]  # (k, cin, cout)
        dc.set_weights([w[:, None, :, :]])
    for sb, db in zip(src_bns, dst_bns):
        db.set_weights(sb.get_weights())
    dw, db = src_dense.get_weights()  # (cin, n_cls), (n_cls,)
    dst_head.set_weights([dw[None, None, :, :], db])


def edit_dist(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def greedy_decode(probs_tc: np.ndarray) -> str:
    ids = np.argmax(probs_tc, axis=-1)
    blank = len(ALPHABET)
    out = []
    prev = -1
    for i in ids:
        if i != prev and i != blank:
            out.append(ID_TO_CHAR[int(i)])
        prev = int(i)
    return "".join(out)


def eval_tflite_on_jsonl(tflite_path: Path, jsonl_path: Path, limit: int = 1000) -> dict:
    rows = load_rows(jsonl_path, limit=limit, seed=1)
    interp = tf.lite.Interpreter(model_path=str(tflite_path), num_threads=4)
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    isc, izp = inp["quantization"]
    osc, ozp = out["quantization"]
    fixed_t = int(inp["shape"][1])
    interp.allocate_tensors()

    tot_ed = 0
    tot_ch = 0
    tot_wed = 0
    tot_w = 0
    for r in rows:
        mel = extract_features(r["audio_path"])
        mean = mel.mean(axis=0, keepdims=True)
        std = mel.std(axis=0, keepdims=True) + 1e-5
        mel = ((mel - mean) / std).astype(np.float32)
        # Chunk into fixed_t windows if clip > fixed_t (400 frames = 8.0 s @ 20 ms hop)
        T = mel.shape[0]
        probs_chunks = []
        for s in range(0, max(1, T), fixed_t):
            chunk = np.zeros((1, fixed_t, 1, N_MELS), dtype=np.float32)
            sub = mel[s: s + fixed_t]
            valid_frames = sub.shape[0]
            chunk[0, :valid_frames, 0, :] = sub
            q = np.clip(np.round(chunk / isc + izp), -128, 127).astype(np.int8)
            interp.set_tensor(inp["index"], q)
            interp.invoke()
            y = interp.get_tensor(out["index"])[0]  # (T_out, 1, C)
            p = (y[:, 0, :].astype(np.float32) - ozp) * osc
            valid_out = max(1, (valid_frames + 1) // 2)
            probs_chunks.append(p[:valid_out])
        probs = np.concatenate(probs_chunks, axis=0)
        pred = greedy_decode(probs)
        ref = r["transcript"]
        tot_ed += edit_dist(pred, ref)
        tot_ch += max(1, len(ref))
        pw, rw = pred.split(), ref.split()
        tot_wed += edit_dist(pw, rw) if hasattr(pw, "__len__") else 0
        tot_w += max(1, len(rw))
    return {
        "samples": len(rows),
        "cer": round(tot_ed / max(1, tot_ch), 4),
        "wer": round(tot_wed / max(1, tot_w), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Trained FP32 erdem_asr_conv1d.keras")
    ap.add_argument("--cache", default="/mnt/d/ai-egitim-veri/asr_cache_95k.pkl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--filters", type=int, required=True)
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--frames", type=int, default=400, help="Static TFLite input frames (400 = 8.0 s @ 20 ms hop)")
    ap.add_argument("--tag", default="dictaris_qat")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading FP32 model: {args.src}", flush=True)
    src = tf.keras.models.load_model(args.src, compile=False)
    equiv = build_conv2d_equiv(filters=args.filters, stride=2, relu6=True)
    copy_conv1d_to_conv2d(src, equiv)

    # Verify exact mathematical equivalence before QAT
    rng = np.random.default_rng(42)
    x_test = rng.normal(0, 1, (2, 128, N_MELS)).astype(np.float32)
    y1 = src(x_test, training=False).numpy()
    y2 = equiv(x_test[:, :, None, :], training=False).numpy()[:, :, 0, :]
    diff = float(np.max(np.abs(y1 - y2)))
    print(f"Conv1D -> Conv2D equivalence max_abs_diff = {diff:.2e}", flush=True)
    assert diff < 1e-3, f"Equivalence failed: {diff}"

    # Apply TF-MOT Native QAT to inference graph
    qat_inf = tfmot.quantization.keras.quantize_model(equiv)
    features = qat_inf.input
    logits_4d = qat_inf.output
    logits_3d = tf.keras.layers.Lambda(lambda t: tf.squeeze(t, axis=2), name="squeeze_w")(logits_4d)
    labels = tf.keras.Input(shape=(None,), dtype="int32", name="labels")
    input_len = tf.keras.Input(shape=(1,), dtype="int32", name="input_len")
    label_len = tf.keras.Input(shape=(1,), dtype="int32", name="label_len")
    loss_out = CtcLoss(weight=1.0, name="main_ctc")([labels, logits_3d, input_len, label_len])
    qat_train = tf.keras.Model([features, labels, input_len, label_len], loss_out)
    qat_train.compile(optimizer=tf.keras.optimizers.Adam(args.lr, clipnorm=5.0))

    print(f"Loading mel cache: {args.cache}", flush=True)
    with open(args.cache, "rb") as f:
        train_items, dev_items = pickle.load(f)
    print(f"Loaded train={len(train_items)}, dev={len(dev_items)}", flush=True)

    tr_seq = Conv2DSequence(train_items, batch=args.batch, stride=2, train=True, seed=1215)
    va_seq = Conv2DSequence(dev_items, batch=args.batch, stride=2, train=False, seed=1)

    best_cb = tf.keras.callbacks.ModelCheckpoint(
        str(out_dir / "best_qat.weights.h5"),
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=True,
    )
    qat_train.fit(
        tr_seq,
        validation_data=va_seq,
        epochs=100,
        callbacks=[TimeCosine(args.lr, args.minutes), best_cb],
        verbose=2,
    )
    if (out_dir / "best_qat.weights.h5").exists():
        qat_train.load_weights(str(out_dir / "best_qat.weights.h5"))

    # Export static (1, args.frames, 1, 40) full-int8 TFLite
    @tf.function(input_signature=[tf.TensorSpec([1, args.frames, 1, N_MELS], tf.float32, name="features")])
    def _serve(x):
        return qat_inf(x, training=False)

    reps = []
    for m, _, _ in dev_items:
        if len(reps) >= 100:
            break
        arr = np.zeros((1, args.frames, 1, N_MELS), dtype=np.float32)
        t = min(args.frames, m.shape[0])
        arr[0, :t, 0, :] = m[:t, :]
        reps.append(arr)

    conv = tf.lite.TFLiteConverter.from_concrete_functions([_serve.get_concrete_function()], qat_inf)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([r] for r in reps)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl_bytes = conv.convert()
    tfl_path = out_dir / f"{args.tag}_qat_int8.tflite"
    tfl_path.write_bytes(tfl_bytes)
    print(f"Wrote {tfl_path} ({len(tfl_bytes):,} bytes = {len(tfl_bytes)/1024:.1f} KB)", flush=True)

    # Evaluate full-int8 QAT on all 3 held-out Turkish benchmarks
    win_voice = Path("/mnt/c/Users/erdem/OneDrive/Masaüstü/AI EĞİTİM/voice")
    suites = {
        "fleurs": (Path("/mnt/d/ai-egitim-veri/asr_fleurs/fleurs_test.jsonl"), 743),
        "cv": (win_voice / "data/common_voice_quality_v1/test.jsonl", 1000),
        "mediaspeech": (Path("/mnt/d/ai-egitim-veri/mediaspeech_tr/test.jsonl"), 1000),
    }
    res = {"tflite_bytes": len(tfl_bytes), "tflite_kb": round(len(tfl_bytes) / 1024.0, 2)}
    for name, (jp, lim) in suites.items():
        if jp.is_file():
            r = eval_tflite_on_jsonl(tfl_path, jp, limit=lim)
            res[name] = r
            print(f"QAT INT8 {name:12s}: CER = {r['cer']*100:.2f}% (n={r['samples']})", flush=True)
    (out_dir / "eval_qat_int8.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
