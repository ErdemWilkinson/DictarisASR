"""Fast GPU-friendly 64K-parameter Dilated Depthwise-Separable Conv1D CTC ASR prototype.

Replaces v11's BiGRU (63,955 params, 45.6% CER) with a QuartzNet/MatchboxNet-style
residual depthwise-separable dilated Conv1D + BatchNorm stack at the same ~64K param budget,
with per-clip CMVN normalization, SpecAugment, Cosine LR, and cached float16 mel features.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tensorflow as tf

from asr_shared import ALPHABET, N_MELS, clip_seconds, ctc_feasible, extract_features
from text_norm import normalise

CHAR_TO_ID = {c: i for i, c in enumerate(ALPHABET)}
ID_TO_CHAR = {i: c for i, c in enumerate(ALPHABET)}


def map_path(p: str) -> str:
    if os.name != "nt" and len(p) > 2 and p[1] == ":":
        drive = p[0].lower()
        rest = p[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return p


def load_rows(jsonl_path: Path, limit: int, seed: int) -> list[dict]:
    rows = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        raw = row["transcript"]
        if "\t" in raw or "\n" in raw or "\r" in raw:
            continue
        text = normalise(raw)
        ap = map_path(row["audio_path"])
        if text and len(text) <= 200 and Path(ap).is_file():
            row["transcript"] = text
            row["audio_path"] = ap
            rows.append(row)
    random.Random(seed).shuffle(rows)
    kept = []
    for r in rows:
        if len(kept) >= limit:
            break
        sec = clip_seconds(r)
        if sec is not None and 0.6 <= sec <= 10.0 and ctc_feasible(r["transcript"], sec):
            kept.append(r)
    return kept


def _extract_one(row: dict) -> tuple[np.ndarray, list[int], str] | None:
    try:
        mel = extract_features(row["audio_path"])  # [T, 40]
        # Per-clip CMVN (zero mean, unit variance per mel bin)
        mean = mel.mean(axis=0, keepdims=True)
        std = mel.std(axis=0, keepdims=True) + 1e-5
        mel = ((mel - mean) / std).astype(np.float16)
        lab = [CHAR_TO_ID[c] for c in row["transcript"]]
        return mel, lab, row["transcript"]
    except Exception:
        return None


def extract_all(rows: list[dict], workers: int = 4) -> list[tuple[np.ndarray, list[int], str]]:
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for item in ex.map(_extract_one, rows, chunksize=32):
            if item is not None and item[0].shape[0] >= 8:
                out.append(item)
    return out


def spec_augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light SpecAugment: 1-2 time masks + 1-2 freq masks on CMVN features (fill=0)."""
    x = x.copy()
    T, F = x.shape
    for _ in range(2):
        f = int(rng.integers(0, 7))
        if f > 0:
            f0 = int(rng.integers(0, F - f))
            x[:, f0:f0 + f] = 0.0
    for _ in range(2):
        t = int(rng.integers(0, max(2, min(25, T // 8))))
        if t > 0 and T > t:
            t0 = int(rng.integers(0, T - t))
            x[t0:t0 + t, :] = 0.0
    return x


class CachedSequence(tf.keras.utils.Sequence):
    def __init__(self, items, batch_size: int, train: bool, seed: int = 0, stride: int = 2, augment: bool = True):
        self.items, self.batch_size, self.train, self.stride, self.augment = items, batch_size, train, stride, augment
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(items))
        self.on_epoch_end()

    def __len__(self) -> int:
        return int(np.ceil(len(self.items) / self.batch_size))

    def on_epoch_end(self) -> None:
        if self.train:
            # Bucketed shuffle by length so batches have minimal padding (much faster on GPU!)
            lengths = np.array([self.items[i][0].shape[0] for i in range(len(self.items))])
            noisy = lengths + self.rng.uniform(-25, 25, size=len(lengths))
            order = np.argsort(noisy)
            blocks = [order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size)]
            self.rng.shuffle(blocks)
            self.indices = np.concatenate(blocks)

    def __getitem__(self, idx: int):
        sel = [self.items[i] for i in self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]]
        mels = [spec_augment(m.astype(np.float32), self.rng) if (self.train and self.augment) else m.astype(np.float32) for m, _, _ in sel]
        labs = [l for _, l, _ in sel]
        max_t = ((max(m.shape[0] for m in mels) + 31) // 32) * 32
        max_l = max(len(l) for l in labs)
        x = np.zeros((len(sel), max_t, N_MELS), dtype=np.float32)
        y = np.zeros((len(sel), max_l), dtype=np.int32)
        in_len = np.zeros((len(sel), 1), dtype=np.int32)
        lab_len = np.zeros((len(sel), 1), dtype=np.int32)
        for i, (m, l) in enumerate(zip(mels, labs)):
            x[i, :m.shape[0]] = m
            y[i, :len(l)] = l
            in_len[i, 0] = (m.shape[0] + self.stride - 1) // self.stride
            lab_len[i, 0] = len(l)
        return {"features": x, "labels": y, "input_len": in_len, "label_len": lab_len}, None


class CtcLoss(tf.keras.layers.Layer):
    def __init__(self, weight: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.weight = float(weight)

    def get_config(self):
        cfg = super().get_config()
        cfg["weight"] = self.weight
        return cfg

    def call(self, inputs):
        labels, logits, input_len, label_len = inputs
        self.add_loss(self.weight * tf.keras.backend.ctc_batch_cost(labels, logits, input_len, label_len))
        return logits


def conv_block(x, filters: int, kernel: int, dilation: int, drop: float = 0.1, dwsep: bool = False, relu6: bool = False):
    """cuDNN-safe residual dilated Conv1D block (standard bottleneck or Depthwise-Separable)."""
    act = (lambda: tf.keras.layers.ReLU(6.0)) if (relu6 or dwsep) else (lambda: tf.keras.layers.ReLU())
    if dwsep:
        # True single-pointwise Depthwise-Separable residual block with ReLU6 for clean int8 quantization
        y = tf.keras.layers.SeparableConv1D(filters, kernel, padding="same", dilation_rate=dilation, use_bias=False)(x)
        y = tf.keras.layers.BatchNormalization()(y)
        y = tf.keras.layers.Dropout(drop)(y)
        y = tf.keras.layers.Add()([x, y])
        return act()(y)
    mid = filters // 2
    y = tf.keras.layers.Conv1D(mid, 1, padding="same", use_bias=False)(x)
    y = tf.keras.layers.BatchNormalization()(y)
    y = act()(y)
    y = tf.keras.layers.Conv1D(mid, kernel, padding="same", dilation_rate=dilation, use_bias=False)(y)
    y = tf.keras.layers.BatchNormalization()(y)
    y = act()(y)
    y = tf.keras.layers.Dropout(drop)(y)
    y = tf.keras.layers.Conv1D(filters, 1, padding="same", use_bias=False)(y)
    y = tf.keras.layers.BatchNormalization()(y)
    y = tf.keras.layers.Add()([x, y])
    return act()(y)


def build_conv1d_64k(lr: float = 3e-3, filters: int = 56, stride: int = 2, dwsep: bool = False, relu6: bool = False, inter_ctc: float = 0.0) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Dilated Conv1D Turkish CTC model (supports stride 2/4, DW-Sep, ReLU6, and 0-byte InterCTC)."""
    features = tf.keras.Input(shape=(None, N_MELS), name="features")
    labels = tf.keras.Input(shape=(None,), dtype="int32", name="labels")
    input_len = tf.keras.Input(shape=(1,), dtype="int32", name="input_len")
    label_len = tf.keras.Input(shape=(1,), dtype="int32", name="label_len")

    C = filters
    act = (lambda: tf.keras.layers.ReLU(6.0)) if (relu6 or dwsep) else (lambda: tf.keras.layers.ReLU())
    x = tf.keras.layers.Conv1D(C, 5, strides=2, padding="same", use_bias=False)(features)
    x = tf.keras.layers.BatchNormalization()(x)
    x = act()(x)
    if stride == 4:
        x = tf.keras.layers.Conv1D(C, 3, strides=2, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = act()(x)

    dilations = (1, 2, 4, 2, 1) if not dwsep else (1, 2, 4, 4, 2, 1)
    inter_out = None
    for idx, d in enumerate(dilations):
        x = conv_block(x, C, kernel=5, dilation=d, drop=0.1, dwsep=dwsep, relu6=relu6)
        if inter_ctc > 0.0 and idx == 2:
            mid_logits = tf.keras.layers.Dense(len(ALPHABET) + 1, activation="softmax", name="inter_characters")(x)
            inter_out = CtcLoss(weight=inter_ctc, name="inter_ctc")([labels, mid_logits, input_len, label_len])

    x = tf.keras.layers.Dropout(0.15)(x)
    logits = tf.keras.layers.Dense(len(ALPHABET) + 1, activation="softmax", name="characters")(x)
    main_out = CtcLoss(weight=1.0, name="main_ctc")([labels, logits, input_len, label_len])
    outs = [main_out, inter_out] if inter_out is not None else main_out
    training = tf.keras.Model([features, labels, input_len, label_len], outs)
    inference = tf.keras.Model(features, logits)
    training.compile(optimizer=tf.keras.optimizers.Adam(lr, clipnorm=5.0))
    return training, inference


class TimeCosine(tf.keras.callbacks.Callback):
    def __init__(self, base_lr: float, minutes: float):
        super().__init__()
        self.base_lr, self.seconds = base_lr, minutes * 60.0

    def on_train_begin(self, logs=None):
        self.started = time.monotonic()

    def on_epoch_begin(self, epoch, logs=None):
        p = min((time.monotonic() - self.started) / self.seconds, 1.0)
        lr = self.base_lr * (0.3 if epoch == 0 else 0.5 * (1 + np.cos(np.pi * p)))
        tf.keras.backend.set_value(self.model.optimizer.learning_rate, max(lr, 1e-5))

    def on_epoch_end(self, epoch, logs=None):
        elapsed = time.monotonic() - self.started
        if elapsed + elapsed / (epoch + 1) > self.seconds:
            self.model.stop_training = True
            print(f"Time budget reached after epoch {epoch + 1}.", flush=True)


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


def eval_cer(inference: tf.keras.Model, items) -> tuple[float, float, list[tuple[str, str]]]:
    blank = len(ALPHABET)
    edits = chars = w_edits = words = 0
    examples = []
    for mel, _, truth in items:
        probs = inference(mel.astype(np.float32)[None], training=False).numpy()[0]
        ids = probs.argmax(axis=-1)
        out, prev = [], -1
        for k in ids:
            if k != prev and k != blank:
                out.append(ID_TO_CHAR[int(k)])
            prev = int(k)
        pred = "".join(out)
        edits += edit_dist(pred, truth)
        chars += max(1, len(truth))
        pw, tw = pred.split(), truth.split()
        # simple word edit dist
        dp = list(range(len(tw) + 1))
        for i, ca in enumerate(pw, 1):
            p = dp[0]; dp[0] = i
            for j, cb in enumerate(tw, 1):
                c = dp[j]; dp[j] = p if ca == cb else 1 + min(p, dp[j], dp[j - 1]); p = c
        w_edits += dp[-1]
        words += max(1, len(tw))
        if len(examples) < 5:
            examples.append((truth, pred))
    return edits / chars, w_edits / words, examples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-limit", type=int, default=8000)
    ap.add_argument("--dev-limit", type=int, default=500)
    ap.add_argument("--minutes", type=float, default=18.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--filters", type=int, default=56)
    ap.add_argument("--stride", type=int, default=2, choices=[2, 4])
    ap.add_argument("--dwsep", type=int, default=0)
    ap.add_argument("--relu6", type=int, default=0)
    ap.add_argument("--inter-ctc", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--init", type=Path, default=None, help="warm-start weights (.keras)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", type=Path, default=None)
    args = ap.parse_args()

    import pickle
    t0 = time.monotonic()
    if args.cache and args.cache.is_file():
        print(f"Loading cached CMVN log-mels from {args.cache} ...", flush=True)
        with open(args.cache, "rb") as f:
            train_items, dev_items = pickle.load(f)
        print(f"Loaded {len(train_items)} train, {len(dev_items)} dev in {time.monotonic() - t0:.1f}s", flush=True)
    else:
        train_rows = load_rows(args.data / "train.jsonl", args.train_limit, seed=42)
        dev_rows = load_rows(args.data / "dev.jsonl", args.dev_limit, seed=43)
        print(f"Extracting CMVN log-mels: train={len(train_rows)}, dev={len(dev_rows)} (workers={args.workers}) ...", flush=True)
        train_items = extract_all(train_rows, workers=args.workers)
        dev_items = extract_all(dev_rows, workers=args.workers)
        print(f"Cached {len(train_items)} train, {len(dev_items)} dev in {time.monotonic() - t0:.1f}s", flush=True)
        if args.cache:
            args.cache.parent.mkdir(parents=True, exist_ok=True)
            with open(args.cache, "wb") as f:
                pickle.dump((train_items, dev_items), f, protocol=pickle.HIGHEST_PROTOCOL)

    def _ctc_ok(it):
        m, l, _ = it
        reps = sum(1 for a, b in zip(l, l[1:]) if a == b)
        return ((m.shape[0] + args.stride - 1) // args.stride) >= len(l) + reps + 1

    if args.stride > 2:
        n0, d0 = len(train_items), len(dev_items)
        train_items = [it for it in train_items if _ctc_ok(it)]
        dev_items = [it for it in dev_items if _ctc_ok(it)]
        print(f"CTC stride={args.stride} filter: train {n0}->{len(train_items)}, dev {d0}->{len(dev_items)}", flush=True)

    tf.keras.utils.set_random_seed(args.seed)
    training, inference = build_conv1d_64k(
        args.lr, filters=args.filters, stride=args.stride,
        dwsep=bool(args.dwsep), relu6=bool(args.relu6), inter_ctc=args.inter_ctc,
    )
    if args.init and args.init.is_file():
        training.load_weights(str(args.init))
        print(f"Warm-started from {args.init}", flush=True)
    print(f"Conv1D (C={args.filters}, stride={args.stride}, dwsep={args.dwsep}, relu6={args.relu6}, inter_ctc={args.inter_ctc}) ASR params: {inference.count_params():,}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = args.out / "best_training.keras"
    hist = training.fit(
        CachedSequence(train_items, args.batch, train=True, seed=args.seed, stride=args.stride, augment=not args.no_aug),
        validation_data=CachedSequence(dev_items, args.batch, train=False, stride=args.stride, augment=False),
        epochs=1000,
        callbacks=[
            TimeCosine(args.lr, args.minutes),
            tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True),
        ],
        verbose=2,
    )
    if ckpt.exists():
        training.load_weights(str(ckpt))
    inference.save(args.out / "erdem_asr_conv1d.keras")
    cer, wer, examples = eval_cer(inference, dev_items)
    print(f"EVAL ({len(dev_items)} dev clips): CER={cer*100:.2f}%, WER={wer*100:.2f}%", flush=True)
    for tr, pr in examples:
        print(f"  TRUTH: {tr}\n  PRED : {pr}", flush=True)
    (args.out / "metrics.json").write_text(json.dumps({
        "params": int(inference.count_params()),
        "train_clips": len(train_items),
        "dev_clips": len(dev_items),
        "epochs": len(hist.history["loss"]),
        "best_val_loss": float(min(hist.history["val_loss"])),
        "dev_cer": float(cer),
        "dev_wer": float(wer),
        "examples": examples,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
