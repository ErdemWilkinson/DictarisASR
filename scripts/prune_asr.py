"""Structured pruning of the v11 CTC model (Conv1D -> BiGRU -> Dense -> Dense) to a smaller ASR_WIDTH.

Builds the ASR_WIDTH model that train_asr_common_voice.py would build and fills it with the most important
units of a trained width-1 model, so training can continue from it (--warm-start <out>). Importance:
  * Conv1D filters: L1 norm of the filter, plus L1 norm of the GRU input weights that read it.
  * GRU units (each direction): L1 norm of the unit's outgoing weights (next Dense rows) plus its
    recurrent-kernel row.
  * Dense units: L1 norm of the unit's outgoing weights in the character layer.
The README notes v11 underfits, so pruning is expected to cost accuracy; this script exists to measure that.

  ASR_WIDTH=0.75 python scripts/prune_asr.py artifacts/asr_common_voice_full_v11/erdem_asr.keras out.keras
"""
from __future__ import annotations

import os
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_asr_common_voice import CtcLoss, build_models  # noqa: E402


def top(scores: np.ndarray, n: int) -> np.ndarray:
    return np.sort(np.argsort(-scores)[:n])


def gru_cols(sel: np.ndarray, units: int) -> np.ndarray:
    return np.concatenate([sel + g * units for g in range(3)])  # z, r, h blocks


def main() -> None:
    src = tf.keras.models.load_model(sys.argv[1], compile=False, custom_objects={"CtcLoss": CtcLoss})
    _, dst = build_models()
    (ck, cb, fk, fr, fb, bk, br, bb, dk, db, ok, ob) = src.get_weights()
    u = fr.shape[0]
    shapes = [w.shape for w in dst.get_weights()]
    nc, nu, nd = shapes[0][2], shapes[3][0], shapes[8][1]

    conv_sel = top(np.abs(ck).sum((0, 1)) / np.abs(ck).sum() + (np.abs(fk).sum(1) + np.abs(bk).sum(1)) / (np.abs(fk).sum() + np.abs(bk).sum()), nc)
    f_sel = top(np.abs(dk[:u]).sum(1) + np.abs(fr).sum(1), nu)
    b_sel = top(np.abs(dk[u:]).sum(1) + np.abs(br).sum(1), nu)
    d_sel = top(np.abs(ok).sum(1), nd)

    def gru(k, r, b, sel):
        cols = gru_cols(sel, u)
        return [k[conv_sel][:, cols], r[sel][:, cols], b[:, cols]]

    weights = [ck[:, :, conv_sel], cb[conv_sel], *gru(fk, fr, fb, f_sel), *gru(bk, br, bb, b_sel),
               dk[np.concatenate([f_sel, u + b_sel])][:, d_sel], db[d_sel], ok[d_sel], ob]
    for w, s in zip(weights, shapes):
        assert w.shape == s, (w.shape, s)
    dst.set_weights(weights)
    dst.save(sys.argv[2])
    print(f"pruned {src.count_params():,} -> {dst.count_params():,} parameters "
          f"(conv {ck.shape[2]}->{nc}, GRU {u}->{nu} per direction, dense {dk.shape[1]}->{nd})")


if __name__ == "__main__":
    main()
