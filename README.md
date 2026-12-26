# DictarisASR

Offline Turkish speech recognition and command-classification training pipeline for ESP32-P4, ESP32-S3, and ESP32-C6 microcontrollers.

GitHub: [ErdemWilkinson/DictarisASR](https://github.com/ErdemWilkinson/DictarisASR) · Hugging Face: [inviolus/DictarisASR](https://huggingface.co/inviolus/DictarisASR)

## Current Status

This repository holds two distinct paths:

1. **Open-Vocabulary Turkish Conv1D-CTC Baseline (`DictarisASR v2 / v2.5`) — Frozen:**
   Trained from scratch on public Turkish speech corpora (Common Voice TR, FLEURS, MediaSpeech) and quantized with native `Conv1D -> Conv2D` QAT (`165–261 KB`). Runs faster than real time on ESP32-P4, ESP32-S3, and ESP32-C6. **Frozen for deployment:** character-level CTC without a large language model still produces high word error rates (measured INT8 WER **`~87.2%–93.4%`**) and `3–5 s` window latency.
2. **12-Command Whisper Classifier (`train.py`, `commands.v1.json`) — Active Target:**
   Pipeline and speaker-disjoint recording protocol ([QUALITY_RECORDING_PROTOCOL.md](QUALITY_RECORDING_PROTOCOL.md)) are defined, but real whispered hardware recordings (`INMP441 / ICS-43434` I2S mic) are **not recorded yet (`0` real whispered recordings)**.

## Model Zoo (Open-Vocabulary CTC Baseline, Full-INT8)

| Model | Size | FLEURS TR (Float / INT8 CER) | Common Voice (Float / INT8 CER) | MediaSpeech (Float / INT8 CER) | File |
| :--- | ---: | :---: | :---: | :---: | :--- |
| **`v2.5 Large QAT` (`C=128`)** | **261.1 KB** | 24.52% / **26.06%** | 29.58% / **30.05%** | 30.68% / **32.29%** | `dictaris_v25_large_qat_int8.tflite` |
| **`v2 Flagship c96 QAT` (`C=96`)** | **165.3 KB** | 28.42% / **29.75%** | 33.15% / **33.42%** | 34.60% / **35.96%** | `dictaris_v2_c96_qat_int8.tflite` |
| `v2.5 Large PTQ` (`C=128`) | 272.6 KB | 24.52% / 27.76% | 29.58% / 31.68% | 30.68% / 33.85% | `dictaris_v25_large_c128_int8.tflite` |
| `v2.5 Mid PTQ` (`C=112`) | 221.9 KB | — / 29.69% | — | — | `dictaris_v25_mid_c112_int8.tflite` |
| `v2 Flagship PTQ` (`C=96`) | 176.9 KB | 28.42% / 31.03% | 33.15% / 34.69% | 34.60% / 37.21% | `dictaris_v2_flagship_c96_int8.tflite` |

## Real Silicon Benchmarks (`ESP-IDF v5.3.5`, `esp-tflite-micro`, `-O3`)

| MCU Target | Model | Window | Flash Size | Arena | Mean Latency | Real-Time Factor |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **ESP32-P4** (360 MHz, ESP-NN) | `v2 Flagship c96` | 4.0 s | 176.9 KB | 44.9 KB SRAM | **630.46 ms** | **6.34x RT** |
| **ESP32-S3 N16R8** (240 MHz, `esp-nn 1.6.0`) | `c56` | 4.0 s | — | 41.5 KB PSRAM | **541.30 ms** | **7.39x RT** |
| **ESP32-S3 N16R8** (240 MHz, `esp-nn 1.6.0`) | **`v2 c96 QAT`** | 8.0 s | **165.3 KB** | 89.7 KB PSRAM | **3,063.69 ms** | **2.61x RT** |
| **ESP32-S3 N16R8** (240 MHz, `esp-nn 1.6.0`) | **`v2.5 Large QAT`** | 8.0 s | **261.1 KB** | 123.3 KB PSRAM | **5,416.72 ms** | **1.48x RT** |
| **ESP32-C6** (160 MHz, XIP Flash, 0 PSRAM) | **`v2 c96 QAT`** | 8.0 s | **165.3 KB** | 68.4 KB SRAM | **5,051.28 ms** | **1.58x RT** |
| **ESP32-C6** (160 MHz, XIP Flash, 0 PSRAM) | `v2.5 Large QAT` | 8.0 s | 261.1 KB | 89.9 KB SRAM | 8,777.84 ms | 0.91x RT |

## Command Classifier Contract (`commands.v1.json`)

12 fixed labels (`unknown, silence, wake, menu_open, back, wifi_scan, wifi_monitor, bluetooth_scan, rfid_read, ir_send, errors_show, cancel`) using speaker-disjoint 1-second 16 kHz mono PCM clips (`voice/data/raw/<speaker>/<style>/<label>/<uuid>.wav`). Raw audio and personal recordings are gitignored and never published.

```bash
python scripts/prepare_dataset.py
python scripts/train.py
python scripts/export_tflite.py
```

## License

Code: [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE) and [MODEL_LICENSE.md](MODEL_LICENSE.md)) — Erdem Aslan ([ErdemWilkinson](https://github.com/ErdemWilkinson) / [inviolus](https://huggingface.co/inviolus)).
