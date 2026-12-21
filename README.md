# DictarisASR *(formerly Turkish Whisper-Command ASR)*

Training pipeline for a small, offline Turkish speech command recognizer,
meant to run fully disconnected on a microcontroller-class device. It was
started as the planned voice input for the
[makeshift-flipper](https://github.com/ErdemWilkinson/makeshift-flipper);
that device is now a single ESP32-C6 with no microphone, so the target
board for this model is not decided yet. The goal is **not** general speech-to-text —
it's reliably classifying a short, fixed set of Turkish commands, including
when they're whispered at very low volume. A separate research-baseline
path (character-level CTC over Mozilla Common Voice) also lives here for
comparison, but is explicitly not the deployment target — see
[Two training paths](#two-training-paths) below.

This repository was split out of the makeshift-flipper firmware repo
because it's a separate concern (Python/TensorFlow training vs. ESP-IDF C
firmware) with its own, much larger and partly personal dataset.

**Status: the command-classifier pipeline and its data contract are
defined and scripted; recording the actual command dataset and clearing
the accuracy gate (see below) has not happened yet.**

The open-vocabulary Turkish CTC baseline has moved further. DictarisASR v2.5 is a family of
five 1D-conv CTC models from 84.7 KB (Pico) to 272.6 KB (Large), with a bottleneck block,
`ReLU6`, an intermediate CTC loss that adds no bytes to the exported file, and `stride=2`.
They are on [Hugging Face](https://huggingface.co/inviolus/DictarisASR) next to the older
BiGRU v11 baseline (45.6% CER).

- v2.5 Large (272.6 KB): 24.52% CER in float and 27.76% full-int8 on the FLEURS Turkish
  test set; 29.58% / 31.68% on Common Voice; 30.68% / 33.85% on MediaSpeech TR.
- v2.5 Mid (221.9 KB): 29.69% full-int8 on FLEURS.
- v2 Flagship (176.9 KB) runs on a real ESP32-P4 in 630.46 ms per 4 s of audio (6.34 times
  faster than real time) with a 44.9 KB arena.

See [Where the baseline stands](#where-the-baseline-stands).

## Two training paths

| | `train.py` (command classifier) | `train_asr_common_voice.py` / `train_asr_smoke.py` (CTC baseline) |
|---|---|---|
| Task | Fixed-label classification (12 labels, see `commands.v1.json`) | Open-vocabulary character-level transcription |
| Deployment target | **Yes** — this is the model meant for the device | **No** — research baseline only, both scripts say so in their own docstrings |
| Input | 1-second 16kHz clips of the 12 known commands/wake word/unknown/silence | Common Voice or paired Wispr History audio+transcript |
| Split | Speaker-disjoint (same voice never in both train and validation) | Mozilla's official train/dev split, preserved as-is |
| Why it exists | The actual product feature | A sanity check on how far a from-scratch Turkish CTC model gets with public/personal data, useful context before trusting the classifier's numbers |

If you only care about the shipped feature, you want `prepare_dataset.py` →
`train.py` → `export_tflite.py`. The rest of this README covers both paths
since they share data-handling conventions.

## Command set

Defined in [`commands.v1.json`](commands.v1.json) — keep the label order
fixed once a model is on a device, since the trained model's output index
order follows it:

```
unknown, silence, wake, menu_open, back, wifi_scan, wifi_monitor,
bluetooth_scan, rfid_read, ir_send, errors_show, cancel
```

`wake` = "hey flipper"; the rest map to specific makeshift-flipper menu
actions (see the `phrases` field in the JSON for the exact Turkish phrase
list per label). `unknown` and `silence` are mandatory negative classes —
without them the model can't tell "not a command" from "a command I don't
recognize."

## Repository layout

```text
voice/
├── scripts/
│   ├── prepare_dataset.py            # validates voice/data/raw/, writes a manifest
│   ├── train.py                       # trains the command classifier (deployment target)
│   ├── export_tflite.py               # float -> full-int8 .tflite
│   ├── train_asr_smoke.py             # small CTC baseline smoke test
│   ├── train_asr_common_voice.py      # full CTC baseline on Common Voice
│   ├── import_common_voice_scripted.py       # Common Voice Scripted Speech -> manifest
│   ├── import_common_voice_spontaneous.py    # Common Voice Spontaneous Speech -> manifest
│   ├── build_quality_common_voice.py  # metadata-validated Common Voice subset
│   ├── export_wispr_pairs.py          # exports paired Wispr Flow History rows (see below)
│   ├── inspect_wispr_schema.py        # prints only schema/row counts, never transcripts
│   ├── inspect_wispr_history_stats.py # prints non-sensitive availability stats
│   ├── inspect_wispr_audio_format.py  # identifies audio container metadata
│   └── finalize_common_voice.ps1
├── commands.v1.json                   # tracked: the versioned label/phrase set
├── QUALITY_RECORDING_PROTOCOL.md      # tracked: the v2 controlled-recording protocol
├── data/                              # NOT tracked: all raw/imported/derived audio
└── artifacts/                         # NOT tracked: trained models
```

**What's tracked in git and what isn't:** only code and small config/docs
(`commands.v1.json`, the recording protocol) are tracked. All audio —
raw recordings, imported Common Voice clips, exported Wispr pairs, and
every trained model artifact — is gitignored. This is not just a size
concern: some of this data is personal voice recordings and must never be
published. Rebuild what you need locally with the commands below.

## Data contract (command classifier)

```text
voice/data/raw/<speaker>/<style>/<label>/<uuid>.wav
```

Example: `voice/data/raw/erdem/whisper/wifi_scan/001.wav`

- WAV, mono, 16-bit PCM, 16kHz.
- One command per recording, ~150ms of silence padding at start/end.
- At least 80 recordings per label per style, at least 8 distinct speakers.
- `whisper`-style recordings: natural whisper, 15–40cm from the mic.
- `unknown`: Turkish speech the model should *not* match to any command.
  `silence`: ambient room noise. Both are required to keep false-trigger
  rate down.

For a more controlled, higher-quality v2 protocol (same mic across
speakers, scripted sentences, explicit accept/reject criteria), see
[QUALITY_RECORDING_PROTOCOL.md](QUALITY_RECORDING_PROTOCOL.md) — target:
≥12 speakers × 80 sentences × 2 reads (~1,920 recordings), 8/2/2 speaker
split across train/dev/test so no speaker's voice crosses a split boundary.

## Training pipeline (command classifier — the deployment target)

From this directory, Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-train.txt

python scripts\prepare_dataset.py     # validates data/raw/, writes a manifest (no audio conversion)
python scripts\train.py               # speaker-disjoint split, writes artifacts/
python scripts\export_tflite.py       # float -> full-int8 .tflite
```

`train.py` performs a speaker-based split explicitly so the same person's
voice can never appear in both the training and evaluation sets — without
that, accuracy numbers would be inflated by the model partially recognizing
a specific voice rather than the command. Whisper-subset accuracy is
reported separately from normal-volume accuracy.

## Common Voice baseline path (research comparison, not deployed)

```powershell
# 1. Download & extract "Common Voice Spontaneous Speech -- Turkish" from
#    the Mozilla Data Collective, then build a manifest from its TSV:
python scripts\import_common_voice_spontaneous.py <extracted-archive-dir>

# Or, for the Scripted Speech variant (keeps Mozilla's official train/dev/test split):
python scripts\import_common_voice_scripted.py <extracted-archive-dir>

# 2. Optional: a conservative, metadata-filtered subset (bad text, implausible
#    duration/rate, duplicates, speaker overrepresentation -- not a noise judgment):
python scripts\build_quality_common_voice.py

# 3. Train the CTC baseline:
python scripts\train_asr_smoke.py             # small/fast sanity check
python scripts\train_asr_common_voice.py      # full run
python scripts\export_tflite.py
```

Keep the raw extracted archive under `voice/data/source/` (gitignored, not
committed). The importer scripts only accept audio/text pairs resolvable by
an explicit filename column in the archive's metadata — they never guess a
pairing by timestamp or ordering.

### Where the baseline stands

The current model is **v11** (2026-10-25): 63,955 parameters, a 1-D
convolution, a bidirectional GRU and a CTC character head over a 40-bin
log-mel spectrogram. It is published as a legacy research baseline at
[inviolus/DictarisASR](https://huggingface.co/inviolus/DictarisASR).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/asr-cer-dark.svg">
  <img alt="Character error rate of v9 and v11 on Common Voice and ISSAI test clips" src="docs/asr-cer-light.svg">
</picture>

Measured on 500 held-out clips per test set with `scripts/evaluate_asr.py`
(greedy decoding, silence padding):

| Model | Test set | CER | WER |
|---|---|---:|---:|
| v9 | Common Voice scripted | 49.0% | 99.9% |
| **v11** | Common Voice scripted | **45.6%** | 102.0% |
| v9 | ISSAI test | 50.1% | 99.1% |
| **v11** | ISSAI test | **46.3%** | 101.5% |

Nearly half the characters are still wrong and almost no whole word is right
(WER near 100%; above 100% means the model also inserts words). Example from
the Common Voice test set: "ikincisiyse kredi toplamının yarısını karşılıyor"
comes out as "irincisiyise kredi tokla mununyalısıya karşınıyor". This path
remains a research baseline, not a deployable model.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/asr-v11-loss-curve-dark.svg">
  <img alt="Training and validation loss over the 18 epochs of run v11" src="docs/asr-v11-loss-curve-light.svg">
</picture>

v11's validation loss fell from 55.21 to 51.66 in 18 epochs and its best
epoch was the last one, so it was still improving when the time ran out.
Training loss stays well above validation loss: the network is
**underfitting**. Its size, not the data, is the limit.

### Version history

Each run continued from the previous run's weights. Runs before v6 used
different validation subsets, so their losses are not comparable with the
later ones; v6, v8, v9 and v11 share the same 3,000 dev clips.

| Run | Date | Training data | Epochs | Best validation loss | CER, Common Voice |
|---|---|---|---:|---:|---:|
| Stage 2 | 2026-09-20 | 9,000 clips | 22 | 76.40 | 59.4% (older evaluator) |
| v3, v4 | 2026-09-20, 10-08 | up to 15,000 clips | 10, 3 | 64.46, 61.11 | n/m |
| v5 | 2026-10-09 | Common Voice, 50,000 clips | n/r | 58.58 | n/m |
| v6 | 2026-10-09 | Common Voice + ISSAI, 80,000 clips | 1 | 57.52 | n/m |
| v7 | 2026-10-10 | 41,338 clips | 5 | 60.36 | n/m |
| v8 | 2026-10-10 | Common Voice + ISSAI, 100,000 clips | 2 | 56.08 | n/m |
| v9 | 2026-10-10 | Common Voice + ISSAI, 60,000 clips | 5 | 55.27 | 49.0% |
| v10 | 2026-10 | stopped by hand after 1 epoch | 1 | 55.21 | n/m |
| **v11** | 2026-10-25 | Common Voice + ISSAI, 100,000 clips | 18 | **51.66** | **45.6%** |
| 2x width | 2026-11-07 | `ASR_WIDTH=2`, as a future teacher | 1 | 72.5 | stopped |
| pruned 0.75 | 2026-11-17 | v11 pruned to 38,375 parameters (`scripts/prune_asr.py`), then Common Voice + ISSAI + FLEURS tr ×4, 110,883 clips | 3 | 57.48 | 51.2% |

n/r: not recorded. n/m: not measured. v11 also moved to a shared front end
(`scripts/asr_shared.py`, `scripts/text_norm.py`) that pads with -80 dB
(silence) instead of 0. Clips whose transcript needs more CTC steps than the
audio provides (some ISSAI clips) are skipped, because they crash the CTC
loss.

**2026-11-07:** v11 underfits, so pruning it would make it worse. The script
now takes `ASR_WIDTH` (default 1, the unchanged v11 model) to build a wider
model as a teacher. A double-width run needed 143 minutes for one epoch on
the CPU next to two other trainings and was stopped; nothing from it is
published.

**2026-11-17:** the model was pruned anyway and trained on a new dataset, as a
measured experiment. `scripts/prune_asr.py` keeps the 75% most important
conv filters, GRU units and dense units by L1 weight (63,955 → 38,375 parameters,
40% fewer). It was trained for 3 epochs (about 4 CPU hours) on v11's data plus
[FLEURS](https://huggingface.co/datasets/google/fleurs) Turkish (CC BY 4.0, 2,526 training
clips repeated 4 times). Greedy CER on the same 500 clips per test set:

| Model | Parameters | Common Voice | ISSAI | FLEURS |
|---|---:|---:|---:|---:|
| v11 | 63,955 | 45.6% | 46.3% | 43.7% |
| pruned, before training | 38,375 | n/m | n/m | 85.7% |
| pruned 0.75, 3 epochs | 38,375 | 51.2% | 50.9% | 47.4% |

As expected for an underfitting model, the smaller one is 4-6 points worse; it was still
improving (validation loss 59.7 → 57.9 → 57.5), but epochs slowed from 36 to 117 minutes on
the shared CPU. Not published; v11 stays the baseline. The gap is smallest on FLEURS (3.7
points against 4.6 and 5.6), a small sign that the new data helped there.

#### DictarisASR v1.0 (Voice Hat A): Conv1D CTC for TFLite Micro, checked on the ESP32-P4 (2026-12-02 / 03)

The BiGRU v11 was stuck at 45.6% CER and needs recurrent ops that TFLite Micro does not run well. `scripts/train_asr_conv1d_gpu.py` trains a CTC network made only of 1D convolutions and depthwise-separable convolutions instead (`C=96`, `stride=2`, 176.8 KB full-int8, calibrated on real log-mel frames from the dev set). It is trained on 95,000 Turkish clips whose licences allow commercial use: Common Voice (CC0), ISSAI (MIT), FLEURS (CC BY 4.0) and MediaSpeech TR (CC BY 4.0).

On a real ESP32-P4 (rev v1.3, 360 MHz, ESP-IDF 5.3.5, `esp-tflite-micro` 1.4.2):

- File: 176.8 KB (`voice_c96_95k_ft_int8.tflite`)
- Arena: 44.9 KB
- Latency: 630.46 ms per 4.0 s of audio, 6.34 times faster than real time. It also runs
  next to VoxHOD-Offshore nano and Flâneur in one firmware of 312.5 KB.

On a real **ESP32-C6** (rev v0.2, 160 MHz single-core RISC-V, zero PSRAM, XIP Flash weights, `-O3`, boot free SRAM 449.5 KB, measured 2026-12-14 / 15):

| Model (full-int8) | Audio Window | Flash Size | Arena (Internal SRAM) | Free SRAM Left | **C6 Mean Latency** | **Real-Time Speed** |
|---|---|---:|---:|---:|---:|---:|
| **`DictarisASR c56`** (Pico/Small, PTQ) | 4.0 s (`200 f`) | **88.8 KB** (`90,944 B`) | **25.0 KB** (`25,596 B`) | **413.6 KB** | **908.11 ms** (`±0.01`) | **4.40× real-time** |
| **`DictarisASR c96`** (Flagship, PTQ) | 4.0 s (`200 f`) | **177.6 KB** (`181,856 B`) | **40.2 KB** (`41,116 B`) | **398.4 KB** | **2,482.50 ms** (`±0.01`) | **1.61× real-time** |
| **`DictarisASR v2 c96 QAT`** (Native QAT) | 8.0 s (`400 f`) | **165.3 KB** (`169,240 B`) | **68.4 KB** | **370.4 KB** | **5,051.28 ms** | **1.58× real-time** |
| **`DictarisASR v2.5 Large QAT`** (Native QAT) | 8.0 s (`400 f`) | **261.1 KB** (`267,384 B`) | **89.9 KB** | **348.9 KB** | **8,777.84 ms** | **0.91× real-time** |

`v2 c96 QAT` runs **1.58× faster than real-time on a PSRAM-less ESP32-C6** (`8.0 s` window, `370.4 KB` SRAM free), while `v2.5 Large QAT` runs at `0.91×` real-time on C6 (best suited to ESP32-P4 or ESP32-S3).

On a real **ESP32-S3** (rev v0.2, 240 MHz Xtensa LX7, PIE SIMD, 2 MB Quad PSRAM, `-O3`, measured 2026-12-20):

| Model (full-int8) | Audio Window | Flash Size | Arena (PSRAM) | **S3 Mean Latency** | **Real-Time Speed** | Speedup vs C6 |
|---|---|---:|---:|---:|---:|---:|
| **`DictarisASR c56`** (Pico/Small, PTQ) | 4.0 s (`200 f`) | **88.8 KB** (`90,944 B`) | **41.5 KB** (`42,524 B`) | **544.39 ms** | **7.35× real-time** | **1.67×** |
| **`DictarisASR v2 c96 QAT`** (Native QAT) | 8.0 s (`400 f`) | **165.3 KB** (`169,304 B`) | **89.7 KB** (`91,852 B`) | **3,097.07 ms** | **2.58× real-time** | **1.63×** |
| **`DictarisASR v2.5 Large QAT`** (Native QAT) | 8.0 s (`400 f`) | **261.1 KB** (`267,320 B`) | **123.3 KB** (`126,220 B`) | **5,498.13 ms** | **1.46× real-time** | **1.60×** |

All three DictarisASR models — including the **261.1 KB `v2.5 Large QAT` champion** (`1.46×` RT) — run **faster than real-time on ESP32-S3**.

Verified again on **ESP32-S3 N16R8** (`16 MB` Flash, `8 MB` Octal PSRAM, `esp-tflite-micro 1.4.4`, `esp-nn 1.6.0`, measured 2026-12-21): `c56` **`541.30 ms` (`7.39× RT`)**, `c96 QAT` **`3,063.69 ms` (`2.61× RT`)**, and `v2.5 Large QAT` **`5,416.72 ms` (`1.48× RT`)** with identical PSRAM arenas (`41.5 / 89.7 / 123.3 KB`).

CER on the held-out test sets (trained on the 95k clips, `stride=2`, full-int8 calibrated on
real dev log-mels):

| Model (on HF) | Size (int8) | FLEURS float / int8 | Common Voice float / int8 | MediaSpeech TR float / int8 | Notes |
|---|---:|---:|---:|---:|---|
| **`v2.5 Large QAT`** (`C=128`, `scripts/qat_asr.py` `Conv1D→Conv2D` native QAT) | **`261.1 KB`** | `24.52%` / **`26.06%`** | `29.58%` / **`30.05%`** | `30.68%` / **`32.29%`** | **New all-time full-int8 champion** (−1.56 to −1.70 CER pts & −11.5 KB vs PTQ!) |
| **`v2 Flagship c96 QAT`** (`C=96`, `scripts/qat_asr.py` native QAT) | **`165.3 KB`** | `28.42%` / **`29.75%`** | `33.15%` / **`33.42%`** | `34.60%` / **`35.96%`** | **Sub-30% FLEURS full-int8 at 165.3 KB** (−1.25 to −1.28 CER pts vs PTQ!) |
| v2.5 Large (`C=128` bottleneck, `ReLU6`, InterCTC 0.3, `--no-aug`, PTQ) | 272.6 KB | 24.52% / 27.76% | 29.58% / 31.68% | 30.68% / 33.85% | previous PTQ champion (kept) |
| v2.5 Mid (`C=112` bottleneck, `ReLU6`, InterCTC 0.3) | 221.9 KB | 27.05% / 29.69% | 31.98% / 33.44% | 33.00% / 35.82% | |
| v2 Flagship (`C=96` bottleneck, `ReLU6`, InterCTC 0.3, `--no-aug`) | 176.9 KB | 28.42% / 31.03% | 33.15% / 34.69% | 34.60% / 37.21% | measured on the ESP32-P4 (630.5 ms per 4 s, 44.9 KB arena) |
| v2 Slim (`C=80` bottleneck, `ReLU6`, InterCTC 0.3) | 137.4 KB | 30.82% / 33.07% | 35.81% / 37.16% | 37.15% / 39.71% | 2.25 points better than the depthwise-separable model of about the same size (35.32%) |
| v1.0 (`C=96` bottleneck, `ReLU`) | 176.8 KB | 28.74% / 31.72% | 34.09% / 36.35% | 34.94% / 38.21% | 31.57% on FLEURS with a `tr_50k` beam search |
| Pico (`C=64` depthwise-separable, `ReLU6`) | 84.7 KB | 38.70% / 40.52% | 44.06% / 45.13% | 44.35% / 46.25% | under 100 KB; slightly below v11's 45.6% on Common Voice |

InterCTC adds a CTC loss on an intermediate layer during training only, so the exported file
does not grow. `--no-aug` is a final low-learning-rate phase without augmentation.

- **Stride:** at `stride=4` (40 ms per frame) dev CER collapses to 48.88%, because fast
  Turkish syllables leave too few CTC steps per character. `stride=2` (20 ms per frame) stays
  the default.
- **Bottleneck against depthwise-separable (2026-12-04 / 05):** at the same size, the dilated
  bottleneck block (`dwsep=0`, 16 `ReLU6` activations) is about 2.2 CER points better than a
  single-pointwise depthwise-separable block (`dwsep=1`, 7 activations): `C=80` at 137.4 KB
  gives 33.07%, `C=96` depthwise-separable at 133.7 KB gives 35.32%. Adding `ReLU6`, InterCTC
  and the `--no-aug` phase improved both float and full-int8 CER on every test set.

```python
from huggingface_hub import hf_hub_download

cfg = hf_hub_download("inviolus/DictarisASR", "config.json")
model = hf_hub_download("inviolus/DictarisASR", "dictaris_v25_large_c128_int8.tflite")
```

### Roadmap

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/roadmap-asr-dark.svg">
  <img alt="ASR roadmap: next steps, this week and later, each with its gate" src="docs/roadmap-asr-light.svg">
</picture>

Rule: **the device model does not grow.** A wider model may only serve as a
teacher for a small one.

| Step | Why | Gate | Status |
|---|---|---|---|
| Move the CTC baseline to the GPU (WSL2) and to a Conv1D model for TFLite Micro | v11 BiGRU was underfitting and too slow on CPU | CER below 40% on test sets, real MCU verification | **done 2026-12-03:** DictarisASR v1.0 (`176.8 KB` full-int8, `630.5 ms / 4 s` on ESP32-P4) reaches 28.74% float / 31.72% int8 on FLEURS TR and 34.09% float on Common Voice |
| Train a wider teacher, distill into a tiny student | Push full-int8 FLEURS CER below 25% | Student beats `c96_95k_ft` at ≤180 KB | planned |
| Record the command dataset and train the command classifier | That model, not this baseline, is the deployment target | The acceptance threshold below | open |

### Wispr Flow History (personal data, opt-in, local-only)

`export_wispr_pairs.py` can pull paired WAV/transcript rows out of a local
[Wispr Flow](https://wisprflow.ai/) History SQLite database (opened
strictly read-only) as an additional personal-voice data source:

```powershell
python scripts\inspect_wispr_schema.py <path-to-History.db>          # schema + row counts only
python scripts\inspect_wispr_history_stats.py <path-to-History.db>   # non-sensitive availability stats
python scripts\export_wispr_pairs.py <path-to-History.db> --output data\wispr
```

The `inspect_*` scripts deliberately print only schema/counts/format
metadata — never transcript content — so you can sanity-check a database
without a second script accidentally leaking its contents to a terminal
that might get pasted somewhere. `export_wispr_pairs.py` only emits rows
where the WAV blob and transcript come from the *same* History row (never
inferred by matching nearby timestamps). None of this is your data to run
against someone else's device — it's designed for exporting your own
local history.

## Acceptance threshold (command classifier)

Before integration into any firmware, on a held-out set recorded by
speakers not in training:

- Whisper command accuracy: ≥ 85%
- Normal-volume command accuracy: ≥ 92%
- `unknown`/`silence` false-accept rate: ≤ 2%

A model that doesn't clear this bar does not get added to firmware. Open
Turkish general-speech corpora (Common Voice) can help pretraining/
background diversity, but do not substitute for actual whispered recordings
of the target commands — that's why the two paths in this repo stay separate.

## Third-party datasets and licenses

None of this audio is redistributed in this repository; each source keeps
its own license, and attribution is required where the license says so.

| Dataset | Role here | License | Source |
|---|---|---|---|
| Mozilla Common Voice, Turkish (Scripted and Spontaneous Speech) | CTC baseline training and evaluation | CC0 | [Mozilla Data Collective](https://datacollective.mozillafoundation.org/) |
| Multilingual Spoken Words Corpus (MSWC), Turkish | Candidate `unknown` class: 75,097 one-second clips of 2,965 words | CC BY 4.0 | [MLCommons/ml_spoken_words](https://huggingface.co/datasets/MLCommons/ml_spoken_words) |
| Turkish Speech Command Dataset, Murat Kurtkaya (2021) | Candidate `unknown` class and command words: 26,484 one-second clips of 14 words, including "iptal" (1,952 clips, the `cancel` command itself), "geri" (1,880) and "aç" (1,955) | **CC BY-NC-SA 4.0** | [Kaggle](https://www.kaggle.com/datasets/muratkurtkaya/turkish-speech-command-dataset) |
| FLEURS, Turkish (tr_tr), Google | CTC training & evaluation (`DictarisASR v1.0`) | CC BY 4.0 | [google/fleurs](https://huggingface.co/datasets/google/fleurs) |
| MediaSpeech, Turkish (tr) | CTC training & out-of-domain evaluation (`DictarisASR v1.0`) | CC BY 4.0 | [OpenSLR 108](https://www.openslr.org/108/) |
| ISSAI Turkish Speech Corpus | CTC training & candidate background speech: 218 hours | MIT | [issai/Turkish_Speech_Corpus](https://huggingface.co/datasets/issai/Turkish_Speech_Corpus) |

Common Voice and a subset of ISSAI (59,436 clips) have been used for the CTC
baseline; MSWC and the Turkish Speech Command Dataset are downloaded locally
as candidates for the command classifier. Apart from
"iptal", none of them contains the command phrases themselves ("menü",
"tara", "izle", "oku", "gönder" and "göster" do not occur in MSWC at all),
and none contains whispered speech, so they do not replace recording the
commands.

A model trained with the Turkish Speech Command Dataset would be bound by
its non-commercial, share-alike terms; see [MODEL_LICENSE.md](MODEL_LICENSE.md).

## Related repositories

- [makeshift-flipper](https://github.com/ErdemWilkinson/makeshift-flipper) —
  the ESP32-C6 handheld firmware project this model was originally scoped for
- [InviolusOCR](https://github.com/ErdemWilkinson/InviolusOCR) —
  the sibling TinyML pipeline (offline Turkish line OCR), split out for the
  same reason (separate concern, separate dataset)

## License

Code in this repository is released under the [MIT License](LICENSE). Datasets are not part of the repository and keep their own licenses.

Trained model files are not covered by the MIT License; see
[MODEL_LICENSE.md](MODEL_LICENSE.md) and
[Third-party datasets and licenses](#third-party-datasets-and-licenses).
