"""Achoo Bot - YAMNet batch evaluation (stereo bug fixed).

Folder layout:  audio/sneeze/*.wav  audio/cough/*.wav  audio/speech/*.wav  audio/silence/*.wav

Usage:  python evaluate_audio.py [--audio-dir audio] [--threshold 0.25]

Fixes versus the first version:
  * integer audio is scaled to [-1, 1] BEFORE mixing stereo to mono
    (the old order skipped scaling for stereo files and then hard-clipped them)
  * clips shorter than YAMNet's minimum window are zero-padded, not dropped
  * exact class names (Sneeze, Cough, Speech, Silence) instead of substrings
  * extra diagnostic columns (channels, dtype, peak level, time of best frame)
  * failures are written to the CSV instead of only printed
"""
import argparse
import csv
from math import gcd
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from scipy.io import wavfile
from scipy.signal import resample_poly

CATEGORIES = ["sneeze", "cough", "speech", "silence"]
TARGET_RATE = 16000
MIN_SAMPLES = 15600            # YAMNet needs ~0.975 s for a single frame
HOP_SECONDS = 0.48

parser = argparse.ArgumentParser()
parser.add_argument("--audio-dir", default="audio")
parser.add_argument("--output", default="audio_evaluation_results.csv")
parser.add_argument("--threshold", type=float, default=0.25,
                    help="sneeze_maximum needed to count as detected in the summary")
args = parser.parse_args()


def prepare_audio(audio, sample_rate):
    # 1. scale integers to [-1, 1] FIRST
    if np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        if info.min < 0:
            audio = audio.astype(np.float32) / max(abs(info.min), info.max)
        else:                                   # unsigned 8-bit WAV
            mid = (info.max + 1) / 2
            audio = (audio.astype(np.float32) - mid) / mid
    else:
        audio = audio.astype(np.float32)

    # 2. THEN mix down to mono
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    # 3. resample to 16 kHz
    if sample_rate != TARGET_RATE:
        divisor = gcd(sample_rate, TARGET_RATE)
        audio = resample_poly(audio, TARGET_RATE // divisor, sample_rate // divisor)

    audio = np.clip(audio, -1.0, 1.0).astype(np.float32)

    # 4. pad very short clips so YAMNet returns at least one frame
    padded = False
    if len(audio) < MIN_SAMPLES:
        audio = np.pad(audio, (0, MIN_SAMPLES - len(audio)))
        padded = True
    return audio, padded


print("Loading YAMNet...")
yamnet = hub.load("https://tfhub.dev/google/yamnet/1")
with open(yamnet.class_map_path().numpy().decode("utf-8"), encoding="utf-8") as file:
    class_names = [row["display_name"] for row in csv.DictReader(file)]
index = {name: class_names.index(name) for name in ("Sneeze", "Cough", "Speech", "Silence")}

rows = []
for category in CATEGORIES:
    folder = Path(args.audio_dir) / category
    if not folder.exists():
        print(f"WARNING: missing folder {folder}")
        continue

    files = sorted(folder.glob("*.wav"))
    print(f"\n{category.upper()}: {len(files)} files")

    for path in files:
        row = {"filename": path.name, "actual_category": category, "status": "ok"}
        try:
            rate, raw = wavfile.read(path)
            row.update(channels=1 if raw.ndim == 1 else raw.shape[1],
                       dtype=str(raw.dtype), sample_rate=rate)

            audio, padded = prepare_audio(raw, rate)
            row.update(duration_s=round(len(audio) / TARGET_RATE, 2),
                       peak_level=round(float(np.abs(audio).max()), 4))
            if padded:
                row["status"] = "padded (clip shorter than 0.975 s)"

            scores = yamnet(tf.constant(audio))[0].numpy()
            mean_scores = scores.mean(axis=0)
            top = np.argsort(mean_scores)[::-1][:5]

            row.update(top_prediction=class_names[top[0]],
                       top_score=float(mean_scores[top[0]]))
            for key in ("sneeze", "cough", "speech", "silence"):
                column = scores[:, index[key.capitalize()]]
                row[f"{key}_average"] = float(column.mean())
                row[f"{key}_maximum"] = float(column.max())
            best = int(np.argmax(scores[:, index["Sneeze"]]))
            row["sneeze_best_time_s"] = round(best * HOP_SECONDS + 0.48, 2)
            row["cough_at_sneeze_peak"] = float(scores[best, index["Cough"]])
            row["top_5_predictions"] = " | ".join(
                f"{class_names[i]} ({mean_scores[i]:.4f})" for i in top)

            print(f"  {path.name}: sneeze_max={row['sneeze_maximum']:.3f} "
                  f"cough_max={row['cough_maximum']:.3f} peak={row['peak_level']}")
        except Exception as error:      # noqa: BLE001
            row["status"] = f"FAILED: {error}"
            print(f"  {path.name}: FAILED - {error}")
        rows.append(row)

if not rows:
    raise SystemExit("No recordings found.")

fields = ["filename", "actual_category", "status", "channels", "dtype", "sample_rate",
          "duration_s", "peak_level", "top_prediction", "top_score",
          "sneeze_average", "sneeze_maximum", "sneeze_best_time_s", "cough_at_sneeze_peak",
          "cough_average", "cough_maximum", "speech_average", "speech_maximum",
          "silence_average", "silence_maximum", "top_5_predictions"]
with open(args.output, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved {len(rows)} rows to {args.output}")
print(f"\nDetections at sneeze_maximum >= {args.threshold}:")
for category in CATEGORIES:
    group = [r for r in rows if r["actual_category"] == category and "sneeze_maximum" in r]
    hits = sum(1 for r in group if r["sneeze_maximum"] >= args.threshold)
    print(f"  {category:8s}: {hits}/{len(group)} flagged as sneeze")
print("\nGood threshold = most 'sneeze' clips flagged, few of the others.")
print("Check any file with peak_level == 1.0 (clipped) or status != ok.")
