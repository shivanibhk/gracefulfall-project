import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

# SisFall raw-to-physical conversion constants (ADXL345 +/-16g 13-bit, ITG3200 +/-2000dps 16-bit)
ADXL345_SCALE_G = (2.0 * 16.0) / (2**13)
ITG3200_SCALE_DPS = (2.0 * 2000.0) / (2**16)

WINDOW_SIZE = 100  # 2 seconds at 50 Hz
STEP_SIZE = 50


def extract_6_features(window):
    """
    Matches the exact O(1)-memory feature computation on Arduino Nano.
    window shape: (N, 6) -> [ax, ay, az (g), gx, gy, gz (deg/s)]
    """
    acc = window[:, :3]
    gyro = window[:, 3:6]

    acc_mag = np.linalg.norm(acc, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)

    before = acc[:20].mean(axis=0)
    after = acc[-20:].mean(axis=0)
    denom = np.linalg.norm(before) * np.linalg.norm(after)
    if denom > 1e-6:
        cos_theta = np.clip(np.dot(before, after) / denom, -1.0, 1.0)
        orient_deg = float(np.degrees(np.arccos(cos_theta)))
    else:
        orient_deg = 0.0

    return np.array(
        [
            float(acc_mag.min()),
            float(acc_mag.max()),
            float(acc_mag.mean()),
            float(acc_mag.std()),
            float(gyro_mag.max()),
            orient_deg,
        ],
        dtype=np.float32,
    )


def load_sisfall_features(sisfall_dir):
    X, y = [], []
    txt_files = list(Path(sisfall_dir).rglob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found under {sisfall_dir}")

    for path in txt_files:
        name = path.name.upper()
        if name.startswith("F"):
            label = 1
        elif name.startswith("D"):
            label = 0
        else:
            continue

        rows = []
        with path.open("r") as f:
            for line in f:
                cleaned = line.strip().rstrip(";")
                if not cleaned:
                    continue
                parts = cleaned.split(",")
                if len(parts) < 6:
                    continue
                vals = [float(p) for p in parts[:6]]
                rows.append(
                    [
                        vals[0] * ADXL345_SCALE_G,
                        vals[1] * ADXL345_SCALE_G,
                        vals[2] * ADXL345_SCALE_G,
                        vals[3] * ITG3200_SCALE_DPS,
                        vals[4] * ITG3200_SCALE_DPS,
                        vals[5] * ITG3200_SCALE_DPS,
                    ]
                )

        if len(rows) < WINDOW_SIZE * 4:
            continue

        # Downsample 200 Hz -> 50 Hz
        data_50hz = np.asarray(rows[::4], dtype=np.float32)

        for start in range(0, len(data_50hz) - WINDOW_SIZE + 1, STEP_SIZE):
            win = data_50hz[start : start + WINDOW_SIZE]
            X.append(extract_6_features(win))
            y.append(label)

    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def make_synthetic_dataset(n_samples=1000):
    rng = np.random.default_rng(42)
    X, y = [], []
    for _ in range(n_samples // 2):
        # ADL: stable ~1g, low gyro, small tilt
        X.append(
            [
                rng.uniform(0.75, 0.95),
                rng.uniform(1.05, 1.55),
                rng.uniform(0.95, 1.05),
                rng.uniform(0.02, 0.15),
                rng.uniform(10.0, 90.0),
                rng.uniform(0.0, 25.0),
            ]
        )
        y.append(0.0)
        # Fall: low min, high impact, high gyro, large tilt
        X.append(
            [
                rng.uniform(0.15, 0.60),
                rng.uniform(1.90, 4.50),
                rng.uniform(0.85, 1.25),
                rng.uniform(0.25, 0.80),
                rng.uniform(140.0, 450.0),
                rng.uniform(50.0, 120.0),
            ]
        )
        y.append(1.0)
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


class TinyFallMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(6, 16)
        self.fc2 = nn.Linear(16, 1)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x))).squeeze(-1)


def export_cpp_header(model, mean, std, output_path):
    w1 = model.fc1.weight.detach().cpu().numpy()  # (16, 6)
    b1 = model.fc1.bias.detach().cpu().numpy()    # (16,)
    w2 = model.fc2.weight.detach().cpu().numpy().reshape(-1)  # (16,)
    b2 = float(model.fc2.bias.detach().cpu().item())

    def fmt_1d(arr):
        return ", ".join(f"{v:.6f}f" for v in arr)

    w1_rows = ",\n".join(f"    {{{fmt_1d(row)}}}" for row in w1)

    header = f"""#ifndef TINY_MODEL_H
#define TINY_MODEL_H

#include <math.h>

// Auto-generated Pipeline D Tiny MLP (6 -> 16 -> 1)
// Features: [accel_min, accel_max, accel_mean, accel_std, gyro_max, orientation_change_deg]

static const float FEATURE_MEAN[6] = {{{fmt_1d(mean)}}};
static const float FEATURE_STD[6]  = {{{fmt_1d(std)}}};

static const float W1[16][6] = {{
{w1_rows}
}};

static const float B1[16] = {{{fmt_1d(b1)}}};
static const float W2[16] = {{{fmt_1d(w2)}}};
static const float B2     = {b2:.6f}f;

static inline float run_pipeline_d(const float raw_features[6]) {{
  float x[6];
  for (int j = 0; j < 6; j++) {{
    x[j] = (raw_features[j] - FEATURE_MEAN[j]) / FEATURE_STD[j];
  }}

  float logit = B2;
  for (int i = 0; i < 16; i++) {{
    float h = B1[i];
    for (int j = 0; j < 6; j++) {{
      h += W1[i][j] * x[j];
    }}
    if (h > 0.0f) {{
      logit += W2[i] * h;
    }}
  }}
  return 1.0f / (1.0f + expf(-logit));
}}

#endif  // TINY_MODEL_H
"""
    Path(output_path).write_text(header)
    print(f"Exported C++ header to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Train & export Pipeline D Tiny MLP.")
    parser.add_argument("--sisfall-dir", default=None, help="Path to SisFall dataset root")
    parser.add_argument("--synthetic", action="store_true", help="Train on synthetic data")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--output-header", default="arduino/tiny_model.h")
    args = parser.parse_args()

    if args.synthetic or not args.sisfall_dir:
        print("Generating synthetic training data...")
        X, y = make_synthetic_dataset(2000)
    else:
        print(f"Loading SisFall dataset from {args.sisfall_dir}...")
        X, y = load_sisfall_features(args.sisfall_dir)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    mean = X_train.mean(axis=0)
    std = np.where(X_train.std(axis=0) < 1e-6, 1.0, X_train.std(axis=0))

    X_train_n = torch.tensor((X_train - mean) / std, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_val_n = torch.tensor((X_val - mean) / std, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)

    pos_weight = torch.tensor([(y_train == 0).sum() / max((y_train == 1).sum(), 1)])
    model = TinyFallMLP()
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X_train_n), y_train_t)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                probs = torch.sigmoid(model(X_val_n))
                preds = (probs >= 0.5).float()
                acc = (preds == y_val_t).float().mean().item()
            print(f"Epoch {epoch:02d}/{args.epochs} | loss={loss.item():.4f} | val_acc={acc:.3f}")

    Path(args.output_header).parent.mkdir(parents=True, exist_ok=True)
    export_cpp_header(model, mean, std, args.output_header)


if __name__ == "__main__":
    main()