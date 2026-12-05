"""Train an IMU + heart/PPG model on the HIFD dataset.

HIFD files are arranged as:
    hifd/subject_01/fall/*.mat
    hifd/subject_01/non-fall/*.mat

The model input is 100 samples x 7 channels at 50 Hz:
ax, ay, az, droll, dpitch, dyaw, heart

This is a research prototype. Before deployment, make sure the `heart`
channel has the same meaning and scale as the SparkFun sensor stream.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

CHANNELS = ["ax", "ay", "az", "droll", "dpitch", "dyaw", "heart"]
WINDOW = 100
STEP = 50


def load_windows(root):
    windows, labels, subjects = [], [], []
    root = Path(root)
    for subject_dir in sorted(root.glob("subject_*")):
        subject = subject_dir.name
        for label_name, label in (("non-fall", 0), ("fall", 1)):
            for path in sorted((subject_dir / label_name).glob("*.mat")):
                raw = loadmat(path)
                arrays = [np.asarray(raw[name]).reshape(-1) for name in CHANNELS]
                length = min(map(len, arrays))
                values = np.stack([a[:length] for a in arrays], axis=1)
                values = values.astype(np.float32)
                for start in range(0, max(0, length - WINDOW + 1), STEP):
                    windows.append(values[start:start + WINDOW])
                    labels.append(label)
                    subjects.append(subject)
    if not windows:
        raise RuntimeError(f"No HIFD .mat files found below {root}")
    return np.asarray(windows), np.asarray(labels), np.asarray(subjects)


class HIFDNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(7, 16, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2))


def run_epoch(model, loader, criterion, optimizer, device):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if training:
            optimizer.zero_grad()
        loss = criterion(model(x), y)
        if training:
            loss.backward()
            optimizer.step()
        total += loss.item()
    return total / max(1, len(loader))


def evaluate(model, loader, device):
    model.eval()
    predicted, actual = [], []
    with torch.no_grad():
        for x, y in loader:
            predicted.extend(model(x.to(device)).argmax(1).cpu().numpy())
            actual.extend(y.numpy())
    print(classification_report(actual, predicted,
                                target_names=["normal", "fall"],
                                zero_division=0))
    print(confusion_matrix(actual, predicted))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="imu/hifd_imu_ppg_model.pth")
    parser.add_argument("--test-subjects", nargs="+", default=["subject_20", "subject_21"])
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()

    x, y, subjects = load_windows(args.data)
    train_mask = ~np.isin(subjects, args.test_subjects)
    test_mask = ~train_mask
    if not test_mask.any():
        raise ValueError("None of --test-subjects were found in the dataset")

    # Fit normalization on training subjects only, then apply it to both sets.
    mean = x[train_mask].reshape(-1, 7).mean(axis=0)
    std = x[train_mask].reshape(-1, 7).std(axis=0)
    std[std < 1e-6] = 1.0
    x = (x - mean) / std

    train = TensorDataset(torch.from_numpy(x[train_mask]).float(), torch.from_numpy(y[train_mask]).long())
    test = TensorDataset(torch.from_numpy(x[test_mask]).float(), torch.from_numpy(y[test_mask]).long())
    train_loader = DataLoader(train, batch_size=64, shuffle=True)
    test_loader = DataLoader(test, batch_size=64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HIFDNet().to(device)
    counts = np.bincount(y[train_mask], minlength=2)
    weights = torch.tensor(len(train) / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(args.epochs):
        loss = run_epoch(model, train_loader, criterion, optimizer, device)
        print(f"epoch {epoch + 1:02d}/{args.epochs} loss={loss:.4f}")
    print("Held-out-subject evaluation:")
    evaluate(model, test_loader, device)
    torch.save({"model_state": model.state_dict(), "mean": mean, "std": std,
                "channels": CHANNELS, "window": WINDOW, "sample_rate": 50}, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
