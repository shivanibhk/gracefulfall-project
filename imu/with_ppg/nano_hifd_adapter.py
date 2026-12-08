"""Convert Nano IMU + MAX30101 IR packets into HIFD model windows."""

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

from imu.with_ppg.train_hifd import HIFDNet


class NanoHIFDAdapter:
    """Preprocess timestamped Nano packets and run the trained HIFD model.

    IMU rows are `(device_ms, ax, ay, az, gx, gy, gz)`.
    PPG rows are the CSV values from BLE UUID 2A57; `irLed` is field 5.
    """

    def __init__(self, checkpoint_path, device="cpu"):
        self.device = torch.device(device)
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )
        self.model = HIFDNet().to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.mean = np.asarray(checkpoint["mean"], dtype=np.float32)
        self.std = np.asarray(checkpoint["std"], dtype=np.float32)
        self.std[self.std < 1e-6] = 1.0

    @staticmethod
    def _uniform(rows, columns, end_ms):
        rows = sorted(rows, key=lambda row: row[0])
        times = np.asarray([row[0] for row in rows], dtype=np.float64)
        values = np.asarray(
            [[row[i] for i in columns] for row in rows], dtype=np.float32
        )
        target = np.linspace(end_ms - 1980.0, end_ms, 100)
        result = np.column_stack(
            [np.interp(target, times, values[:, i]) for i in range(values.shape[1])]
        )
        return target, result

    @staticmethod
    def _remove_gravity(acceleration):
        # HIFD acceleration is approximately gravity-removed. For a short
        # offline/live window, high-pass filtering is a practical approximation.
        if len(acceleration) < 25:
            return acceleration
        sos = butter(2, 0.25, btype="highpass", fs=50.0, output="sos")
        return sosfiltfilt(sos, acceleration, axis=0).astype(np.float32)

    def make_window(self, imu_rows, ppg_rows):
        if len(imu_rows) < 2 or len(ppg_rows) < 2:
            return None
        end_ms = imu_rows[-1][0]
        if end_ms - imu_rows[0][0] < 1900:
            return None
        if end_ms - ppg_rows[0][0] < 1900:
            return None

        _, imu = self._uniform(imu_rows, [1, 2, 3, 4, 5, 6], end_ms)
        _, ppg = self._uniform(ppg_rows, [5], end_ms)

        features = np.column_stack(
            [
                self._remove_gravity(imu[:, :3]),
                imu[:, 3:6],
                ppg[:, 0],
            ]
        )

        # The MAX30101 baseline differs from HIFD's stored heart channel.
        # Preserve its pulsatile shape, then place it in the HIFD channel scale.
        heart = features[:, 6]
        heart = (heart - np.median(heart)) / (np.std(heart) + 1e-6)
        features[:, 6] = heart * self.std[6] + self.mean[6]

        features = (features - self.mean) / self.std
        return features.astype(np.float32)

    def predict(self, imu_rows, ppg_rows):
        window = self.make_window(imu_rows, ppg_rows)
        if window is None:
            return None
        tensor = torch.from_numpy(window[None]).to(self.device)
        with torch.no_grad():
            probability = torch.softmax(self.model(tensor), dim=1)[0, 1].item()
        return {"fall_probability": probability, "usable": True}
