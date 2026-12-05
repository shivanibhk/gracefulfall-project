# Pipeline C: IMU CNN + Heuristic on Mac
# Used when audio is unavailable or degraded, while BLE IMU is healthy.

import argparse
import asyncio
import csv
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import torch
from bleak import BleakClient, BleakScanner

from detectors.imu_detector import predict_imu
from imu.imu_model import FallDetectorNN
from sensors.imu_stream import IMUBuffer

CHAR_UUID = "00002A56-0000-1000-8000-00805f9b34fb"

IMU_WINDOW_SAMPLES = 100
INFERENCE_EVERY_N_SAMPLES = 5

FALL_THRESHOLD = 0.80
REQUIRED_HIGH_PREDICTIONS = 2
ALERT_COOLDOWN_SECONDS = 5.0

# BLE network degradation thresholds
STALE_BLE_TIMEOUT_S = 1.5
MIN_HEALTHY_RATE_HZ = 20.0
MAX_HEALTHY_GAP_MS = 300.0


class CSVLogger:
    def __init__(self, path, fieldnames):
        self.file = Path(path).open("w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=fieldnames)
        self.writer.writeheader()

    def write(self, row):
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()


class IMUAlertPolicy:
    def __init__(self):
        self.high_prediction_count = 0
        self.last_alert_time = -float("inf")

    def update(self, fall_probability, fall_signature):
        if fall_probability >= FALL_THRESHOLD and fall_signature:
            self.high_prediction_count += 1
        else:
            self.high_prediction_count = 0

        now = time.monotonic()
        cooldown_complete = (now - self.last_alert_time) >= ALERT_COOLDOWN_SECONDS
        alert = (
            self.high_prediction_count >= REQUIRED_HIGH_PREDICTIONS
            and cooldown_complete
        )
        if alert:
            self.last_alert_time = now
            self.high_prediction_count = 0
        return alert


class BLEHealthMonitor:
    """Tracks live BLE staleness, sliding-window rate, and packet timestamp gaps."""

    def __init__(self, window_len=50):
        self.recent_device_ts = deque(maxlen=window_len)
        self.recent_gaps_ms = deque(maxlen=window_len)
        self.last_packet_monotonic = None
        self.disconnected = False

    def on_packet(self, device_timestamp_ms):
        now = time.monotonic()
        self.last_packet_monotonic = now
        if self.recent_device_ts:
            gap = device_timestamp_ms - self.recent_device_ts[-1]
            if gap >= 0:
                self.recent_gaps_ms.append(gap)
        self.recent_device_ts.append(device_timestamp_ms)

    def on_disconnect(self, _client):
        self.disconnected = True

    def recent_rate_hz(self):
        if len(self.recent_device_ts) < 2:
            return 0.0
        dt_ms = self.recent_device_ts[-1] - self.recent_device_ts[0]
        if dt_ms <= 0:
            return 0.0
        return (len(self.recent_device_ts) - 1) / (dt_ms / 1000.0)

    def max_recent_gap_ms(self):
        return max(self.recent_gaps_ms) if self.recent_gaps_ms else 0.0

    def status(self):
        if self.disconnected:
            return "disconnected"
        if self.last_packet_monotonic is None:
            return "waiting"
        if (time.monotonic() - self.last_packet_monotonic) > STALE_BLE_TIMEOUT_S:
            return "stale"
        rate = self.recent_rate_hz()
        max_gap = self.max_recent_gap_ms()
        if (len(self.recent_device_ts) >= 10 and rate < MIN_HEALTHY_RATE_HZ) or (
            max_gap > MAX_HEALTHY_GAP_MS
        ):
            return "lagged"
        return "nominal"


def load_imu_model(path):
    model = FallDetectorNN()
    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        checkpoint = checkpoint["model_state"]
    model.load_state_dict(checkpoint)
    model.eval()
    return model


async def find_nano():
    print("Scanning for NanoBLE...")
    discovered = await BleakScanner.discover(timeout=15, return_adv=True)
    for _, (device, adv) in discovered.items():
        if (device.name or "") == "NanoBLE" or (adv.local_name or "") == "NanoBLE":
            return device
    return None


async def run_pipeline(duration, model_path, output_path, imu_log_path=None):
    print("Loading IMU model...")
    imu_model = load_imu_model(model_path)

    inf_logger = CSVLogger(
        output_path,
        [
            "host_timestamp",
            "pipeline",
            "inference_number",
            "ble_status",
            "recent_rate_hz",
            "max_gap_ms",
            "adl_probability",
            "fall_probability",
            "fall_signature",
            "inference_ms",
            "decision",
            "alert",
        ],
    )
    imu_logger = (
        CSVLogger(
            imu_log_path,
            ["host_timestamp", "device_timestamp_ms", "ax", "ay", "az", "gx", "gy", "gz"],
        )
        if imu_log_path
        else None
    )

    health = BLEHealthMonitor()
    alert_policy = IMUAlertPolicy()

    def on_sample(row):
        health.on_packet(row["device_timestamp_ms"])
        if imu_logger is not None:
            imu_logger.write(
                {"host_timestamp": datetime.now(timezone.utc).isoformat(), **row}
            )

    imu_buffer = IMUBuffer(window_size=IMU_WINDOW_SAMPLES, sample_logger=on_sample)

    nano = await find_nano()
    if nano is None:
        print("Could not find NanoBLE.")
        inf_logger.close()
        if imu_logger:
            imu_logger.close()
        return

    last_inference_sample = 0
    inference_number = 0

    try:
        async with BleakClient(
            nano.address, disconnected_callback=health.on_disconnect
        ) as client:
            print(f"Connected to NanoBLE ({nano.address}). Starting Pipeline C...")
            await client.start_notify(CHAR_UUID, imu_buffer.parse_packet)
            session_start = time.monotonic()

            try:
                while (time.monotonic() - session_start) < duration:
                    await asyncio.sleep(0.05)

                    ble_status = health.status()
                    if ble_status in ("disconnected", "stale"):
                        print(
                            f"\r[DEGRADED] BLE {ble_status} — pausing CNN inference "
                            "(fallback to Pipeline F/D).",
                            end="",
                            flush=True,
                        )
                        if ble_status == "disconnected":
                            break
                        continue

                    if not imu_buffer.ready():
                        continue

                    curr_count = imu_buffer.stats.sample_count
                    if (curr_count - last_inference_sample) < INFERENCE_EVERY_N_SAMPLES:
                        continue

                    last_inference_sample = curr_count
                    inference_number += 1
                    window = imu_buffer.snapshot()

                    t0 = time.perf_counter()
                    result = predict_imu(model=imu_model, window=window)
                    inf_ms = (time.perf_counter() - t0) * 1000.0

                    fall_prob = result["fall_probability"]
                    adl_prob = result.get("adl_probability", 1.0 - fall_prob)
                    motion = result["motion"]
                    sig = motion["fall_signature"]
                    decision = "fall" if (fall_prob >= FALL_THRESHOLD and sig) else "normal"
                    alert = alert_policy.update(fall_prob, sig)

                    rate = health.recent_rate_hz()
                    max_gap = health.max_recent_gap_ms()

                    print(
                        f"\rInf {inference_number:04d} | BLE={ble_status} "
                        f"({rate:.1f}Hz, gap={max_gap:.0f}ms) | "
                        f"P(FALL)={fall_prob:.3f} | sig={sig} | {inf_ms:.1f}ms",
                        end="",
                        flush=True,
                    )

                    inf_logger.write(
                        {
                            "host_timestamp": datetime.now(timezone.utc).isoformat(),
                            "pipeline": "C_imu_cnn_mac",
                            "inference_number": inference_number,
                            "ble_status": ble_status,
                            "recent_rate_hz": rate,
                            "max_gap_ms": max_gap,
                            "adl_probability": adl_prob,
                            "fall_probability": fall_prob,
                            "fall_signature": sig,
                            "inference_ms": inf_ms,
                            "decision": decision,
                            "alert": alert,
                        }
                    )

                    if alert:
                        print("\n\n*** FALL DETECTED BY PIPELINE C ***\n")
            finally:
                if client.is_connected:
                    await client.stop_notify(CHAR_UUID)
    finally:
        inf_logger.close()
        if imu_logger:
            imu_logger.close()


def main():
    parser = argparse.ArgumentParser(description="Run IMU-only CNN Pipeline C.")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--model", default="imu/sisfall_heavy_model.pth")
    parser.add_argument("--output", default="pipeline_c_live.csv")
    parser.add_argument(
        "--imu-log",
        default=None,
        help="Optional CSV path to log raw IMU packets for offline replay.",
    )
    args = parser.parse_args()
    asyncio.run(run_pipeline(args.duration, args.model, args.output, args.imu_log))


if __name__ == "__main__":
    main()