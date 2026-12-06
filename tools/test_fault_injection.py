import argparse
import csv
import time
from pathlib import Path

import numpy as np

from detectors.imu_detector import fall_motion_signature
from pipelines.pipeline_c import BLEHealthMonitor
from pipelines.pipeline_f import AudioHealthMonitor


def select_active_pipeline(ble_status, audio_status):
    """Graceful degradation state machine."""
    if ble_status == "nominal" and audio_status == "nominal":
        return "B_fusion"
    if ble_status == "nominal" and audio_status != "nominal":
        return "C_imu_cnn"
    if ble_status == "lagged":
        return "E_threshold"
    if ble_status in ("stale", "disconnected") and audio_status == "nominal":
        return "F_audio_only"
    return "D_nano_onboard"


def make_synthetic_fall_window(n=100):
    """Generates an n-sample window with free-fall, impact, and 90-deg tilt."""
    win = np.zeros((n, 6), dtype=np.float32)
    i1, i2, i3 = int(0.35 * n), int(0.45 * n), int(0.50 * n)
    win[:i1, 2] = 1.0      # Standing: 1g on Z
    win[i1:i2, 2] = 0.25   # Free-fall dip (< 0.65g)
    win[i2:i3, 0] = 2.6    # Impact spike (> 1.8g)
    win[i3:, 0] = 1.0      # Lying down: 1g on X (90-deg orientation change, quiet)
    return win


def load_csv_timestamps_and_windows(csv_path):
    rows = []
    with Path(csv_path).open("r", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                (
                    int(float(row["device_timestamp_ms"])),
                    [
                        float(row["ax"]),
                        float(row["ay"]),
                        float(row["az"]),
                        float(row["gx"]),
                        float(row["gy"]),
                        float(row["gz"]),
                    ],
                )
            )
    return rows


def test_nominal_and_audio_stall():
    ble = BLEHealthMonitor()
    audio = AudioHealthMonitor()

    # Feed 30 packets at 50 Hz (20 ms spacing) + fresh audio
    for i in range(30):
        ble.on_packet(i * 20)
    audio_status = audio.update(16000)

    assert ble.status() == "nominal", f"Expected nominal BLE, got {ble.status()}"
    assert audio_status == "nominal", f"Expected nominal audio, got {audio_status}"
    assert select_active_pipeline(ble.status(), audio_status) == "B_fusion"
    print("[PASS] Nominal BLE + Audio -> Pipeline B")

    # Simulate audio stall (>1.5s with no new samples)
    audio.last_update_time = time.monotonic() - 2.0
    audio_status = audio.update(16000)
    assert audio_status == "stale", f"Expected stale audio, got {audio_status}"
    assert select_active_pipeline(ble.status(), audio_status) == "C_imu_cnn"
    print("[PASS] Audio Stall -> Degraded to Pipeline C")


def test_ble_lag_and_packet_drop(csv_rows=None):
    ble = BLEHealthMonitor()
    audio = AudioHealthMonitor()
    audio_status = audio.update(16000)

    if csv_rows and len(csv_rows) >= 60:
        # Drop every 2nd packet + inject a 400 ms gap
        for idx, (ts, _) in enumerate(csv_rows[:60]):
            if idx % 2 == 0:
                injected_ts = ts + (400 if idx >= 30 else 0)
                ble.on_packet(injected_ts)
    else:
        # Synthetic 15 Hz stream (~66 ms spacing) + 400 ms packet drop gap
        ts = 0
        for i in range(25):
            ts += 400 if i == 15 else 66
            ble.on_packet(ts)

    assert ble.status() == "lagged", (
        f"Expected lagged BLE, got {ble.status()} "
        f"(rate={ble.recent_rate_hz():.1f}Hz, max_gap={ble.max_recent_gap_ms():.0f}ms)"
    )
    assert select_active_pipeline(ble.status(), audio_status) == "E_threshold"

    # Verify Pipeline E still catches a fall on a downsampled/lagged window
    # 200-sample event with every 2nd packet dropped -> still fills a 100-sample buffer
    fall_win = make_synthetic_fall_window(200)[::2]  # shape: (100, 6)
    motion = fall_motion_signature(fall_win)
    assert motion["fall_signature"], f"Pipeline E missed lagged fall: {motion}"
    print(
        f"[PASS] BLE Lag ({ble.recent_rate_hz():.1f}Hz, gap={ble.max_recent_gap_ms():.0f}ms) "
        "-> Degraded to Pipeline E (fall still detected)"
    )


def test_ble_stall_and_total_disconnect():
    ble = BLEHealthMonitor()
    audio = AudioHealthMonitor()

    ble.on_packet(1000)
    ble.last_packet_monotonic = time.monotonic() - 2.0  # 2s stale
    audio_status = audio.update(16000)

    assert ble.status() == "stale"
    assert select_active_pipeline(ble.status(), audio_status) == "F_audio_only"
    print("[PASS] BLE Stale + Audio Alive -> Degraded to Pipeline F")

    # Now stall audio too (total host failure -> Nano on-board D)
    audio.last_update_time = time.monotonic() - 2.0
    audio_status = audio.update(16000)
    ble.on_disconnect(None)
    assert ble.status() == "disconnected"
    assert select_active_pipeline(ble.status(), audio_status) == "D_nano_onboard"
    print("[PASS] BLE Disconnected + Audio Stale -> Fallback to Pipeline D (Nano)")


def main():
    parser = argparse.ArgumentParser(description="Offline fault-injection tests.")
    parser.add_argument("--csv", default=None, help="Optional logged *_imu_samples.csv")
    args = parser.parse_args()

    csv_rows = load_csv_timestamps_and_windows(args.csv) if args.csv else None
    test_nominal_and_audio_stall()
    test_ble_lag_and_packet_drop(csv_rows)
    test_ble_stall_and_total_disconnect()
    print("\nAll offline fault-injection tests passed.")


if __name__ == "__main__":
    main()