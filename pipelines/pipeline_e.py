# Pipeline E: Threshold-Only Fallback on Mac
# Rate-invariant fallback when BLE is lagged/noisy or compute is constrained.

import argparse
import asyncio
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

from bleak import BleakClient, BleakScanner

from detectors.imu_detector import fall_motion_signature
from pipelines.pipeline_c import BLEHealthMonitor, CSVLogger, find_nano
from sensors.imu_stream import IMUBuffer

CHAR_UUID = "00002A56-0000-1000-8000-00805f9b34fb"

IMU_WINDOW_SAMPLES = 100
INFERENCE_EVERY_N_SAMPLES = 5
ALERT_COOLDOWN_SECONDS = 5.0


class ThresholdAlertPolicy:
    def __init__(self):
        self.last_alert_time = -float("inf")

    def update(self, fall_signature):
        now = time.monotonic()
        cooldown_complete = (now - self.last_alert_time) >= ALERT_COOLDOWN_SECONDS
        alert = bool(fall_signature) and cooldown_complete
        if alert:
            self.last_alert_time = now
        return alert


async def run_pipeline(duration, output_path):
    logger = CSVLogger(
        output_path,
        [
            "host_timestamp",
            "pipeline",
            "inference_number",
            "ble_status",
            "recent_rate_hz",
            "max_gap_ms",
            "free_fall",
            "impact",
            "orientation_change",
            "post_event_quiet",
            "fall_signature",
            "inference_ms",
            "decision",
            "alert",
        ],
    )

    health = BLEHealthMonitor()
    alert_policy = ThresholdAlertPolicy()

    def on_sample(row):
        health.on_packet(row["device_timestamp_ms"])

    imu_buffer = IMUBuffer(window_size=IMU_WINDOW_SAMPLES, sample_logger=on_sample)

    nano = await find_nano()
    if nano is None:
        print("Could not find NanoBLE.")
        logger.close()
        return

    last_inference_sample = 0
    inference_number = 0

    try:
        async with BleakClient(
            nano.address, disconnected_callback=health.on_disconnect
        ) as client:
            print(f"Connected to NanoBLE ({nano.address}). Starting Pipeline E...")
            await client.start_notify(CHAR_UUID, imu_buffer.parse_packet)
            session_start = time.monotonic()

            try:
                while (time.monotonic() - session_start) < duration:
                    await asyncio.sleep(0.05)

                    ble_status = health.status()
                    if ble_status in ("disconnected", "stale"):
                        print(
                            f"\r[DEGRADED] BLE {ble_status} — pausing Pipeline E.",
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
                    motion = fall_motion_signature(window)
                    inf_ms = (time.perf_counter() - t0) * 1000.0

                    sig = motion["fall_signature"]
                    decision = "fall" if sig else "normal"
                    alert = alert_policy.update(sig)

                    rate = health.recent_rate_hz()
                    max_gap = health.max_recent_gap_ms()

                    print(
                        f"\rInf {inference_number:04d} | BLE={ble_status} "
                        f"({rate:.1f}Hz) | sig={sig} | "
                        f"orient={motion['orientation_change']:.1f}° | {inf_ms:.2f}ms",
                        end="",
                        flush=True,
                    )

                    logger.write(
                        {
                            "host_timestamp": datetime.now(timezone.utc).isoformat(),
                            "pipeline": "E_threshold_mac",
                            "inference_number": inference_number,
                            "ble_status": ble_status,
                            "recent_rate_hz": rate,
                            "max_gap_ms": max_gap,
                            "free_fall": motion["free_fall"],
                            "impact": motion["impact"],
                            "orientation_change": motion["orientation_change"],
                            "post_event_quiet": motion["post_event_quiet"],
                            "fall_signature": sig,
                            "inference_ms": inf_ms,
                            "decision": decision,
                            "alert": alert,
                        }
                    )

                    if alert:
                        print("\n\n*** FALL DETECTED BY PIPELINE E (THRESHOLD) ***\n")
            finally:
                if client.is_connected:
                    await client.stop_notify(CHAR_UUID)
    finally:
        logger.close()


def main():
    parser = argparse.ArgumentParser(description="Run threshold-only Pipeline E.")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--output", default="pipeline_e_live.csv")
    args = parser.parse_args()
    asyncio.run(run_pipeline(args.duration, args.output))


if __name__ == "__main__":
    main()