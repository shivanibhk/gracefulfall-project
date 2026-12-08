# Pipeline E: IMU Threshold-Only Fallback pipeline using shared BLE runtime
# Rate-invariant fallback when BLE is lagged/noisy or compute is constrained.

import argparse
import asyncio
import time

from detectors.imu_detector import fall_motion_signature
from fault_injection import FaultProfile
from pipelines.runtime import (
    BLEHealthMonitor,
    CSVLogger,
    create_imu_sample_logger,
    open_ble_session,
    utc_timestamp,
)
from sensors.imu_stream import IMUBuffer

IMU_WINDOW_SAMPLES = 100
INFERENCE_EVERY_N_SAMPLES = 5
ALERT_COOLDOWN_SECONDS = 5.0


class ThresholdAlertPolicy:
    def __init__(self):
        self.last_alert_time = -float("inf")

    def update(self, fall_signature):
        now = time.monotonic()
        cooldown_complete = now - self.last_alert_time >= ALERT_COOLDOWN_SECONDS

        alert = bool(fall_signature) and cooldown_complete

        if alert:
            self.last_alert_time = now

        return alert


async def run_pipeline(
    duration,
    output_path,
    imu_log_path=None,
    imu_drop_every=0,
    imu_delay_ms=0.0,
):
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

    imu_logger = create_imu_sample_logger(imu_log_path) if imu_log_path else None

    health = BLEHealthMonitor()
    alert_policy = ThresholdAlertPolicy()

    def on_sample(row):
        health.on_packet(row["device_timestamp_ms"])

        if imu_logger is not None:
            imu_logger.write(row)

    fault_profile = FaultProfile(
        imu_drop_every=imu_drop_every,
        imu_delay_ms=imu_delay_ms,
    )

    try:
        imu_buffer = IMUBuffer(
            window_size=IMU_WINDOW_SAMPLES,
            sample_logger=on_sample,
        )

        async with open_ble_session(
            fault_profile,
            use_imu=True,
            use_ppg=False,
            use_audio=False,
            imu_buffer=imu_buffer,
            disconnected_callback=health.on_disconnect,
        ) as session:
            print("Standalone Pipeline E running over BLE")

            last_inference_sample = 0
            inference_number = 0

            while time.monotonic() - session.session_start < duration:
                await asyncio.sleep(0.05)

                ble_status = health.status()

                if ble_status == "disconnected":
                    print("\nBLE disconnected; stopping Pipeline E.")
                    break

                if ble_status == "stale":
                    print(
                        "\rBLE stale; pausing Pipeline E.",
                        end="",
                        flush=True,
                    )
                    continue

                if not imu_buffer.ready():
                    continue

                sample_count = imu_buffer.stats.sample_count

                if sample_count - last_inference_sample < INFERENCE_EVERY_N_SAMPLES:
                    continue

                last_inference_sample = sample_count
                inference_number += 1

                window = imu_buffer.snapshot()

                t0 = time.perf_counter()
                motion = fall_motion_signature(window)
                inference_ms = (time.perf_counter() - t0) * 1000.0

                fall_signature = motion["fall_signature"]

                decision = "fall" if fall_signature else "normal"

                alert = alert_policy.update(fall_signature)

                rate = health.recent_rate_hz()
                max_gap = health.max_recent_gap_ms()

                print(
                    f"\rInference {inference_number:04d} | "
                    f"BLE={ble_status} | "
                    f"IMU={rate:.1f}Hz | "
                    f"signature={fall_signature} | "
                    f"decision={decision} | "
                    f"alert={alert}",
                    end="",
                    flush=True,
                )

                logger.write(
                    {
                        "host_timestamp": utc_timestamp(),
                        "pipeline": "E_threshold_mac",
                        "inference_number": inference_number,
                        "ble_status": ble_status,
                        "recent_rate_hz": rate,
                        "max_gap_ms": max_gap,
                        "free_fall": motion["free_fall"],
                        "impact": motion["impact"],
                        "orientation_change": (motion["orientation_change"]),
                        "post_event_quiet": (motion["post_event_quiet"]),
                        "fall_signature": fall_signature,
                        "inference_ms": inference_ms,
                        "decision": decision,
                        "alert": alert,
                    }
                )

                if alert:
                    print("\n\n*** FALL DETECTED BY PIPELINE E ***\n")

    finally:
        logger.close()

        if imu_logger is not None:
            imu_logger.close()


def main():
    parser = argparse.ArgumentParser(
        description="Run standalone threshold-only Pipeline E."
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
    )

    parser.add_argument(
        "--output",
        default="pipeline_e_live.csv",
    )
    parser.add_argument(
        "--imu-log",
        default=None,
        help="Optional CSV path for raw IMU samples.",
    )

    parser.add_argument(
        "--imu-drop-every",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--imu-delay-ms",
        type=float,
        default=0.0,
    )

    args = parser.parse_args()

    asyncio.run(
        run_pipeline(
            duration=args.duration,
            output_path=args.output,
            imu_log_path=args.imu_log,
            imu_drop_every=args.imu_drop_every,
            imu_delay_ms=args.imu_delay_ms,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nPipeline E stopped.")
