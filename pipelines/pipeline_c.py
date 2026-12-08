# Pipeline C: IMU CNN standalone pipeline using shared BLE runtime.
# Used when audio is unavailable or degraded, while BLE IMU is healthy.

import argparse
import asyncio
import time

from detectors.imu_detector import predict_imu
from fault_injection import FaultProfile
from pipelines.runtime import (
    BLEHealthMonitor,
    CSVLogger,
    load_imu_model,
    open_ble_session,
    utc_timestamp,
)
from sensors.imu_stream import IMUBuffer

IMU_WINDOW_SAMPLES = 100
INFERENCE_EVERY_N_SAMPLES = 5

FALL_THRESHOLD = 0.80
REQUIRED_HIGH_PREDICTIONS = 2
ALERT_COOLDOWN_SECONDS = 5.0


class IMUAlertPolicy:
    def __init__(self):
        self.high_prediction_count = 0
        self.last_alert_time = -float("inf")

    def update(self, fall_probability, fall_signature):
        candidate = fall_probability >= FALL_THRESHOLD and fall_signature

        if candidate:
            self.high_prediction_count += 1
        else:
            self.high_prediction_count = 0

        cooldown_complete = (
            time.monotonic() - self.last_alert_time >= ALERT_COOLDOWN_SECONDS
        )

        alert = (
            self.high_prediction_count >= REQUIRED_HIGH_PREDICTIONS
            and cooldown_complete
        )

        if alert:
            self.last_alert_time = time.monotonic()
            self.high_prediction_count = 0

        return alert


def create_loggers(output_path, imu_log_path=None):
    inference_logger = CSVLogger(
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

    imu_logger = None

    if imu_log_path:
        imu_logger = CSVLogger(
            imu_log_path,
            [
                "host_timestamp",
                "device_timestamp_ms",
                "ax",
                "ay",
                "az",
                "gx",
                "gy",
                "gz",
            ],
        )

    return inference_logger, imu_logger


async def run_pipeline(
    duration,
    model_path,
    output_path,
    imu_log_path=None,
    imu_drop_every=0,
    imu_delay_ms=0.0,
    inference_delay_ms=0.0,
):
    print("Loading IMU model...")
    imu_model = load_imu_model(model_path)

    inference_logger, imu_logger = create_loggers(
        output_path,
        imu_log_path,
    )

    health = BLEHealthMonitor()
    alert_policy = IMUAlertPolicy()

    def on_sample(row):
        health.on_packet(row["device_timestamp_ms"])

        if imu_logger is not None:
            imu_logger.write(
                {
                    "host_timestamp": utc_timestamp(),
                    **row,
                }
            )

    fault_profile = FaultProfile(
        imu_drop_every=imu_drop_every,
        imu_delay_ms=imu_delay_ms,
        inference_delay_ms=inference_delay_ms,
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
            print("Standalone Pipeline C running over BLE")

            last_inference_sample = 0
            inference_number = 0

            while time.monotonic() - session.session_start < duration:
                await asyncio.sleep(0.05)

                ble_status = health.status()

                if ble_status == "disconnected":
                    print("\nBLE disconnected; stopping Pipeline C.")
                    break

                if ble_status == "stale":
                    print(
                        "\rBLE stale; pausing Pipeline C.",
                        end="",
                        flush=True,
                    )
                    continue

                if not imu_buffer.ready():
                    print(
                        f"\rCollecting IMU samples: "
                        f"{len(imu_buffer.buffer)}/"
                        f"{IMU_WINDOW_SAMPLES}",
                        end="",
                        flush=True,
                    )
                    continue

                sample_count = imu_buffer.stats.sample_count

                if sample_count - last_inference_sample < INFERENCE_EVERY_N_SAMPLES:
                    continue

                last_inference_sample = sample_count
                inference_number += 1

                window = imu_buffer.snapshot()

                t0 = time.perf_counter()
                fault_profile.delay_inference()
                result = predict_imu(
                    model=imu_model,
                    window=window,
                )
                inference_ms = (time.perf_counter() - t0) * 1000.0

                fall_probability = result["fall_probability"]

                motion = result["motion"]
                fall_signature = motion["fall_signature"]

                decision = (
                    "fall"
                    if (fall_probability >= FALL_THRESHOLD and fall_signature)
                    else "normal"
                )

                alert = alert_policy.update(
                    fall_probability,
                    fall_signature,
                )

                rate = health.recent_rate_hz()
                max_gap = health.max_recent_gap_ms()

                print(
                    f"\rInference {inference_number:04d} | "
                    f"BLE={ble_status} | "
                    f"IMU={rate:.1f}Hz | "
                    f"P(FALL)={fall_probability:.3f} | "
                    f"signature={fall_signature} | "
                    f"decision={decision} | "
                    f"alert={alert}",
                    end="",
                    flush=True,
                )

                inference_logger.write(
                    {
                        "host_timestamp": utc_timestamp(),
                        "pipeline": "C_imu_cnn_mac",
                        "inference_number": inference_number,
                        "ble_status": ble_status,
                        "recent_rate_hz": rate,
                        "max_gap_ms": max_gap,
                        "adl_probability": result.get(
                            "adl_probability",
                            1.0 - fall_probability,
                        ),
                        "fall_probability": fall_probability,
                        "fall_signature": fall_signature,
                        "inference_ms": inference_ms,
                        "decision": decision,
                        "alert": alert,
                    }
                )

                if alert:
                    print("\n\n*** FALL DETECTED BY PIPELINE C ***\n")

    finally:
        inference_logger.close()

        if imu_logger is not None:
            imu_logger.close()


def main():
    parser = argparse.ArgumentParser(description="Run standalone IMU-CNN Pipeline C.")

    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
    )

    parser.add_argument(
        "--model",
        default="imu/sisfall_heavy_model.pth",
    )

    parser.add_argument(
        "--output",
        default="pipeline_c_live.csv",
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

    parser.add_argument(
        "--inference-delay-ms",
        type=float,
        default=0.0,
    )

    args = parser.parse_args()

    asyncio.run(
        run_pipeline(
            duration=args.duration,
            model_path=args.model,
            output_path=args.output,
            imu_log_path=args.imu_log,
            imu_drop_every=args.imu_drop_every,
            imu_delay_ms=args.imu_delay_ms,
            inference_delay_ms=args.inference_delay_ms,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nPipeline C stopped.")
