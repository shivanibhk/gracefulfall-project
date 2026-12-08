# Pipeline F: Standalone pipeline with audio-only fall-detection.
# Worst-case emergency pipeline if IMU/BLE is unavailable.

import argparse
import asyncio
import time

from detectors.audio_detector import (
    load_audio_model,
    predict_audio_samples,
)
from fault_injection import FaultProfile
from pipelines.runtime import (
    AUDIO_SAMPLE_RATE,
    AudioHealthMonitor,
    CSVLogger,
    RollingRateTracker,
    audio_stream_status,
    open_ble_session,
    utc_timestamp,
)

DEFAULT_WINDOW_SECONDS = 3.0
INFERENCE_EVERY_SECONDS = 0.5

FALL_THRESHOLD = 0.80
REQUIRED_HIGH_PREDICTIONS = 2
ALERT_COOLDOWN_SECONDS = 5.0


class AudioAlertPolicy:
    def __init__(self):
        self.high_prediction_count = 0
        self.last_alert_time = -float("inf")

    def update(self, fall_probability):
        if fall_probability >= FALL_THRESHOLD:
            self.high_prediction_count += 1
        else:
            self.high_prediction_count = 0

        now = time.monotonic()
        cooldown_complete = now - self.last_alert_time >= ALERT_COOLDOWN_SECONDS

        alert = (
            self.high_prediction_count >= REQUIRED_HIGH_PREDICTIONS
            and cooldown_complete
        )

        if alert:
            self.last_alert_time = now
            self.high_prediction_count = 0

        return alert


def create_logger(output_path):
    return CSVLogger(
        output_path,
        [
            "host_timestamp",
            "pipeline",
            "inference_number",
            "audio_status",
            "audio_samples",
            "audio_frames",
            "audio_rate_hz",
            "recent_audio_rate_hz",
            "normal_probability",
            "fall_probability",
            "inference_ms",
            "decision",
            "alert",
            "inference_completed",
        ],
    )


async def run_pipeline(
    duration,
    model_path,
    output_path,
    window_seconds,
):
    print("Loading audio model...")
    audio_model = load_audio_model(model_path)

    fault_profile = FaultProfile()
    alert_policy = AudioAlertPolicy()
    logger = create_logger(output_path)

    audio_rate_tracker = RollingRateTracker(
        maximum_rate=AUDIO_SAMPLE_RATE,
    )

    try:
        async with open_ble_session(
            fault_profile,
            use_imu=False,
            use_ppg=False,
            use_audio=True,
            audio_window_seconds=window_seconds,
        ) as session:
            print(
                "Standalone Pipeline F running over BLE "
                f"with a {window_seconds:.1f}-second window"
            )

            next_inference_time = session.session_start
            inference_number = 0

            while time.monotonic() - session.session_start < duration:
                await asyncio.sleep(0.05)

                now = time.monotonic()
                stats = session.audio_stream.stats()

                audio_rate = audio_rate_tracker.update(
                    now,
                    stats["samples_received"],
                )

                audio_status = audio_stream_status(
                    stats,
                    audio_rate,
                )

                if audio_status == "stale":
                    print(
                        "\rBLE audio stale; pausing Pipeline F.",
                        end="",
                        flush=True,
                    )
                    continue

                if not session.audio_stream.ready():
                    print(
                        f"\rWaiting for audio: "
                        f"{stats['buffer_samples']}/"
                        f"{session.audio_stream.window_size} samples",
                        end="",
                        flush=True,
                    )
                    continue

                if now < next_inference_time:
                    continue

                next_inference_time = now + INFERENCE_EVERY_SECONDS
                inference_number += 1

                audio_window = session.audio_stream.snapshot()

                if audio_window is None:
                    continue

                infer_start = time.perf_counter()

                audio_result = predict_audio_samples(
                    model=audio_model,
                    samples=audio_window,
                )

                inference_ms = round(
                    (time.perf_counter() - infer_start) * 1000.0,
                    2,
                )

                fall_probability = audio_result["fall_probability"]

                decision = "fall" if fall_probability >= FALL_THRESHOLD else "normal"

                alert = alert_policy.update(fall_probability)

                print(
                    f"\rInference {inference_number:04d} | "
                    f"P(audio fall)={fall_probability:.3f} | "
                    f"rate={audio_rate:.1f}Hz | "
                    f"decision={decision} | "
                    f"alert={alert}",
                    end="",
                    flush=True,
                )

                logger.write(
                    {
                        "host_timestamp": utc_timestamp(),
                        "pipeline": "F_audio_ble",
                        "inference_number": inference_number,
                        "audio_status": audio_status,
                        "audio_samples": stats["samples_received"],
                        "audio_frames": stats["frames_received"],
                        "audio_rate_hz": stats["device_rate_hz"],
                        "recent_audio_rate_hz": audio_rate,
                        "normal_probability": audio_result["normal_probability"],
                        "fall_probability": fall_probability,
                        "inference_ms": inference_ms,
                        "decision": decision,
                        "alert": alert,
                        "inference_completed": True,
                    }
                )

                if alert:
                    print("\n\n*** FALL DETECTED BY PIPELINE F ***\n")

    finally:
        logger.close()


def main():
    parser = argparse.ArgumentParser(description="Run standalone BLE-audio Pipeline F.")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument(
        "--model",
        default="audio_fall_detection/audio_model.pth",
    )
    parser.add_argument(
        "--output",
        default="pipeline_f_live.csv",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=DEFAULT_WINDOW_SECONDS,
        help="Audio window length used by the trained model.",
    )

    args = parser.parse_args()

    asyncio.run(
        run_pipeline(
            duration=args.duration,
            model_path=args.model,
            output_path=args.output,
            window_seconds=args.window_seconds,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nPipeline F stopped.")
