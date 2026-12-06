# Pipeline F: Audio on Mac
# Worst-case emergency pipeline if IMU/BLE is unavailable.

import argparse
import asyncio
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

from detectors.audio_detector import (
    load_audio_model,
    predict_audio_samples,
)
from sensors.audio_stream import AudioStream

SAMPLE_RATE = 16000
DEFAULT_WINDOW_SECONDS = 3.0
INFERENCE_EVERY_SECONDS = 0.5

FALL_THRESHOLD = 0.80
REQUIRED_HIGH_PREDICTIONS = 2
ALERT_COOLDOWN_SECONDS = 5.0

STALE_AUDIO_TIMEOUT_S = 1.5
MIN_AUDIO_RATE_HZ = 8000.0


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
        cooldown_complete = (now - self.last_alert_time) >= ALERT_COOLDOWN_SECONDS
        alert = (
            self.high_prediction_count >= REQUIRED_HIGH_PREDICTIONS
            and cooldown_complete
        )
        if alert:
            self.last_alert_time = now
            self.high_prediction_count = 0
        return alert


class AudioHealthMonitor:
    """Detects frozen or unplugged USB audio streams."""

    def __init__(self):
        self.last_samples_received = 0
        self.last_update_time = None
        self.prev_check_samples = 0
        self.prev_check_time = None
        self.recent_rate_hz = 0.0

    def update(self, samples_received):
        now = time.monotonic()
        if self.prev_check_time is None:
            self.prev_check_time = now
            self.prev_check_samples = samples_received

        if samples_received > self.last_samples_received:
            self.last_samples_received = samples_received
            self.last_update_time = now

        dt = now - self.prev_check_time
        if dt >= 0.5:
            self.recent_rate_hz = (samples_received - self.prev_check_samples) / dt
            self.prev_check_time = now
            self.prev_check_samples = samples_received

        if self.last_update_time is None:
            return "waiting"
        if (now - self.last_update_time) > STALE_AUDIO_TIMEOUT_S:
            return "stale"
        if self.recent_rate_hz > 0 and self.recent_rate_hz < MIN_AUDIO_RATE_HZ:
            return "degraded"
        return "nominal"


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
        ],
    )


async def run_pipeline(port, duration, model_path, output_path, window_seconds):
    print("Loading audio model...")
    audio_model = load_audio_model(model_path)

    audio_stream = AudioStream(
        port=port,
        sample_rate=SAMPLE_RATE,
        window_seconds=window_seconds,
    )

    logger = create_logger(output_path)
    alert_policy = AudioAlertPolicy()
    health = AudioHealthMonitor()

    try:
        print(
            f"Starting audio-only stream with a {window_seconds:.1f}-second window..."
        )
        audio_stream.open()
        audio_stream.start_streaming()

        session_start = time.monotonic()
        next_inference_time = session_start
        inference_number = 0

        while (time.monotonic() - session_start) < duration:
            await asyncio.sleep(0.05)

            stats = audio_stream.stats()
            audio_status = health.update(stats["samples_received"])

            if audio_status == "stale":
                print(
                    "\r[DEGRADED] Audio stream stalled (>1.5s without new samples) "
                    "— pausing inference.",
                    end="",
                    flush=True,
                )
                continue

            if not audio_stream.ready():
                print(
                    f"\rWaiting for audio: "
                    f"{stats['buffer_samples']}/{audio_stream.window_size} samples",
                    end="",
                    flush=True,
                )
                continue

            now = time.monotonic()
            if now < next_inference_time:
                continue

            next_inference_time = now + INFERENCE_EVERY_SECONDS
            inference_number += 1

            audio_window = audio_stream.snapshot()
            if audio_window is None:
                continue

            t0 = time.perf_counter()
            audio_result = predict_audio_samples(
                model=audio_model,
                samples=audio_window,
            )
            inf_ms = (time.perf_counter() - t0) * 1000.0

            fall_probability = audio_result["fall_probability"]
            decision = "fall" if fall_probability >= FALL_THRESHOLD else "normal"
            alert = alert_policy.update(fall_probability)

            elapsed = max(time.monotonic() - session_start, 1e-6)
            audio_rate = stats["samples_received"] / elapsed

            print(
                f"\rInference {inference_number:04d} | Audio={audio_status} | "
                f"P(audio fall)={fall_probability:.3f} | "
                f"rate={health.recent_rate_hz:.1f} Hz | {inf_ms:.1f}ms | "
                f"decision={decision} | alert={alert}",
                end="",
                flush=True,
            )

            logger.write(
                {
                    "host_timestamp": datetime.now(timezone.utc).isoformat(),
                    "pipeline": "F_audio_mac",
                    "inference_number": inference_number,
                    "audio_status": audio_status,
                    "audio_samples": stats["samples_received"],
                    "audio_frames": stats["frames_received"],
                    "audio_rate_hz": audio_rate,
                    "recent_audio_rate_hz": health.recent_rate_hz,
                    "normal_probability": audio_result["normal_probability"],
                    "fall_probability": fall_probability,
                    "inference_ms": inf_ms,
                    "decision": decision,
                    "alert": alert,
                }
            )

            if alert:
                print("\n\n*** FALL DETECTED BY PIPELINE F ***\n")
    finally:
        audio_stream.stop()
        logger.close()


def main():
    parser = argparse.ArgumentParser(description="Run audio-only Pipeline F.")
    parser.add_argument("--port", required=True, help="Nano USB serial port for audio")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--model", default="audio_fall_detection/audio_model.pth")
    parser.add_argument("--output", default="pipeline_f_live.csv")
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=DEFAULT_WINDOW_SECONDS,
        help="Must match the audio training clip length.",
    )
    args = parser.parse_args()

    asyncio.run(
        run_pipeline(
            port=args.port,
            duration=args.duration,
            model_path=args.model,
            output_path=args.output,
            window_seconds=args.window_seconds,
        )
    )


if __name__ == "__main__":
    main()