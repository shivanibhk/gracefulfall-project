"""Pipeline A: IMU + audio + PPG on the Mac
Best-quality pipeline when all sensors and compute are available."""

import argparse
import asyncio
import csv
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from bleak import BleakClient, BleakScanner

from controller import (
    PipelineController,
    SensorHealth,
)
from detectors.audio_detector import (
    load_audio_model,
    predict_audio_samples,
)
from detectors.fusion_detector import (
    fuse_predictions,
)
from detectors.imu_detector import (
    fall_motion_signature,
)
from fault_injection import (
    FaultAwareIMUCallback,
    FaultAwarePPGCallback,
    FaultProfile,
)
from imu.with_ppg.nano_hifd_adapter import (
    NanoHIFDAdapter,
)
from sensors.audio_stream import AudioStream
from sensors.imu_stream import IMUBuffer
from sensors.ppg_stream import PPGBuffer

IMU_UUID = "00002A56-0000-1000-8000-00805f9b34fb"

PPG_UUID = "00002A57-0000-1000-8000-00805f9b34fb"

AUDIO_SAMPLE_RATE = 16000
AUDIO_WINDOW_SECONDS = 3.0

IMU_BUFFER_SIZE = 250
IMU_MODEL_SAMPLES = 100

FALL_THRESHOLD = 0.80
ALERT_COOLDOWN_SECONDS = 5.0

MIN_IMU_RATE_FOR_A = 30.0
MIN_AUDIO_RATE_FOR_A = 14000.0
MIN_PPG_RATE_FOR_A = 2.0
MIN_PPG_QUALITY_FOR_A = 0.50


class TimestampedIMUBuffer(IMUBuffer):
    """
    IMUBuffer variant that preserves timestamps.

    IMUBuffer stores only the six IMU channels, while the HIFD adapter
    needs rows in this format:

        timestamp, ax, ay, az, gx, gy, gz
    """

    def __init__(self, window_size=250, sample_logger=None):
        super().__init__(
            window_size=window_size,
            sample_logger=sample_logger,
        )

        self.timestamped_buffer = deque(maxlen=window_size)

    def parse_packet(self, sender, data):
        try:
            decoded = data.decode("utf-8").strip()

            parts = decoded.split(",")

            if len(parts) != 7:
                return super().parse_packet(
                    sender,
                    data,
                )

            timestamp = int(parts[0])

            values = [float(value) for value in parts[1:]]

            self.timestamped_buffer.append([timestamp, *values])

        except (UnicodeDecodeError, ValueError):
            pass

        super().parse_packet(
            sender,
            data,
        )

    def timestamped_snapshot(self):
        if len(self.timestamped_buffer) < 2:
            return None

        return list(self.timestamped_buffer)


class CSVLogger:
    def __init__(self, path, fieldnames):
        self.file = Path(path).open(
            "w",
            newline="",
        )

        self.writer = csv.DictWriter(
            self.file,
            fieldnames=fieldnames,
        )

        self.writer.writeheader()

    def write(self, row):
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()


class AlertPolicy:
    def __init__(self):
        self.high_prediction_count = 0
        self.last_alert_time = -float("inf")

    def update(self, fall_probability, motion):
        candidate = fall_probability >= FALL_THRESHOLD and motion["fall_signature"]

        if candidate:
            self.high_prediction_count += 1
        else:
            self.high_prediction_count = 0

        cooldown_complete = (
            time.monotonic() - self.last_alert_time >= ALERT_COOLDOWN_SECONDS
        )

        alert = self.high_prediction_count >= 1 and cooldown_complete

        if alert:
            self.last_alert_time = time.monotonic()
            self.high_prediction_count = 0

        return alert


def format_empty(result, key):
    if result is None:
        return ""

    return result.get(key, "")


def create_logger(output_prefix):
    return CSVLogger(
        f"{output_prefix}_inference.csv",
        [
            "host_timestamp",
            "pipeline",
            "pipeline_switched",
            "switch_reason",
            "window_number",
            "imu_available",
            "audio_available",
            "ppg_available",
            "imu_rate_hz",
            "audio_rate_hz",
            "ppg_rate_hz",
            "ppg_quality",
            "imu_sample_count",
            "audio_samples",
            "audio_frames",
            "audio_dropped_frames",
            "ppg_packets",
            "ppg_dropped_packets",
            "imu_ppg_fall_probability",
            "audio_normal_probability",
            "audio_fall_probability",
            "fused_fall_probability",
            "free_fall",
            "impact",
            "orientation_change",
            "post_event_quiet",
            "fall_signature",
            "decision",
            "decision_probability",
            "alert",
        ],
    )


async def find_nano():
    print("Scanning for NanoBLE...")

    discovered = await BleakScanner.discover(
        timeout=15,
        return_adv=True,
    )

    for _, result in discovered.items():
        device, advertisement = result

        device_name = (device.name or "").lower()

        local_name = (advertisement.local_name or "").lower()

        if device_name == "nanoble" or local_name == "nanoble":
            return device

    return None


async def run_pipeline(
    port,
    duration,
    output_prefix,
    imu_ppg_model,
    audio_model_path,
    audio_enabled=True,
    imu_enabled=True,
    ppg_enabled=True,
    audio_drop_every=0,
    imu_drop_every=0,
    ppg_drop_every=0,
    audio_delay_ms=0.0,
    imu_delay_ms=0.0,
    ppg_delay_ms=0.0,
    inference_delay_ms=0.0,
    fault_start_sec=0.0,
    fault_end_sec=None,
):
    fault_profile = FaultProfile(
        audio_enabled=audio_enabled,
        imu_enabled=imu_enabled,
        ppg_enabled=ppg_enabled,
        audio_drop_every=audio_drop_every,
        imu_drop_every=imu_drop_every,
        ppg_drop_every=ppg_drop_every,
        audio_delay_ms=audio_delay_ms,
        imu_delay_ms=imu_delay_ms,
        ppg_delay_ms=ppg_delay_ms,
        inference_delay_ms=inference_delay_ms,
        fault_start_sec=fault_start_sec,
        fault_end_sec=fault_end_sec,
    )

    print("Loading IMU + PPG model...")

    hifd_adapter = NanoHIFDAdapter(imu_ppg_model)

    print("Loading audio model...")

    audio_model = load_audio_model(audio_model_path)

    imu_buffer = TimestampedIMUBuffer(window_size=IMU_BUFFER_SIZE)

    ppg_buffer = PPGBuffer(maxlen=IMU_BUFFER_SIZE)

    imu_callback = FaultAwareIMUCallback(
        imu_buffer=imu_buffer,
        fault_profile=fault_profile,
    )

    ppg_callback = FaultAwarePPGCallback(
        ppg_buffer=ppg_buffer,
        fault_profile=fault_profile,
    )

    audio_stream = AudioStream(
        port=port,
        sample_rate=AUDIO_SAMPLE_RATE,
        window_seconds=AUDIO_WINDOW_SECONDS,
        frame_filter=(fault_profile.keep_audio_frame),
        frame_delay=(fault_profile.delay_audio),
    )

    controller = PipelineController()
    alert_policy = AlertPolicy()
    inference_logger = create_logger(output_prefix)

    nano = await find_nano()

    if nano is None:
        inference_logger.close()
        raise RuntimeError("NanoBLE was not found")

    try:
        audio_stream.open()

        async with BleakClient(nano.address) as client:
            await client.start_notify(
                IMU_UUID,
                imu_callback,
            )

            await client.start_notify(
                PPG_UUID,
                ppg_callback,
            )

            audio_stream.start_streaming()

            print("Pipeline A running: IMU + audio + PPG")

            session_start = time.monotonic()

            # Start the timing reference used by FaultProfile.
            fault_profile.start_session(session_start)

            last_inference_time = -float("inf")

            try:
                while time.monotonic() - session_start < duration:
                    await asyncio.sleep(0.05)

                    elapsed = max(
                        time.monotonic() - session_start,
                        1e-6,
                    )

                    audio_stats = audio_stream.stats()

                    imu_rate = imu_buffer.measured_rate_hz()

                    audio_rate = audio_stats["samples_received"] / elapsed

                    ppg_rate = ppg_buffer.measured_rate_hz()

                    ppg_quality = ppg_buffer.quality()

                    health = SensorHealth(
                        # Availability means packets are arriving.
                        # PipelineController applies rate thresholds separately.
                        imu_available=(imu_buffer.stats.sample_count > 0),
                        audio_available=(audio_stats["samples_received"] > 0),
                        ppg_available=(ppg_buffer.stats.sample_count > 0),
                        imu_rate_hz=imu_rate,
                        audio_rate_hz=audio_rate,
                        ble_latency_ms=0.0,
                        cpu_load=0.0,
                        mac_available=True,
                        nano_model_available=False,
                        ppg_rate_hz=ppg_rate,
                        ppg_quality=ppg_quality,
                    )

                    controller_result = controller.update(health)

                    selected_pipeline = controller_result["pipeline"]

                    if selected_pipeline != "A":
                        print(
                            "\rPipeline A prerequisites "
                            "not satisfied; controller "
                            f"recommends {selected_pipeline}",
                            end="",
                            flush=True,
                        )
                        continue

                    if time.monotonic() - last_inference_time < 0.5:
                        continue

                    if not imu_buffer.ready():
                        continue

                    if not ppg_buffer.usable(
                        min_rate_hz=(MIN_PPG_RATE_FOR_A),
                        min_quality=(MIN_PPG_QUALITY_FOR_A),
                    ):
                        continue

                    if not audio_stream.ready():
                        continue

                    imu_rows = imu_buffer.timestamped_snapshot()

                    ppg_rows = ppg_buffer.snapshot()

                    if imu_rows is None or ppg_rows is None:
                        continue

                    last_inference_time = time.monotonic()

                    window_number += 1

                    fault_profile.delay_inference()

                    imu_ppg_result = hifd_adapter.predict(
                        imu_rows,
                        ppg_rows,
                    )

                    if imu_ppg_result is None:
                        continue

                    audio_result = predict_audio_samples(
                        model=audio_model,
                        samples=(audio_stream.snapshot()),
                    )

                    imu_window = np.asarray(
                        [row[1:] for row in imu_rows[-100:]],
                        dtype=np.float32,
                    )

                    motion = fall_motion_signature(imu_window)

                    fusion_result = fuse_predictions(
                        imu_result=imu_ppg_result,
                        audio_result=audio_result,
                    )

                    probability = fusion_result["fall_probability"]

                    decision = "fall" if probability >= FALL_THRESHOLD else "normal"

                    alert = alert_policy.update(
                        fall_probability=probability,
                        motion=motion,
                    )

                    print(
                        f"\rWindow "
                        f"{window_number:04d} | "
                        f"P(IMU+PPG)="
                        f"{imu_ppg_result['fall_probability']:.3f} | "
                        f"P(audio)="
                        f"{audio_result['fall_probability']:.3f} | "
                        f"P(fused)="
                        f"{probability:.3f} | "
                        f"PPG quality="
                        f"{ppg_quality:.2f} | "
                        f"decision={decision} | "
                        f"alert={alert}",
                        end="",
                        flush=True,
                    )

                    inference_logger.write(
                        {
                            "host_timestamp": (datetime.now(timezone.utc).isoformat()),
                            "pipeline": "A",
                            "pipeline_switched": (controller_result["switched"]),
                            "switch_reason": (controller_result["reason"]),
                            "window_number": (window_number),
                            "imu_available": (health.imu_available),
                            "audio_available": (health.audio_available),
                            "ppg_available": (health.ppg_available),
                            "imu_rate_hz": imu_rate,
                            "audio_rate_hz": audio_rate,
                            "ppg_rate_hz": ppg_rate,
                            "ppg_quality": ppg_quality,
                            "imu_sample_count": (imu_buffer.stats.sample_count),
                            "audio_samples": (audio_stats["samples_received"]),
                            "audio_frames": (audio_stats["frames_received"]),
                            "audio_dropped_frames": (audio_stats["dropped_frames"]),
                            "ppg_packets": (ppg_buffer.stats.sample_count),
                            "ppg_dropped_packets": (ppg_callback.dropped_packets),
                            "imu_ppg_fall_probability": (
                                format_empty(
                                    imu_ppg_result,
                                    "fall_probability",
                                )
                            ),
                            "audio_normal_probability": (
                                audio_result["normal_probability"]
                            ),
                            "audio_fall_probability": (
                                audio_result["fall_probability"]
                            ),
                            "fused_fall_probability": (probability),
                            "free_fall": (motion["free_fall"]),
                            "impact": (motion["impact"]),
                            "orientation_change": (motion["orientation_change"]),
                            "post_event_quiet": (motion["post_event_quiet"]),
                            "fall_signature": (motion["fall_signature"]),
                            "decision": decision,
                            "decision_probability": (probability),
                            "alert": alert,
                        }
                    )

                    if alert:
                        print("\n\n*** FALL DETECTED BY PIPELINE A ***\n")

            finally:
                await client.stop_notify(IMU_UUID)

                await client.stop_notify(PPG_UUID)

    finally:
        audio_stream.stop()
        inference_logger.close()


def main():
    parser = argparse.ArgumentParser(description=("Run Pipeline A: IMU + audio + PPG."))

    parser.add_argument(
        "--port",
        required=True,
        help="Nano USB serial port",
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=60.0,
    )

    parser.add_argument(
        "--output-prefix",
        default="pipeline_a_live",
    )

    parser.add_argument(
        "--imu-ppg-model",
        default=("imu/with_ppg/hifd_imu_ppg_model.pth"),
    )

    parser.add_argument(
        "--audio-model",
        default=("audio_fall_detection/audio_model.pth"),
    )

    parser.add_argument(
        "--disable-audio",
        action="store_true",
    )

    parser.add_argument(
        "--disable-imu",
        action="store_true",
    )

    parser.add_argument(
        "--disable-ppg",
        action="store_true",
    )

    parser.add_argument(
        "--audio-drop-every",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--imu-drop-every",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--ppg-drop-every",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--audio-delay-ms",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--imu-delay-ms",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--ppg-delay-ms",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--inference-delay-ms",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--fault-start-sec",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--fault-end-sec",
        type=float,
        default=None,
    )

    args = parser.parse_args()

    asyncio.run(
        run_pipeline(
            port=args.port,
            duration=args.duration,
            output_prefix=args.output_prefix,
            imu_ppg_model=args.imu_ppg_model,
            audio_model_path=args.audio_model,
            audio_enabled=(not args.disable_audio),
            imu_enabled=(not args.disable_imu),
            ppg_enabled=(not args.disable_ppg),
            audio_drop_every=(args.audio_drop_every),
            imu_drop_every=(args.imu_drop_every),
            ppg_drop_every=(args.ppg_drop_every),
            audio_delay_ms=(args.audio_delay_ms),
            imu_delay_ms=(args.imu_delay_ms),
            ppg_delay_ms=(args.ppg_delay_ms),
            inference_delay_ms=(args.inference_delay_ms),
            fault_start_sec=args.fault_start_sec,
            fault_end_sec=args.fault_end_sec,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nPipeline A stopped.")
