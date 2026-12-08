"""Adaptive Pipeline A runner with B/C/E/F fallbacks."""

import argparse
import asyncio
import csv
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from bleak import BleakClient, BleakScanner

from controller import PipelineController, SensorHealth
from detectors.audio_detector import (
    load_audio_model,
    predict_audio_samples,
)
from detectors.fusion_detector import fuse_predictions
from detectors.imu_detector import (
    fall_motion_signature,
    predict_imu,
)
from fault_injection import (
    FaultAwareIMUCallback,
    FaultAwarePPGCallback,
    FaultProfile,
)
from imu.imu_model import FallDetectorNN
from imu.with_ppg.nano_hifd_adapter import NanoHIFDAdapter
from sensors.audio_stream import AudioStream
from sensors.imu_stream import IMUBuffer
from sensors.ppg_stream import PPGBuffer


IMU_UUID = "00002A56-0000-1000-8000-00805f9b34fb"

PPG_UUID = "00002A57-0000-1000-8000-00805f9b34fb"

AUDIO_SAMPLE_RATE = 16000
AUDIO_WINDOW_SECONDS = 3.0

IMU_BUFFER_SIZE = 250
IMU_MODEL_SAMPLES = 100

MIN_DEGRADED_IMU_RATE_HZ = 5.0
MIN_AUDIO_RATE_HZ = 8000.0
MIN_PPG_RATE_HZ = 2.0
MIN_PPG_QUALITY = 0.50
RATE_WINDOW_SECONDS = 1.5

FALL_THRESHOLD = 0.80
ALERT_COOLDOWN_SECONDS = 5.0


class RollingRateTracker:
    def __init__(
        self,
        window_seconds=RATE_WINDOW_SECONDS,
    ):
        self.window_seconds = window_seconds
        self.history = deque()

    def update(self, now, total_samples):
        self.history.append((now, total_samples))

        cutoff = now - self.window_seconds

        while len(self.history) > 2 and self.history[0][0] < cutoff:
            self.history.popleft()

        if len(self.history) < 2:
            return 0.0

        old_time, old_count = self.history[0]

        elapsed = now - old_time

        if elapsed <= 1e-6:
            return 0.0

        return max(
            0.0,
            (total_samples - old_count) / elapsed,
        )


class TimestampedIMUBuffer(IMUBuffer):
    """
    Keep timestamps for HIFD while retaining
    the shared IMUBuffer API.
    """

    def __init__(
        self,
        window_size=250,
        sample_logger=None,
    ):
        super().__init__(
            window_size,
            sample_logger,
        )

        self.timestamped_buffer = deque(maxlen=window_size)

    def parse_packet(self, sender, data):
        try:
            parts = data.decode("utf-8").strip().split(",")

            if len(parts) == 7:
                timestamp = int(parts[0])

                values = [float(value) for value in parts[1:]]

                self.timestamped_buffer.append([timestamp, *values])

        except (
            UnicodeDecodeError,
            ValueError,
        ):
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
    def __init__(self, path, fields):
        self.file = Path(path).open(
            "w",
            newline="",
        )

        self.writer = csv.DictWriter(
            self.file,
            fieldnames=fields,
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

    def update(
        self,
        fall_probability,
        motion=None,
    ):
        candidate = fall_probability >= FALL_THRESHOLD

        if motion is not None:
            candidate = candidate and motion["fall_signature"]

        self.high_prediction_count = self.high_prediction_count + 1 if candidate else 0

        cooldown_complete = (
            time.monotonic() - self.last_alert_time >= ALERT_COOLDOWN_SECONDS
        )

        alert = self.high_prediction_count >= 1 and cooldown_complete

        if alert:
            self.last_alert_time = time.monotonic()
            self.high_prediction_count = 0

        return alert


def load_imu_model(path):
    model = FallDetectorNN()

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        checkpoint = checkpoint["model_state"]

    model.load_state_dict(checkpoint)
    model.eval()

    return model


def format_result(result, key):
    if result is None:
        return ""

    return result.get(key, "")


def create_loggers(prefix):
    inference_logger = CSVLogger(
        f"{prefix}_inference.csv",
        [
            "host_timestamp",
            "pipeline",
            "pipeline_switched",
            "switch_reason",
            "window_number",
            "inference_ms",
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
            "imu_normal_probability",
            "imu_fall_probability",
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

    switch_logger = CSVLogger(
        f"{prefix}_switches.csv",
        [
            "host_timestamp",
            "elapsed_sec",
            "from_pipeline",
            "to_pipeline",
            "switch_reason",
            "fault_active",
            "fault_start_sec",
            "fault_end_sec",
            "ms_since_fault_start",
            "ms_since_fault_end",
            "imu_rate_hz",
            "audio_rate_hz",
            "ppg_rate_hz",
            "ppg_quality",
        ],
    )

    return (
        inference_logger,
        switch_logger,
    )


async def find_nano():
    print("Scanning for NanoBLE...")

    discovered = await BleakScanner.discover(
        timeout=15,
        return_adv=True,
    )

    for _, result in discovered.items():
        device, advertisement = result

        if (device.name or "").lower() == "nanoble" or (
            advertisement.local_name or ""
        ).lower() == "nanoble":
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

    hifd_model = NanoHIFDAdapter(imu_ppg_model)

    print("Loading IMU fallback model...")

    imu_model = load_imu_model("imu/sisfall_heavy_model.pth")

    print("Loading audio model...")

    audio_model = load_audio_model(audio_model_path)

    imu_buffer = TimestampedIMUBuffer(IMU_BUFFER_SIZE)

    ppg_buffer = PPGBuffer(maxlen=IMU_BUFFER_SIZE)

    imu_callback = FaultAwareIMUCallback(
        imu_buffer,
        fault_profile,
    )

    ppg_callback = FaultAwarePPGCallback(
        ppg_buffer,
        fault_profile,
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

    (
        inference_logger,
        switch_logger,
    ) = create_loggers(output_prefix)

    imu_rate_tracker = RollingRateTracker()
    audio_rate_tracker = RollingRateTracker()
    ppg_rate_tracker = RollingRateTracker()

    nano = await find_nano()

    if nano is None:
        inference_logger.close()
        switch_logger.close()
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

            print("Adaptive Pipeline A running")

            session_start = time.monotonic()

            fault_profile.start_session(session_start)

            last_inference_time = -float("inf")

            window_number = 0
            previous_pipeline = None
            previous_fault_active = False

            try:
                while time.monotonic() - session_start < duration:
                    await asyncio.sleep(0.05)

                    now = time.monotonic()

                    elapsed = max(
                        now - session_start,
                        1e-6,
                    )

                    audio_stats = audio_stream.stats()

                    fault_active = fault_profile.is_fault_active(now)

                    if fault_active != previous_fault_active:
                        print(
                            f"\n[FAULT "
                            f"{'ON' if fault_active else 'OFF'} "
                            f"at t={elapsed:.2f}s]"
                        )

                        previous_fault_active = fault_active

                    imu_rate = imu_rate_tracker.update(
                        now,
                        imu_buffer.stats.sample_count,
                    )

                    audio_rate = audio_rate_tracker.update(
                        now,
                        audio_stats["samples_received"],
                    )

                    ppg_rate = ppg_rate_tracker.update(
                        now,
                        ppg_buffer.stats.sample_count,
                    )

                    ppg_quality = ppg_buffer.quality()

                    health = SensorHealth(
                        imu_available=(imu_rate >= MIN_DEGRADED_IMU_RATE_HZ),
                        audio_available=(audio_rate >= MIN_AUDIO_RATE_HZ),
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

                    if controller_result["switched"]:
                        fault_start = fault_profile.fault_start_monotonic()

                        fault_end = fault_profile.fault_end_monotonic()

                        since_start = ""
                        since_end = ""

                        if fault_start is not None and now >= fault_start:
                            since_start = round(
                                (now - fault_start) * 1000.0,
                                2,
                            )

                        if fault_end is not None and now >= fault_end:
                            since_end = round(
                                (now - fault_end) * 1000.0,
                                2,
                            )

                        switch_logger.write(
                            {
                                "host_timestamp": (
                                    datetime.now(timezone.utc).isoformat()
                                ),
                                "elapsed_sec": round(
                                    elapsed,
                                    3,
                                ),
                                "from_pipeline": (previous_pipeline or "None"),
                                "to_pipeline": (selected_pipeline),
                                "switch_reason": (controller_result["reason"]),
                                "fault_active": (fault_active),
                                "fault_start_sec": (fault_start),
                                "fault_end_sec": (fault_end),
                                "ms_since_fault_start": (since_start),
                                "ms_since_fault_end": (since_end),
                                "imu_rate_hz": round(
                                    imu_rate,
                                    2,
                                ),
                                "audio_rate_hz": round(
                                    audio_rate,
                                    1,
                                ),
                                "ppg_rate_hz": round(
                                    ppg_rate,
                                    2,
                                ),
                                "ppg_quality": round(
                                    ppg_quality,
                                    3,
                                ),
                            }
                        )

                        print(f"\nPipeline switched: {controller_result['reason']}")

                    previous_pipeline = selected_pipeline

                    imu_ready = imu_buffer.ready()

                    audio_ready = audio_stream.ready()

                    ppg_ready = ppg_buffer.usable(
                        min_rate_hz=(MIN_PPG_RATE_HZ),
                        min_quality=(MIN_PPG_QUALITY),
                    )

                    if selected_pipeline == "A":
                        if not imu_ready or not audio_ready or not ppg_ready:
                            continue

                    elif selected_pipeline == "B":
                        if not imu_ready or not audio_ready:
                            continue

                    elif selected_pipeline in (
                        "C",
                        "E",
                    ):
                        if not imu_ready:
                            continue

                    elif selected_pipeline == "F":
                        if not audio_ready:
                            continue

                    else:
                        print(
                            f"\rNo usable pipeline: {selected_pipeline}",
                            end="",
                            flush=True,
                        )
                        continue

                    if now - last_inference_time < AUDIO_WINDOW_SECONDS:
                        continue

                    last_inference_time = now
                    window_number += 1

                    infer_start = time.perf_counter()

                    fault_profile.delay_inference()

                    imu_result = None
                    audio_result = None
                    fusion_result = None
                    motion = None

                    if selected_pipeline == "A":
                        imu_rows = imu_buffer.timestamped_snapshot()

                        ppg_rows = ppg_buffer.snapshot()

                        if imu_rows is None or ppg_rows is None:
                            continue

                        imu_result = hifd_model.predict(
                            imu_rows,
                            ppg_rows,
                        )

                        audio_result = predict_audio_samples(
                            audio_model,
                            audio_stream.snapshot(),
                        )

                        motion_window = np.asarray(
                            [row[1:] for row in imu_rows[-IMU_MODEL_SAMPLES:]],
                            dtype=np.float32,
                        )

                        motion = fall_motion_signature(motion_window)

                        fusion_result = fuse_predictions(
                            imu_result,
                            audio_result,
                        )

                    elif selected_pipeline == "B":
                        imu_window = imu_buffer.snapshot()[-IMU_MODEL_SAMPLES:]

                        audio_window = audio_stream.snapshot()

                        imu_result = predict_imu(
                            imu_model,
                            imu_window,
                        )

                        audio_result = predict_audio_samples(
                            audio_model,
                            audio_window,
                        )

                        motion = imu_result["motion"]

                        fusion_result = fuse_predictions(
                            imu_result,
                            audio_result,
                        )

                    elif selected_pipeline == "C":
                        imu_window = imu_buffer.snapshot()[-IMU_MODEL_SAMPLES:]

                        imu_result = predict_imu(
                            imu_model,
                            imu_window,
                        )

                        motion = imu_result["motion"]

                    elif selected_pipeline == "E":
                        imu_window = imu_buffer.snapshot()[-IMU_MODEL_SAMPLES:]

                        motion = fall_motion_signature(imu_window)

                    elif selected_pipeline == "F":
                        audio_result = predict_audio_samples(
                            audio_model,
                            audio_stream.snapshot(),
                        )

                    if fusion_result is not None:
                        probability = fusion_result["fall_probability"]

                    elif imu_result is not None:
                        probability = imu_result["fall_probability"]

                    elif audio_result is not None:
                        probability = audio_result["fall_probability"]

                    else:
                        probability = (
                            1.0 if (motion and motion["fall_signature"]) else 0.0
                        )

                    decision = "fall" if probability >= FALL_THRESHOLD else "normal"

                    inference_ms = round(
                        (time.perf_counter() - infer_start) * 1000.0,
                        2,
                    )

                    alert = alert_policy.update(
                        probability,
                        motion,
                    )

                    print(
                        f"\rWindow "
                        f"{window_number:04d} | "
                        f"pipeline="
                        f"{selected_pipeline} | "
                        f"inf="
                        f"{inference_ms:.1f}ms | "
                        f"IMU="
                        f"{imu_rate:.1f}Hz | "
                        f"audio="
                        f"{audio_rate:.0f}Hz | "
                        f"PPG="
                        f"{ppg_rate:.1f}Hz | "
                        f"decision="
                        f"{decision} | "
                        f"alert="
                        f"{alert}",
                        end="",
                        flush=True,
                    )

                    inference_logger.write(
                        {
                            "host_timestamp": (datetime.now(timezone.utc).isoformat()),
                            "pipeline": (selected_pipeline),
                            "pipeline_switched": (controller_result["switched"]),
                            "switch_reason": (controller_result["reason"]),
                            "window_number": (window_number),
                            "inference_ms": (inference_ms),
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
                            "imu_normal_probability": (
                                format_result(
                                    imu_result,
                                    "normal_probability",
                                )
                            ),
                            "imu_fall_probability": (
                                format_result(
                                    imu_result,
                                    "fall_probability",
                                )
                            ),
                            "audio_normal_probability": (
                                format_result(
                                    audio_result,
                                    "normal_probability",
                                )
                            ),
                            "audio_fall_probability": (
                                format_result(
                                    audio_result,
                                    "fall_probability",
                                )
                            ),
                            "fused_fall_probability": (
                                format_result(
                                    fusion_result,
                                    "fall_probability",
                                )
                            ),
                            "free_fall": (
                                format_result(
                                    motion,
                                    "free_fall",
                                )
                            ),
                            "impact": (
                                format_result(
                                    motion,
                                    "impact",
                                )
                            ),
                            "orientation_change": (
                                format_result(
                                    motion,
                                    "orientation_change",
                                )
                            ),
                            "post_event_quiet": (
                                format_result(
                                    motion,
                                    "post_event_quiet",
                                )
                            ),
                            "fall_signature": (
                                format_result(
                                    motion,
                                    "fall_signature",
                                )
                            ),
                            "decision": decision,
                            "decision_probability": (probability),
                            "alert": alert,
                        }
                    )

                    if alert:
                        print(
                            f"\n\n*** FALL DETECTED BY "
                            f"PIPELINE "
                            f"{selected_pipeline} ***\n"
                        )

            finally:
                await client.stop_notify(IMU_UUID)

                await client.stop_notify(PPG_UUID)

    finally:
        audio_stream.stop()
        inference_logger.close()
        switch_logger.close()


def main():
    parser = argparse.ArgumentParser(description=("Run adaptive Pipeline A."))

    parser.add_argument(
        "--port",
        required=True,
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
            fault_start_sec=(args.fault_start_sec),
            fault_end_sec=(args.fault_end_sec),
        )
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nPipeline stopped.")
