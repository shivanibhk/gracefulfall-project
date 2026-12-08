# Pipeline B: IMU + audio only with C/E/F fallbacks.
## Second pipeline when PPG not available or
# limited compute so PPG is dropped.
#
# The controller can dynamically select:
# B: IMU + audio
# C: IMU only
# E: IMU threshold fallback (degraded BLE rate)
# F: audio only

import argparse
import asyncio
import time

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
from fault_injection import FaultProfile
from pipelines.runtime import (
    AUDIO_SAMPLE_RATE,
    AUDIO_WINDOW_SECONDS,
    CSVLogger,
    RollingRateTracker,
    create_imu_sample_logger,
    format_result,
    load_imu_model,
    open_ble_session,
    utc_timestamp,
)
from sensors.imu_stream import IMUBuffer

IMU_BUFFER_SIZE = 250

AUDIO_WINDOW_SAMPLES = int(AUDIO_SAMPLE_RATE * AUDIO_WINDOW_SECONDS)

IMU_TARGET_RATE = 50
IMU_WINDOW_SECONDS = 3.0

IMU_WINDOW_SAMPLES = int(IMU_TARGET_RATE * IMU_WINDOW_SECONDS)

# Minimum IMU rate to still consider the IMU stream alive for
# Pipeline E (threshold fallback). Between 5 Hz and 30 Hz, the
# controller degrades from B/C to E; below 5 Hz it falls back to F.
MIN_DEGRADED_IMU_RATE_HZ = 5.0

# Sliding window for measuring live IMU/audio sample rates so
# mid-run dropouts are detected quickly instead of waiting for
# a session-long cumulative average to decay.
RATE_WINDOW_SECONDS = 1.5
# The current SisFall model was trained with:
# 100 samples x 6 IMU channels.
#
# At 50 Hz, 100 samples represents approximately
# 2 seconds. The buffer is still 3 seconds so that
# future 3-second IMU models can be used.
IMU_MODEL_SAMPLES = 100

MIN_AUDIO_RATE_HZ = 8500.0

FALL_THRESHOLD = 0.80
ALERT_COOLDOWN_SECONDS = 5.0


class AlertPolicy:
    def __init__(self):
        self.last_alert_time = -float("inf")

    def update(self, fall_probability, motion=None):
        candidate = fall_probability >= FALL_THRESHOLD

        if motion is not None:
            candidate = candidate and motion["fall_signature"]

        cooldown_complete = (
            time.monotonic() - self.last_alert_time >= ALERT_COOLDOWN_SECONDS
        )

        alert = candidate and cooldown_complete

        if alert:
            self.last_alert_time = time.monotonic()

        return alert


def _fault_elapsed_ms(fault_time, now):
    if fault_time is None or now < fault_time:
        return ""

    return round((now - fault_time) * 1000.0, 2)


def create_loggers(output_prefix):
    imu_logger = create_imu_sample_logger(f"{output_prefix}_imu_samples.csv")

    inference_logger = CSVLogger(
        f"{output_prefix}_inference.csv",
        [
            "host_timestamp",
            "pipeline",
            "pipeline_switched",
            "switch_reason",
            "window_number",
            "inference_ms",
            "imu_available",
            "audio_available",
            "imu_rate_hz",
            "audio_rate_hz",
            "imu_sample_count",
            "audio_samples",
            "audio_frames",
            "audio_dropped_frames",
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
            "inference_completed",
        ],
    )

    switch_logger = CSVLogger(
        f"{output_prefix}_switches.csv",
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
            "imu_available",
            "audio_available",
        ],
    )

    return imu_logger, inference_logger, switch_logger


async def run_pipeline(
    duration,
    output_prefix,
    audio_enabled=True,
    imu_enabled=True,
    audio_drop_every=0,
    imu_drop_every=0,
    audio_delay_ms=0.0,
    imu_delay_ms=0.0,
    inference_delay_ms=0.0,
    fault_start_sec=0.0,
    fault_end_sec=None,
):
    print("Loading IMU model...")
    imu_model = load_imu_model("imu/sisfall_heavy_model.pth")

    print("Loading audio model...")
    audio_model = load_audio_model("audio_fall_detection/audio_model.pth")

    fault_profile = FaultProfile(
        audio_enabled=audio_enabled,
        imu_enabled=imu_enabled,
        audio_drop_every=audio_drop_every,
        imu_drop_every=imu_drop_every,
        audio_delay_ms=audio_delay_ms,
        imu_delay_ms=imu_delay_ms,
        inference_delay_ms=inference_delay_ms,
        fault_start_sec=fault_start_sec,
        fault_end_sec=fault_end_sec,
    )

    controller = PipelineController()
    alert_policy = AlertPolicy()
    imu_logger, inference_logger, switch_logger = create_loggers(output_prefix)

    imu_rate_tracker = RollingRateTracker(maximum_rate=50.0)
    audio_rate_tracker = RollingRateTracker(
        maximum_rate=AUDIO_SAMPLE_RATE,
    )

    try:
        async with open_ble_session(
            fault_profile,
            use_imu=imu_enabled,
            use_ppg=False,
            use_audio=audio_enabled,
            imu_buffer=IMUBuffer(
                window_size=IMU_BUFFER_SIZE,
                sample_logger=imu_logger.write,
            ),
        ) as session:
            print("Standalone Pipeline B running over BLE")

            last_inference_time = -float("inf")
            window_number = 0
            previous_pipeline = None
            previous_fault_active = False

            while time.monotonic() - session.session_start < duration:
                await asyncio.sleep(0.05)

                now = time.monotonic()
                elapsed = max(
                    now - session.session_start,
                    1e-6,
                )

                audio_stats = session.audio_stream.stats()

                imu_rate = imu_rate_tracker.update(
                    now,
                    session.imu_buffer.stats.sample_count,
                )

                audio_rate = audio_rate_tracker.update(
                    now,
                    audio_stats["samples_received"],
                )

                fault_active = fault_profile.is_fault_active(now)

                if fault_active != previous_fault_active:
                    print(
                        f"\n[FAULT {'ON' if fault_active else 'OFF'} "
                        f"at t={elapsed:.2f}s]"
                    )
                    previous_fault_active = fault_active

                health = SensorHealth(
                    imu_available=(
                        imu_enabled and imu_rate >= MIN_DEGRADED_IMU_RATE_HZ
                    ),
                    audio_available=(audio_enabled and audio_rate >= MIN_AUDIO_RATE_HZ),
                    ppg_available=False,
                    imu_rate_hz=imu_rate,
                    audio_rate_hz=audio_rate,
                    ble_latency_ms=0.0,
                    cpu_load=0.0,
                    mac_available=True,
                    nano_model_available=False,
                )

                controller_result = controller.update(health)
                selected_pipeline = controller_result["pipeline"]

                if controller_result["switched"]:
                    switch_logger.write(
                        {
                            "host_timestamp": utc_timestamp(),
                            "elapsed_sec": round(elapsed, 3),
                            "from_pipeline": previous_pipeline or "None",
                            "to_pipeline": selected_pipeline,
                            "switch_reason": controller_result["reason"],
                            "fault_active": fault_active,
                            "fault_start_sec": (
                                fault_start_sec if fault_profile.has_faults() else ""
                            ),
                            "fault_end_sec": (
                                fault_end_sec
                                if fault_profile.has_faults()
                                and fault_end_sec is not None
                                else ""
                            ),
                            "ms_since_fault_start": (
                                _fault_elapsed_ms(
                                    fault_profile.fault_start_monotonic(),
                                    now,
                                )
                            ),
                            "ms_since_fault_end": (
                                _fault_elapsed_ms(
                                    fault_profile.fault_end_monotonic(),
                                    now,
                                )
                            ),
                            "imu_rate_hz": round(imu_rate, 2),
                            "audio_rate_hz": round(audio_rate, 1),
                            "imu_available": health.imu_available,
                            "audio_available": health.audio_available,
                        }
                    )

                    print(f"\nPipeline switched: {controller_result['reason']}")

                previous_pipeline = selected_pipeline

                imu_ready = session.imu_buffer.ready()
                audio_ready = session.audio_stream.ready()

                if selected_pipeline == "B":
                    if not imu_ready or not audio_ready:
                        continue
                elif selected_pipeline == "C" or selected_pipeline == "E":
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

                if selected_pipeline == "B":
                    imu_window = session.imu_buffer.snapshot()
                    audio_window = session.audio_stream.snapshot()

                    imu_result = predict_imu(
                        imu_model,
                        imu_window[-IMU_MODEL_SAMPLES:],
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
                    imu_window = session.imu_buffer.snapshot()
                    imu_result = predict_imu(
                        imu_model,
                        imu_window[-IMU_MODEL_SAMPLES:],
                    )
                    motion = imu_result["motion"]

                elif selected_pipeline == "E":
                    imu_window = session.imu_buffer.snapshot()
                    motion = fall_motion_signature(imu_window[-IMU_MODEL_SAMPLES:])

                elif selected_pipeline == "F":
                    audio_result = predict_audio_samples(
                        audio_model,
                        session.audio_stream.snapshot(),
                    )

                if fusion_result is not None:
                    probability = fusion_result["fall_probability"]
                elif imu_result is not None:
                    probability = imu_result["fall_probability"]
                elif audio_result is not None:
                    probability = audio_result["fall_probability"]
                else:
                    probability = 0.0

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
                    f"\rWindow {window_number:04d} | "
                    f"pipeline={selected_pipeline} | "
                    f"inf={inference_ms:.1f}ms | "
                    f"IMU={imu_rate:.1f}Hz | "
                    f"audio={audio_rate:.0f}Hz | "
                    f"decision={decision} | "
                    f"alert={alert}",
                    end="",
                    flush=True,
                )

                inference_logger.write(
                    {
                        "host_timestamp": utc_timestamp(),
                        "pipeline": selected_pipeline,
                        "pipeline_switched": controller_result["switched"],
                        "switch_reason": controller_result["reason"],
                        "window_number": window_number,
                        "inference_ms": inference_ms,
                        "imu_available": health.imu_available,
                        "audio_available": health.audio_available,
                        "imu_rate_hz": imu_rate,
                        "audio_rate_hz": audio_rate,
                        "imu_sample_count": session.imu_buffer.stats.sample_count,
                        "audio_samples": audio_stats["samples_received"],
                        "audio_frames": audio_stats["frames_received"],
                        "audio_dropped_frames": audio_stats["dropped_frames"],
                        "imu_normal_probability": format_result(
                            imu_result,
                            "normal_probability",
                        ),
                        "imu_fall_probability": format_result(
                            imu_result,
                            "fall_probability",
                        ),
                        "audio_normal_probability": format_result(
                            audio_result,
                            "normal_probability",
                        ),
                        "audio_fall_probability": format_result(
                            audio_result,
                            "fall_probability",
                        ),
                        "fused_fall_probability": format_result(
                            fusion_result,
                            "fall_probability",
                        ),
                        "free_fall": format_result(motion, "free_fall"),
                        "impact": format_result(motion, "impact"),
                        "orientation_change": format_result(
                            motion,
                            "orientation_change",
                        ),
                        "post_event_quiet": format_result(
                            motion,
                            "post_event_quiet",
                        ),
                        "fall_signature": format_result(
                            motion,
                            "fall_signature",
                        ),
                        "decision": decision,
                        "decision_probability": probability,
                        "alert": alert,
                        "inference_completed": True,
                    }
                )

                if alert:
                    print(
                        f"\n\n*** FALL DETECTED BY PIPELINE {selected_pipeline} ***\n"
                    )

    finally:
        imu_logger.close()
        inference_logger.close()
        switch_logger.close()


def main():
    parser = argparse.ArgumentParser(description="Run standalone Pipeline B over BLE.")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument(
        "--output-prefix",
        default="pipeline_b_live",
    )
    parser.add_argument("--disable-audio", action="store_true")
    parser.add_argument("--disable-imu", action="store_true")
    parser.add_argument("--audio-drop-every", type=int, default=0)
    parser.add_argument("--imu-drop-every", type=int, default=0)
    parser.add_argument("--audio-delay-ms", type=float, default=0.0)
    parser.add_argument("--imu-delay-ms", type=float, default=0.0)
    parser.add_argument(
        "--inference-delay-ms",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--fault-start-sec",
        type=float,
        default=0.0,
        help="Seconds after startup to activate fault injection.",
    )
    parser.add_argument(
        "--fault-end-sec",
        type=float,
        default=None,
        help="Seconds after startup to clear fault injection.",
    )

    args = parser.parse_args()

    asyncio.run(
        run_pipeline(
            duration=args.duration,
            output_prefix=args.output_prefix,
            audio_enabled=not args.disable_audio,
            imu_enabled=not args.disable_imu,
            audio_drop_every=args.audio_drop_every,
            imu_drop_every=args.imu_drop_every,
            audio_delay_ms=args.audio_delay_ms,
            imu_delay_ms=args.imu_delay_ms,
            inference_delay_ms=args.inference_delay_ms,
            fault_start_sec=args.fault_start_sec,
            fault_end_sec=args.fault_end_sec,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nPipeline B stopped.")
