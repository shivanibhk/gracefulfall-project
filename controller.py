from dataclasses import dataclass


@dataclass
class SensorHealth:
    imu_available: bool
    audio_available: bool
    ppg_available: bool

    imu_rate_hz: float
    audio_rate_hz: float

    ble_latency_ms: float
    cpu_load: float

    mac_available: bool = True
    nano_model_available: bool = False

    ppg_rate_hz: float = 0.0
    ppg_quality: float = 0.0


class PipelineController:
    """
    Selects the best feasible pipeline.

    Pipeline A:
        IMU + audio + PPG on Mac

    Pipeline B:
        IMU + audio on Mac

    Pipeline C:
        IMU-only neural model on Mac

    Pipeline D:
        Lightweight local IMU model on Nano

    Pipeline E:
        IMU threshold fallback

    Pipeline F:
        Audio-only model on Mac
    """

    MIN_IMU_RATE_HZ = 30.0
    MIN_AUDIO_RATE_HZ = 8000.0
    MIN_PPG_RATE_HZ = 2.0

    def __init__(self):
        self.current_pipeline = None
        self.last_switch_reason = None

    def choose(self, health):
        # Pipeline A: full multimodal pipeline.
        if (
            health.imu_available
            and health.audio_available
            and health.ppg_available
            and health.mac_available
            and health.imu_rate_hz >= self.MIN_IMU_RATE_HZ
            and health.audio_rate_hz >= 14000.0
            and health.ppg_rate_hz >= self.MIN_PPG_RATE_HZ
            and health.ppg_quality >= 0.50
            and health.cpu_load < 0.80
        ):
            return "A"

        # Pipeline B: IMU + audio.
        if (
            health.imu_available
            and health.audio_available
            and health.mac_available
            and health.imu_rate_hz >= self.MIN_IMU_RATE_HZ
            and health.audio_rate_hz >= self.MIN_AUDIO_RATE_HZ
            and health.cpu_load < 0.90
        ):
            return "B"

        # Pipeline C: IMU-only neural model.
        if (
            health.imu_available
            and health.mac_available
            and health.imu_rate_hz >= self.MIN_IMU_RATE_HZ
        ):
            return "C"

        # Pipeline D: local Nano IMU model.
        if health.imu_available and health.nano_model_available:
            return "D"

        # Pipeline E: simple IMU threshold fallback.
        if health.imu_available:
            return "E"

        # Pipeline F: audio-only fallback.
        if (
            health.audio_available
            and health.mac_available
            and health.audio_rate_hz >= self.MIN_AUDIO_RATE_HZ
        ):
            return "F"

        return "UNAVAILABLE"

    def update(self, health):
        selected = self.choose(health)
        switched = selected != self.current_pipeline

        if switched:
            previous = self.current_pipeline
            self.current_pipeline = selected

            self.last_switch_reason = f"{previous} -> {selected}"

        return {
            "pipeline": self.current_pipeline,
            "switched": switched,
            "reason": self.last_switch_reason,
        }
