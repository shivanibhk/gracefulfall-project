import time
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
    Selects the best feasible pipeline using entry thresholds,
    leave thresholds, and hysteresis.

    A = IMU + audio + PPG
    B = IMU + audio
    C = IMU-only neural model
    D = Nano model
    E = IMU threshold fallback
    F = audio-only fallback
    """

    # Entry thresholds

    A_MIN_IMU_HZ = 33.0
    A_MIN_AUDIO_HZ = 9000.0
    A_MIN_PPG_HZ = 17.0
    A_MIN_PPG_QUALITY = 0.35

    B_MIN_IMU_HZ = 30.0
    B_MIN_AUDIO_HZ = 8500.0

    C_MIN_IMU_HZ = 25.0

    E_MIN_IMU_HZ = 5.0

    F_MIN_AUDIO_HZ = 8500.0

    # Leave thresholds

    A_LEAVE_IMU_HZ = 30.0
    A_LEAVE_AUDIO_HZ = 7500.0
    A_LEAVE_PPG_HZ = 15.0
    A_LEAVE_PPG_QUALITY = 0.25

    B_LEAVE_IMU_HZ = 25.0
    B_LEAVE_AUDIO_HZ = 7500.0

    C_LEAVE_IMU_HZ = 23.0

    E_LEAVE_IMU_HZ = 4.0

    F_LEAVE_AUDIO_HZ = 7500.0

    # Time heuristics

    ENTER_DWELL_SECONDS = 1.0
    EXIT_DWELL_SECONDS = 1.5

    def __init__(self):
        self.current_pipeline = None
        self.last_switch_reason = None

        self.pending_pipeline = None
        self.pending_since = None

    def _a_available(self, health):
        return (
            health.imu_available
            and health.audio_available
            and health.ppg_available
            and health.mac_available
            and health.imu_rate_hz >= self.A_MIN_IMU_HZ
            and health.audio_rate_hz >= self.A_MIN_AUDIO_HZ
            and health.ppg_rate_hz >= self.A_MIN_PPG_HZ
            and health.ppg_quality >= self.A_MIN_PPG_QUALITY
            and health.cpu_load < 0.80
        )

    def _b_available(self, health):
        return (
            health.imu_available
            and health.audio_available
            and health.mac_available
            and health.imu_rate_hz >= self.B_MIN_IMU_HZ
            and health.audio_rate_hz >= self.B_MIN_AUDIO_HZ
            and health.cpu_load < 0.90
        )

    def _c_available(self, health):
        return (
            health.imu_available
            and health.mac_available
            and health.imu_rate_hz >= self.C_MIN_IMU_HZ
        )

    def _e_available(self, health):
        return health.imu_available and health.imu_rate_hz >= self.E_MIN_IMU_HZ

    def _f_available(self, health):
        return (
            health.audio_available
            and health.mac_available
            and health.audio_rate_hz >= self.F_MIN_AUDIO_HZ
        )

    def choose(self, health):
        """
        Choose the highest-quality pipeline using entry thresholds.
        """

        if self._a_available(health):
            return "A"

        if self._b_available(health):
            return "B"

        if self._c_available(health):
            return "C"

        if health.imu_available and health.nano_model_available:
            return "D"

        if self._e_available(health):
            return "E"

        if self._f_available(health):
            return "F"

        return "UNAVAILABLE"

    def _can_hold_current_pipeline(self, health):
        """
        Determine whether the current pipeline can remain active
        using lower leave thresholds.
        """

        if self.current_pipeline == "A":
            return (
                health.imu_rate_hz >= self.A_LEAVE_IMU_HZ
                and health.audio_rate_hz >= self.A_LEAVE_AUDIO_HZ
                and health.ppg_rate_hz >= self.A_LEAVE_PPG_HZ
                and health.ppg_quality >= self.A_LEAVE_PPG_QUALITY
            )

        if self.current_pipeline == "B":
            return (
                health.imu_rate_hz >= self.B_LEAVE_IMU_HZ
                and health.audio_rate_hz >= self.B_LEAVE_AUDIO_HZ
            )

        if self.current_pipeline == "C":
            return health.imu_rate_hz >= self.C_LEAVE_IMU_HZ

        if self.current_pipeline == "D":
            return health.imu_available

        if self.current_pipeline == "E":
            return health.imu_rate_hz >= self.E_LEAVE_IMU_HZ

        if self.current_pipeline == "F":
            return health.audio_rate_hz >= self.F_LEAVE_AUDIO_HZ

        return False

    def _switch_to(self, selected):
        previous = self.current_pipeline

        self.current_pipeline = selected
        self.last_switch_reason = f"{previous} -> {selected}"

        self.pending_pipeline = None
        self.pending_since = None

    def update(self, health):
        now = time.monotonic()
        candidate = self.choose(health)

        # Initial state.
        if self.current_pipeline is None:
            self._switch_to(candidate)

            return {
                "pipeline": self.current_pipeline,
                "switched": True,
                "reason": self.last_switch_reason,
            }

        # No change is needed.
        if candidate == self.current_pipeline:
            self.pending_pipeline = None
            self.pending_since = None

            return {
                "pipeline": self.current_pipeline,
                "switched": False,
                "reason": self.last_switch_reason,
            }

        # If the current pipeline is still above its leave thresholds,
        # require the new candidate to remain valid for the entry dwell.
        current_can_hold = self._can_hold_current_pipeline(health)

        if current_can_hold:
            dwell_seconds = self.ENTER_DWELL_SECONDS
        else:
            dwell_seconds = self.EXIT_DWELL_SECONDS

        # Start or restart candidate timing.
        if self.pending_pipeline != candidate:
            self.pending_pipeline = candidate
            self.pending_since = now

            return {
                "pipeline": self.current_pipeline,
                "switched": False,
                "reason": self.last_switch_reason,
            }

        pending_duration = now - self.pending_since

        if pending_duration < dwell_seconds:
            return {
                "pipeline": self.current_pipeline,
                "switched": False,
                "reason": self.last_switch_reason,
            }

        self._switch_to(candidate)

        return {
            "pipeline": self.current_pipeline,
            "switched": True,
            "reason": self.last_switch_reason,
        }
