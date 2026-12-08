import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class FaultProfile:
    audio_enabled: bool = True
    imu_enabled: bool = True
    ppg_enabled: bool = True

    audio_drop_every: int = 0
    imu_drop_every: int = 0
    ppg_drop_every: int = 0

    audio_delay_ms: float = 0.0
    imu_delay_ms: float = 0.0
    ppg_delay_ms: float = 0.0

    inference_delay_ms: float = 0.0

    fault_start_sec: float = 0.0
    fault_end_sec: float | None = None
    session_start: float | None = None

    def start_session(self, start_time=None):
        self.session_start = time.monotonic() if start_time is None else start_time

    def has_faults(self):
        return (
            not self.audio_enabled
            or not self.imu_enabled
            or not self.ppg_enabled
            or self.audio_drop_every > 0
            or self.imu_drop_every > 0
            or self.ppg_drop_every > 0
            or self.audio_delay_ms > 0
            or self.imu_delay_ms > 0
            or self.ppg_delay_ms > 0
            or self.inference_delay_ms > 0
        )

    def fault_start_monotonic(self):
        if not self.has_faults() or self.session_start is None:
            return None
        return self.session_start + self.fault_start_sec

    def fault_end_monotonic(self):
        if (
            not self.has_faults()
            or self.session_start is None
            or self.fault_end_sec is None
        ):
            return None
        return self.session_start + self.fault_end_sec

    def is_fault_active(self, now=None):
        if not self.has_faults():
            return False

        if self.session_start is None:
            return self.fault_start_sec <= 0.0

        current = time.monotonic() if now is None else now
        elapsed = current - self.session_start

        if elapsed < self.fault_start_sec:
            return False

        return not (self.fault_end_sec is not None and elapsed >= self.fault_end_sec)

    def keep_audio_frame(self, frame_number):
        if not self.is_fault_active():
            return True

        if not self.audio_enabled:
            return False

        return not (
            self.audio_drop_every > 0 and frame_number % self.audio_drop_every == 0
        )

    def keep_imu_packet(self, packet_number):
        if not self.is_fault_active():
            return True

        if not self.imu_enabled:
            return False

        return not (
            self.imu_drop_every > 0 and packet_number % self.imu_drop_every == 0
        )

    def keep_ppg_packet(self, packet_number):
        if not self.is_fault_active():
            return True

        if not self.ppg_enabled:
            return False

        return not (
            self.ppg_drop_every > 0 and packet_number % self.ppg_drop_every == 0
        )

    def delay_audio(self):
        if self.is_fault_active() and self.audio_delay_ms > 0:
            time.sleep(self.audio_delay_ms / 1000.0)

    def delay_imu(self):
        if self.is_fault_active() and self.imu_delay_ms > 0:
            time.sleep(self.imu_delay_ms / 1000.0)

    def delay_ppg(self):
        if self.is_fault_active() and self.ppg_delay_ms > 0:
            time.sleep(self.ppg_delay_ms / 1000.0)

    def delay_inference(self):
        if self.is_fault_active() and self.inference_delay_ms > 0:
            time.sleep(self.inference_delay_ms / 1000.0)


class FaultAwareIMUCallback:
    """
    Adapter between Bleak and IMUBuffer.

    Bleak calls this object whenever an IMU
    notification arrives.
    """

    def __init__(
        self,
        imu_buffer,
        fault_profile,
    ):
        self.imu_buffer = imu_buffer
        self.fault_profile = fault_profile

        self.packet_number = 0
        self.accepted_packets = 0
        self.dropped_packets = 0

    def __call__(self, sender, data):
        self.packet_number += 1

        self.fault_profile.delay_imu()

        keep_packet = self.fault_profile.keep_imu_packet(self.packet_number)

        if not keep_packet:
            self.dropped_packets += 1
            return

        self.accepted_packets += 1

        self.imu_buffer.parse_packet(
            sender,
            data,
        )

    def stats(self):
        return {
            "packets_seen": self.packet_number,
            "packets_accepted": (self.accepted_packets),
            "packets_dropped": (self.dropped_packets),
        }


class FaultAwarePPGCallback:
    """Apply the configured fault profile to PPG notifications."""

    def __init__(self, ppg_buffer, fault_profile):
        self.ppg_buffer = ppg_buffer
        self.fault_profile = fault_profile

        self.packet_number = 0
        self.accepted_packets = 0
        self.dropped_packets = 0

    def __call__(self, sender, data):
        self.packet_number += 1

        self.fault_profile.delay_ppg()

        keep_packet = self.fault_profile.keep_ppg_packet(self.packet_number)

        if not keep_packet:
            self.dropped_packets += 1
            return

        self.accepted_packets += 1
        self.ppg_buffer.parse_packet(sender, data)

    def stats(self):
        return {
            "packets_seen": self.packet_number,
            "packets_accepted": self.accepted_packets,
            "packets_dropped": self.dropped_packets,
        }
