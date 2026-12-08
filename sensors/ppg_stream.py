import struct
import time
from collections import deque
from dataclasses import dataclass

PPG_BINARY_FORMAT = "<IHHBBIIhB"
PPG_BINARY_SIZE = struct.calcsize(PPG_BINARY_FORMAT)


def decode_ppg_packet(data):
    """Decode binary PPG packets, with ASCII compatibility."""
    if len(data) == PPG_BINARY_SIZE:
        (
            timestamp,
            heart_rate,
            spo2,
            confidence,
            status,
            ir_led,
            red_led,
            r_value_x100,
            extended_status,
        ) = struct.unpack(
            PPG_BINARY_FORMAT,
            data,
        )

        return [
            float(timestamp),
            float(heart_rate),
            float(spo2),
            float(confidence),
            float(status),
            float(ir_led),
            float(red_led),
            r_value_x100 / 100.0,
            float(extended_status),
        ]

    parts = data.decode("utf-8").strip().split(",")

    if len(parts) != 9:
        raise ValueError("expected nine PPG fields")

    return [float(value) for value in parts]


@dataclass
class PPGStats:
    sample_count: int = 0
    valid_count: int = 0
    malformed_packets: int = 0
    first_timestamp: int | None = None
    last_timestamp: int | None = None


class PPGBuffer:
    def __init__(self, maxlen=250, sample_logger=None):
        self.buffer = deque(maxlen=maxlen)
        self.stats = PPGStats()
        self.sample_logger = sample_logger

    def parse_packet(self, sender, data):
        try:
            values = decode_ppg_packet(data)
            timestamp = int(values[0])

            self.buffer.append(values)

            if self.stats.first_timestamp is None:
                self.stats.first_timestamp = timestamp

            self.stats.last_timestamp = timestamp
            self.stats.sample_count += 1

            if values[1] > 0 and values[3] > 0:
                self.stats.valid_count += 1

            if self.sample_logger is not None:
                self.sample_logger(
                    {
                        "host_timestamp": time.time(),
                        "device_timestamp_ms": timestamp,
                        "heart_rate": values[1],
                        "spo2": values[2],
                        "confidence": values[3],
                        "status": values[4],
                        "ir_led": values[5],
                        "red_led": values[6],
                        "r_value": values[7],
                        "extended_status": values[8],
                    }
                )

        except (
            UnicodeDecodeError,
            ValueError,
            struct.error,
        ):
            self.stats.malformed_packets += 1

    def snapshot(self):
        return list(self.buffer)

    def ready(self, seconds=2.0):
        if len(self.buffer) < 2:
            return False

        elapsed_ms = self.buffer[-1][0] - self.buffer[0][0]

        return elapsed_ms >= seconds * 1000

    def measured_rate_hz(self):
        if self.stats.first_timestamp is None:
            return 0.0

        elapsed_seconds = (
            self.stats.last_timestamp - self.stats.first_timestamp
        ) / 1000.0

        if elapsed_seconds <= 0:
            return 0.0

        return self.stats.sample_count / elapsed_seconds

    def quality(self):
        if self.stats.sample_count == 0:
            return 0.0

        return self.stats.valid_count / self.stats.sample_count

    def usable(
        self,
        min_rate_hz=30.0,
        min_quality=0.50,
    ):
        return (
            self.ready()
            and self.measured_rate_hz() >= min_rate_hz
            and self.quality() >= min_quality
        )
