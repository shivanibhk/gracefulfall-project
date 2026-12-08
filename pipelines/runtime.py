"""Shared runtime helpers for the standalone fall-detection pipelines."""

import csv
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch
from bleak import BleakClient, BleakScanner
from bleak.exc import BleakError

from fault_injection import (
    FaultAwareIMUCallback,
    FaultAwarePPGCallback,
)
from imu.imu_model import FallDetectorNN
from sensors.ble_audio_stream import BLEAudioStream
from sensors.imu_stream import (
    IMUBuffer,
    decode_imu_packet,
)
from sensors.ppg_stream import PPGBuffer

IMU_UUID = "00002A56-0000-1000-8000-00805f9b34fb"
PPG_UUID = "00002A57-0000-1000-8000-00805f9b34fb"

AUDIO_SAMPLE_RATE = 16000
AUDIO_WINDOW_SECONDS = 3.0
RATE_WINDOW_SECONDS = 1.5
STALE_BLE_TIMEOUT_S = 1.5
MIN_HEALTHY_RATE_HZ = 20.0
MAX_HEALTHY_GAP_MS = 300.0

IMU_SAMPLE_FIELDS = [
    "host_timestamp",
    "device_timestamp_ms",
    "ax",
    "ay",
    "az",
    "gx",
    "gy",
    "gz",
]

PPG_SAMPLE_FIELDS = [
    "host_timestamp",
    "device_timestamp_ms",
    "heart_rate",
    "spo2",
    "confidence",
    "status",
    "ir_led",
    "red_led",
    "r_value",
    "extended_status",
]


class CSVLogger:
    """Small flushing CSV logger shared by all pipeline entry points."""

    def __init__(self, path, fields):
        self.file = Path(path).open("w", newline="")
        self.writer = csv.DictWriter(
            self.file,
            fieldnames=fields,
        )
        self.writer.writeheader()

    def write(self, row):
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        if not self.file.closed:
            self.file.close()


def create_imu_sample_logger(path):
    return CSVLogger(path, IMU_SAMPLE_FIELDS)


def create_ppg_sample_logger(path):
    return CSVLogger(path, PPG_SAMPLE_FIELDS)


def audio_stream_status(
    stats,
    recent_rate_hz,
    *,
    minimum_rate_hz=8500.0,
    stale_timeout_s=STALE_BLE_TIMEOUT_S,
):
    """Classify the current BLE audio stream for evaluation logs."""
    if stats["samples_received"] <= 0:
        return "waiting"

    last_receive = stats.get("last_receive_monotonic")

    if last_receive is None or time.monotonic() - last_receive > stale_timeout_s:
        return "stale"

    if 0.0 < recent_rate_hz < minimum_rate_hz:
        return "degraded"

    return "nominal"


class AudioHealthMonitor:
    """Compatibility monitor for offline audio fault-injection tests."""

    def __init__(
        self,
        *,
        stale_timeout_s=STALE_BLE_TIMEOUT_S,
        minimum_rate_hz=8500.0,
    ):
        self.stale_timeout_s = stale_timeout_s
        self.minimum_rate_hz = minimum_rate_hz
        self.last_samples_received = 0
        self.last_update_time = None
        self.previous_samples = 0
        self.previous_time = None
        self.recent_rate_hz = 0.0

    def update(self, samples_received):
        now = time.monotonic()

        if self.previous_time is None:
            self.previous_time = now
            self.previous_samples = samples_received

        if samples_received > self.last_samples_received:
            self.last_samples_received = samples_received
            self.last_update_time = now

        elapsed = now - self.previous_time

        if elapsed >= 0.5:
            self.recent_rate_hz = (samples_received - self.previous_samples) / elapsed
            self.previous_time = now
            self.previous_samples = samples_received

        if self.last_update_time is None:
            return "waiting"

        if now - self.last_update_time > self.stale_timeout_s:
            return "stale"

        if 0.0 < self.recent_rate_hz < self.minimum_rate_hz:
            return "degraded"

        return "nominal"


class RollingRateTracker:
    """Estimate a recent receive rate from a cumulative sample count."""

    def __init__(
        self,
        window_seconds=RATE_WINDOW_SECONDS,
        maximum_rate=None,
    ):
        self.window_seconds = window_seconds
        self.maximum_rate = maximum_rate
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

        rate = max(
            0.0,
            (total_samples - old_count) / elapsed,
        )

        if self.maximum_rate is not None:
            rate = min(rate, self.maximum_rate)

        return rate


class TimestampedIMUBuffer(IMUBuffer):
    """IMU buffer variant that also preserves device timestamps for HIFD."""

    def __init__(self, window_size=250, sample_logger=None):
        super().__init__(window_size, sample_logger)
        self.timestamped_buffer = deque(maxlen=window_size)

    def parse_packet(self, sender, data):
        try:
            timestamp, values = decode_imu_packet(data)
            self.timestamped_buffer.append([timestamp, *values])
        except (UnicodeDecodeError, ValueError):
            pass

        super().parse_packet(sender, data)

    def timestamped_snapshot(self):
        if len(self.timestamped_buffer) < 2:
            return None

        return list(self.timestamped_buffer)


class BLEHealthMonitor:
    """Track packet freshness, receive rate, and timestamp gaps."""

    def __init__(self, window_len=50):
        self.recent_device_ts = deque(maxlen=window_len)
        self.recent_gaps_ms = deque(maxlen=window_len)
        self.last_packet_monotonic = None
        self.disconnected = False

    def on_packet(self, device_timestamp_ms):
        now = time.monotonic()
        self.last_packet_monotonic = now

        if self.recent_device_ts:
            gap = device_timestamp_ms - self.recent_device_ts[-1]

            if gap >= 0:
                self.recent_gaps_ms.append(gap)

        self.recent_device_ts.append(device_timestamp_ms)

    def on_disconnect(self, _client):
        self.disconnected = True

    def recent_rate_hz(self):
        if len(self.recent_device_ts) < 2:
            return 0.0

        elapsed_ms = self.recent_device_ts[-1] - self.recent_device_ts[0]

        if elapsed_ms <= 0:
            return 0.0

        return (len(self.recent_device_ts) - 1) / (elapsed_ms / 1000.0)

    def max_recent_gap_ms(self):
        if not self.recent_gaps_ms:
            return 0.0

        return max(self.recent_gaps_ms)

    def status(self):
        if self.disconnected:
            return "disconnected"

        if self.last_packet_monotonic is None:
            return "waiting"

        if time.monotonic() - self.last_packet_monotonic > STALE_BLE_TIMEOUT_S:
            return "stale"

        rate = self.recent_rate_hz()
        max_gap = self.max_recent_gap_ms()

        if (
            len(self.recent_device_ts) >= 10 and rate < MIN_HEALTHY_RATE_HZ
        ) or max_gap > MAX_HEALTHY_GAP_MS:
            return "lagged"

        return "nominal"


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


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat()


async def find_nano():
    print("Scanning for NanoBLE...")

    discovered = await BleakScanner.discover(
        timeout=15,
        return_adv=True,
    )

    for result in discovered.values():
        device, advertisement = result

        device_name = device.name or ""
        local_name = advertisement.local_name or ""

        if device_name.lower() == "nanoble" or local_name.lower() == "nanoble":
            return device

    return None


@dataclass
class BLEPipelineSession:
    client: BleakClient
    session_start: float
    imu_buffer: IMUBuffer
    ppg_buffer: PPGBuffer
    audio_stream: BLEAudioStream
    imu_callback: object
    ppg_callback: object


@asynccontextmanager
async def open_ble_session(
    fault_profile,
    *,
    use_imu=True,
    use_ppg=False,
    use_audio=True,
    audio_window_seconds=AUDIO_WINDOW_SECONDS,
    imu_buffer=None,
    ppg_buffer=None,
    disconnected_callback=None,
):
    """Open one Nano BLE session and subscribe to requested streams.

    The caller remains responsible only for inference. This helper owns
    discovery, connection setup, notification subscriptions, and cleanup.
    """

    nano = await find_nano()

    if nano is None:
        raise RuntimeError("NanoBLE was not found")

    if imu_buffer is None:
        imu_buffer = IMUBuffer(window_size=250)

    if ppg_buffer is None:
        ppg_buffer = PPGBuffer(maxlen=250)

    imu_callback = FaultAwareIMUCallback(
        imu_buffer,
        fault_profile,
    )

    ppg_callback = FaultAwarePPGCallback(
        ppg_buffer,
        fault_profile,
    )

    audio_stream = BLEAudioStream(
        sample_rate=AUDIO_SAMPLE_RATE,
        window_seconds=audio_window_seconds,
        frame_filter=fault_profile.keep_audio_frame,
        frame_delay=fault_profile.delay_audio,
    )

    session_start = time.monotonic()
    fault_profile.start_session(session_start)

    client_options = {}

    if disconnected_callback is not None:
        client_options["disconnected_callback"] = disconnected_callback

    async with BleakClient(
        nano.address,
        **client_options,
    ) as client:
        started_imu = False
        started_ppg = False
        started_audio = False

        try:
            if use_imu:
                await client.start_notify(
                    IMU_UUID,
                    imu_callback,
                )
                started_imu = True

            if use_ppg:
                await client.start_notify(
                    PPG_UUID,
                    ppg_callback,
                )
                started_ppg = True

            if use_audio:
                await audio_stream.start(client)
                started_audio = True

            yield BLEPipelineSession(
                client=client,
                session_start=session_start,
                imu_buffer=imu_buffer,
                ppg_buffer=ppg_buffer,
                audio_stream=audio_stream,
                imu_callback=imu_callback,
                ppg_callback=ppg_callback,
            )

        finally:
            if started_audio:
                await audio_stream.stop(client)

            if client.is_connected:
                if started_imu:
                    try:
                        await client.stop_notify(IMU_UUID)
                    except (BleakError, AttributeError):
                        pass

                if started_ppg:
                    try:
                        await client.stop_notify(PPG_UUID)
                    except (BleakError, AttributeError):
                        pass
