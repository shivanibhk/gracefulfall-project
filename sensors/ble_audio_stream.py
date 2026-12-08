"""Receive the Nano microphone stream over BLE notifications.

The firmware sends 8-bit PCM samples reconstructed to int16 on the host.
Each notification contains:

    uint32 timestamp_ms
    uint16 sample_count
    uint8  encoding       (1 = signed PCM8)
    int8   samples[sample_count]
"""

import struct
import threading
import time
from collections import deque

import numpy as np

AUDIO_UUID = "00002A58-0000-1000-8000-00805f9b34fb"
AUDIO_ENCODING_PCM8 = 1
AUDIO_HEADER_FORMAT = "<IHB"
AUDIO_HEADER_SIZE = struct.calcsize(AUDIO_HEADER_FORMAT)
MAX_NOTIFICATION_SAMPLES = 180


class BLEAudioStream:
    def __init__(
        self,
        sample_rate=16000,
        window_seconds=3.0,
        frame_filter=None,
        frame_delay=None,
    ):
        self.sample_rate = sample_rate
        self.window_size = int(sample_rate * window_seconds)

        self.frame_filter = frame_filter
        self.frame_delay = frame_delay

        self.buffer = deque(maxlen=self.window_size)

        self.lock = threading.Lock()
        self.frames_received = 0
        self.samples_received = 0
        self.dropped_frames = 0
        self.invalid_frames = 0
        self.last_device_timestamp = None
        self.first_device_timestamp = None
        self.last_frame_sample_count = 0
        self.last_receive_monotonic = None
        self.error = None
        self.frame_number = 0
        self.client = None
        self.started = False

    async def start(self, client):
        self.client = client
        self.reset_session()
        await client.start_notify(
            AUDIO_UUID,
            self._on_notification,
        )
        self.started = True

    async def stop(self, client=None):
        active_client = client or self.client

        if self.started and active_client is not None:
            await active_client.stop_notify(AUDIO_UUID)

        self.started = False
        self.client = None

    def reset_session(self):
        with self.lock:
            self.buffer.clear()
            self.frames_received = 0
            self.samples_received = 0
            self.dropped_frames = 0
            self.invalid_frames = 0
            self.last_device_timestamp = None
            self.first_device_timestamp = None
            self.last_frame_sample_count = 0
            self.last_receive_monotonic = None
            self.error = None
            self.frame_number = 0

    def ready(self):
        with self.lock:
            return len(self.buffer) >= self.window_size

    def snapshot(self):
        with self.lock:
            if len(self.buffer) < self.window_size:
                return None

            return np.asarray(
                list(self.buffer),
                dtype=np.int16,
            )

    def measured_rate_hz(self):
        with self.lock:
            return self._measured_rate_hz_locked()

    def _measured_rate_hz_locked(self):
        if self.first_device_timestamp is None or self.last_device_timestamp is None:
            return 0.0

        elapsed_ms = self.last_device_timestamp - self.first_device_timestamp

        elapsed_ms += self.last_frame_sample_count * 1000.0 / self.sample_rate

        if elapsed_ms <= 0:
            return 0.0

        return self.samples_received / (elapsed_ms / 1000.0)

    def stats(self):
        with self.lock:
            return {
                "frames_received": self.frames_received,
                "samples_received": self.samples_received,
                "dropped_frames": self.dropped_frames,
                "invalid_frames": self.invalid_frames,
                "last_device_timestamp": self.last_device_timestamp,
                "first_device_timestamp": self.first_device_timestamp,
                "last_receive_monotonic": self.last_receive_monotonic,
                "buffer_samples": len(self.buffer),
                "device_rate_hz": self._measured_rate_hz_locked(),
                "error": self.error,
            }

    def _on_notification(self, sender, data):
        try:
            self.frame_number += 1

            if self.frame_delay is not None:
                self.frame_delay()

            if self.frame_filter is not None and not self.frame_filter(
                self.frame_number
            ):
                with self.lock:
                    self.dropped_frames += 1
                return

            if len(data) < AUDIO_HEADER_SIZE:
                with self.lock:
                    self.invalid_frames += 1
                return

            timestamp, sample_count, encoding = struct.unpack(
                AUDIO_HEADER_FORMAT,
                data[:AUDIO_HEADER_SIZE],
            )

            if encoding != AUDIO_ENCODING_PCM8:
                with self.lock:
                    self.invalid_frames += 1
                return

            if not (0 < sample_count <= MAX_NOTIFICATION_SAMPLES):
                with self.lock:
                    self.invalid_frames += 1
                return

            end = AUDIO_HEADER_SIZE + sample_count

            if len(data) < end:
                with self.lock:
                    self.invalid_frames += 1
                return

            pcm8 = np.frombuffer(
                data,
                dtype=np.int8,
                count=sample_count,
                offset=AUDIO_HEADER_SIZE,
            ).astype(np.int16)

            # Re-expand signed PCM8 to approximately the original int16 scale.
            samples = pcm8 * 256

            with self.lock:
                if self.first_device_timestamp is None:
                    self.first_device_timestamp = timestamp

                self.last_device_timestamp = timestamp
                self.last_frame_sample_count = sample_count
                self.last_receive_monotonic = time.monotonic()
                self.buffer.extend(samples.tolist())
                self.frames_received += 1
                self.samples_received += sample_count

        except Exception as error:
            with self.lock:
                self.error = repr(error)
