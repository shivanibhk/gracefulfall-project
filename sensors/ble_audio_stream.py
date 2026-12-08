"""Receive the Nano microphone stream over BLE notifications.

The firmware sends 4-bit IMA ADPCM samples reconstructed to int16 on the host.
Each notification contains:

    uint32 timestamp_ms
    uint16 sample_count
    uint8  encoding       (2 = IMA ADPCM)
    int16  predictor
    uint8  step_index
    uint8  packed samples (two nibbles per byte)
"""

import struct
import threading
import time
from collections import deque

import numpy as np
from bleak.exc import BleakError

AUDIO_UUID = "00002A58-0000-1000-8000-00805f9b34fb"

AUDIO_ENCODING_PCM8 = 1
AUDIO_ENCODING_IMA_ADPCM = 2

AUDIO_HEADER_FORMAT = "<IHBhB"
AUDIO_HEADER_SIZE = struct.calcsize(AUDIO_HEADER_FORMAT)

MAX_NOTIFICATION_SAMPLES = 468


IMA_INDEX_TABLE = np.asarray(
    [
        -1,
        -1,
        -1,
        -1,
        2,
        4,
        6,
        8,
        -1,
        -1,
        -1,
        -1,
        2,
        4,
        6,
        8,
    ],
    dtype=np.int32,
)


IMA_STEP_TABLE = np.asarray(
    [
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        16,
        17,
        19,
        21,
        23,
        25,
        28,
        31,
        34,
        37,
        41,
        45,
        50,
        55,
        60,
        66,
        73,
        80,
        88,
        97,
        107,
        118,
        130,
        143,
        157,
        173,
        190,
        209,
        230,
        253,
        279,
        307,
        337,
        371,
        408,
        449,
        494,
        544,
        598,
        658,
        724,
        796,
        876,
        963,
        1060,
        1166,
        1282,
        1411,
        1552,
        1707,
        1878,
        2066,
        2272,
        2499,
        2749,
        3024,
        3327,
        3660,
        4026,
        4428,
        4871,
        5358,
        5894,
        6484,
        7132,
        7845,
        8630,
        9493,
        10442,
        11487,
        12635,
        13899,
        15289,
        16818,
        18500,
        20350,
        22385,
        24623,
        27086,
        29794,
        32767,
    ],
    dtype=np.int32,
)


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

        try:
            if (
                self.started
                and active_client is not None
                and active_client.is_connected
            ):
                await active_client.stop_notify(AUDIO_UUID)

        except (
            BleakError,
            AttributeError,
        ):
            # The device may already have disconnected during shutdown.
            pass

        finally:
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
                "last_device_timestamp": (self.last_device_timestamp),
                "first_device_timestamp": (self.first_device_timestamp),
                "last_receive_monotonic": (self.last_receive_monotonic),
                "buffer_samples": len(self.buffer),
                "device_rate_hz": (self._measured_rate_hz_locked()),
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

            (
                timestamp,
                sample_count,
                encoding,
                predictor,
                step_index,
            ) = struct.unpack(
                AUDIO_HEADER_FORMAT,
                data[:AUDIO_HEADER_SIZE],
            )

            if encoding not in (
                AUDIO_ENCODING_PCM8,
                AUDIO_ENCODING_IMA_ADPCM,
            ):
                with self.lock:
                    self.invalid_frames += 1

                return

            if not (0 < sample_count <= MAX_NOTIFICATION_SAMPLES):
                with self.lock:
                    self.invalid_frames += 1

                return

            payload_bytes = (
                sample_count
                if encoding == AUDIO_ENCODING_PCM8
                else (sample_count - 1 + 1) // 2
            )

            end = AUDIO_HEADER_SIZE + payload_bytes

            if len(data) < end:
                with self.lock:
                    self.invalid_frames += 1

                return

            if encoding == AUDIO_ENCODING_PCM8:
                pcm8 = np.frombuffer(
                    data,
                    dtype=np.int8,
                    count=sample_count,
                    offset=AUDIO_HEADER_SIZE,
                ).astype(np.int16)

                samples = pcm8 * 256

            else:
                samples = self._decode_adpcm(
                    data[AUDIO_HEADER_SIZE:end],
                    sample_count,
                    predictor,
                    step_index,
                )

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

    @staticmethod
    def _decode_adpcm(
        payload,
        sample_count,
        predictor,
        step_index,
    ):
        output = np.empty(
            sample_count,
            dtype=np.int16,
        )

        predictor = int(predictor)
        step_index = int(
            np.clip(
                step_index,
                0,
                88,
            )
        )

        output[0] = predictor

        for sample_index in range(
            1,
            sample_count,
        ):
            packed = payload[(sample_index - 1) // 2]

            if (sample_index - 1) % 2 == 0:
                code = packed & 0x0F
            else:
                code = (packed >> 4) & 0x0F

            step = int(IMA_STEP_TABLE[step_index])

            difference = step >> 3

            if code & 1:
                difference += step >> 2

            if code & 2:
                difference += step >> 1

            if code & 4:
                difference += step

            if code & 8:
                predictor -= difference
            else:
                predictor += difference

            predictor = int(
                np.clip(
                    predictor,
                    -32768,
                    32767,
                )
            )

            step_index += int(IMA_INDEX_TABLE[code])

            step_index = int(
                np.clip(
                    step_index,
                    0,
                    88,
                )
            )

            output[sample_index] = predictor

        return output
