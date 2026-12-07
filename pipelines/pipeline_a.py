#Pipeline A: IMU + audio + PPG on MAC
#Best-quality pipeline when all sensors and compute are available.

import argparse
import asyncio
import time
from collections import deque

import torch
from bleak import BleakClient, BleakScanner

from audio_fall_detection.predict_audio import load_model as load_audio_model
from detectors.audio_detector import predict_audio_samples
from imu.with_ppg.nano_hifd_adapter import NanoHIFDAdapter
from sensors.audio_stream import AudioStream

IMU_UUID = "00002A56-0000-1000-8000-00805f9b34fb"
PPG_UUID = "00002A57-0000-1000-8000-00805f9b34fb"
AUDIO_RATE = 16000
AUDIO_SECONDS = 3.0
FALL_THRESHOLD = 0.80


async def find_nano():
    devices = await BleakScanner.discover(timeout=10, return_adv=True)
    for _, result in devices.values():
        device, advertisement = result
        if ((device.name or "").lower() == "nanoble"
                or (advertisement.local_name or "").lower() == "nanoble"):
            return device
    return None


def parse_imu(data):
    values = data.decode().strip().split(",")
    if len(values) != 7:
        return None
    return [float(value) for value in values]


def parse_ppg(data):
    values = data.decode().strip().split(",")
    if len(values) != 9:
        return None
    # timestamp, HR, SpO2, confidence, status, IR, RED, R, extended status
    return [float(value) for value in values]


async def run(args):
    nano = await find_nano()
    if nano is None:
        raise RuntimeError("NanoBLE was not found")

    imu_rows = deque(maxlen=250)
    ppg_rows = deque(maxlen=250)

    def on_imu(sender, data):
        row = parse_imu(data)
        if row is not None:
            imu_rows.append(row)

    def on_ppg(sender, data):
        row = parse_ppg(data)
        if row is not None:
            ppg_rows.append(row)

    adapter = NanoHIFDAdapter(args.imu_ppg_model)
    audio_model = load_audio_model(args.audio_model)
    audio_stream = AudioStream(
        port=args.port,
        sample_rate=AUDIO_RATE,
        window_seconds=AUDIO_SECONDS,
    )

    audio_stream.open()
    audio_stream.start_streaming()

    async with BleakClient(nano.address) as client:
        await client.start_notify(IMU_UUID, on_imu)
        await client.start_notify(PPG_UUID, on_ppg)
        print("Pipeline A running")

        start = time.monotonic()
        last_inference = 0.0
        try:
            while time.monotonic() - start < args.duration:
                await asyncio.sleep(0.05)
                now = time.monotonic()
                if now - last_inference < 0.5:
                    continue
                last_inference = now

                imu_result = adapter.predict(list(imu_rows), list(ppg_rows))
                audio_result = None
                if audio_stream.ready():
                    audio_result = predict_audio_samples(
                        audio_model,
                        audio_stream.snapshot(),
                    )

                if imu_result is None and audio_result is None:
                    print("waiting for synchronized IMU/PPG and audio windows")
                    continue

                p_imu = (imu_result or {}).get("fall_probability")
                p_audio = (audio_result or {}).get("fall_probability")
                if p_imu is not None and p_audio is not None:
                    fused = 0.65 * p_imu + 0.35 * p_audio
                elif p_imu is not None:
                    fused = p_imu
                else:
                    fused = p_audio

                print(
                    f"P(imu+ppg)={p_imu if p_imu is not None else float('nan'):.3f} "
                    f"P(audio)={p_audio if p_audio is not None else float('nan'):.3f} "
                    f"P(fused)={fused:.3f} "
                    f"decision={'FALL' if fused >= FALL_THRESHOLD else 'normal'}"
                )
        finally:
            audio_stream.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True)
    parser.add_argument("--imu-ppg-model", default="imu/with_ppg/hifd_imu_ppg_model.pth")
    parser.add_argument("--audio-model", default="audio_fall_detection/audio_model.pth")
    parser.add_argument("--duration", type=float, default=60.0)
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
