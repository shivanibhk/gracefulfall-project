"""Record the Nano's IMU and biometric BLE characteristics to CSV."""

import argparse
import asyncio
import csv
import time

from bleak import BleakClient, BleakScanner


IMU_UUID = "00002A56-0000-1000-8000-00805f9b34fb"
PPG_UUID = "00002A57-0000-1000-8000-00805f9b34fb"


async def find_nano():
    devices = await BleakScanner.discover(timeout=10, return_adv=True)
    for _, result in devices.items():
        device, advertisement = result
        name = device.name or ""
        local_name = advertisement.local_name or ""
        print(f"Found BLE device: name={name!r}, local_name={local_name!r}, address={device.address}")
        if name.lower() == "nanoble" or local_name.lower() == "nanoble":
            return device
    return None


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="imu_ppg_recording.csv")
    parser.add_argument("--duration", type=float, default=30.0)
    args = parser.parse_args()

    nano = await find_nano()
    if nano is None:
        raise RuntimeError("NanoBLE was not found")

    with open(args.output, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "host_time", "stream", "device_ms", "v1", "v2", "v3",
            "v4", "v5", "v6", "v7", "v8",
        ])

        counts = {"imu": 0, "ppg": 0}
        first_values = {"imu": None, "ppg": None}

        def write_packet(stream, data):
            try:
                values = data.decode("utf-8").strip().split(",")
                writer.writerow([time.time(), stream, *values])
                handle.flush()
                counts[stream] += 1
                if first_values[stream] is None:
                    first_values[stream] = values
            except (UnicodeDecodeError, ValueError):
                pass

        async def report():
            while True:
                await asyncio.sleep(1.0)
                print(
                    f"IMU={counts['imu']} packets, "
                    f"PPG={counts['ppg']} packets | "
                    f"first IMU={first_values['imu']} | "
                    f"first PPG={first_values['ppg']}"
                )

        async with BleakClient(nano.address) as client:
            await client.start_notify(
                IMU_UUID,
                lambda sender, data: write_packet("imu", data),
            )
            await client.start_notify(
                PPG_UUID,
                lambda sender, data: write_packet("ppg", data),
            )
            print(f"Recording IMU + PPG for {args.duration:.1f}s")
            reporter = asyncio.create_task(report())
            try:
                await asyncio.sleep(args.duration)
            finally:
                reporter.cancel()


if __name__ == "__main__":
    asyncio.run(main())
