"""Run the repeatable live fault scenarios for full sadaptive Pipeline A.

Each scenario runs in its own process and writes the raw sensor, inference,
and switch CSV files using a unique output prefix. The NanoBLE connection is
released between scenarios.
"""

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

SCENARIOS = {
    # Healthy full system.
    "baseline": [],
    # Permanent sensor-availability cases.
    "no_ppg": ["--disable-ppg"],
    "no_audio": ["--disable-audio"],
    "no_imu": ["--disable-imu"],
    "no_imu_no_audio": [
        "--disable-imu",
        "--disable-audio",
    ],
    # Sustained packet-loss cases.
    "ppg_drop_every_2": ["--ppg-drop-every", "2"],
    "audio_drop_every_2": ["--audio-drop-every", "2"],
    "imu_drop_every_3": ["--imu-drop-every", "3"],
    # Sustained delay/rate-pressure cases.
    "slow_ppg": ["--ppg-delay-ms", "150"],
    "slow_audio": ["--audio-delay-ms", "100"],
    "slow_imu": ["--imu-delay-ms", "30"],
    "slow_inference": ["--inference-delay-ms", "100"],
    # Timed recovery cases. The sensor is healthy before and after the
    # injected fault, so these measure degradation and recovery switching.
    "timed_ppg_outage": [
        "--disable-ppg",
        "--fault-start-sec",
        "5",
        "--fault-end-sec",
        "20",
    ],
    "timed_audio_outage": [
        "--disable-audio",
        "--fault-start-sec",
        "5",
        "--fault-end-sec",
        "20",
    ],
    "timed_imu_outage": [
        "--disable-imu",
        "--fault-start-sec",
        "5",
        "--fault-end-sec",
        "20",
    ],
    "timed_audio_ppg_outage": [
        "--disable-audio",
        "--disable-ppg",
        "--fault-start-sec",
        "5",
        "--fault-end-sec",
        "20",
    ],
    "timed_full_outage": [
        "--disable-imu",
        "--disable-audio",
        "--disable-ppg",
        "--fault-start-sec",
        "5",
        "--fault-end-sec",
        "20",
    ],
}


def main():
    parser = argparse.ArgumentParser(
        description="Run repeatable adaptive Pipeline A scenarios."
    )
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=sorted(SCENARIOS),
        help="Run only the named scenarios.",
    )
    parser.add_argument(
        "--imu-ppg-model",
        default="imu/with_ppg/hifd_imu_ppg_model.pth",
    )
    parser.add_argument(
        "--audio-model",
        default="audio_fall_detection/audio_model.pth",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    names = args.only or list(SCENARIOS)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for name in names:
        prefix = output_dir / f"pipeline_a_{timestamp}_{name}"
        command = [
            sys.executable,
            "-m",
            "pipelines.pipeline_a",
            "--duration",
            str(args.duration),
            "--output-prefix",
            str(prefix),
            "--imu-ppg-model",
            args.imu_ppg_model,
            "--audio-model",
            args.audio_model,
            *SCENARIOS[name],
        ]

        print(f"\n=== Running Pipeline A scenario: {name} ===")
        print(" ".join(command))

        result = subprocess.run(command, check=False)

        if result.returncode != 0:
            raise SystemExit(
                f"Scenario {name!r} failed with exit code {result.returncode}."
            )

    print(f"\nPipeline A results written to {output_dir}")


if __name__ == "__main__":
    main()
