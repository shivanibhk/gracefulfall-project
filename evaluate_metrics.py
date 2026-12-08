import argparse
import csv
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


def parse_ts(ts_str):
    try:
        return float(ts_str)
    except ValueError:
        return datetime.fromisoformat(ts_str).timestamp()


def percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


def collect_prefixes(patterns, search_dir="results"):
    base = Path(search_dir) if Path(search_dir).exists() else Path(".")
    prefixes = set()
    for pat in patterns:
        for path in base.glob(f"{pat}_inference.csv"):
            prefixes.add(str(path).removesuffix("_inference.csv"))
    return sorted(prefixes)


def analyze_inference_latency(prefixes):
    by_pipeline = defaultdict(list)
    for prefix in prefixes:
        path = Path(f"{prefix}_inference.csv")
        with path.open("r", newline="") as f:
            for row in csv.DictReader(f):
                val = row.get("inference_ms", "")
                if val != "":
                    by_pipeline[row["pipeline"]].append(float(val))

    print("\n=== 1. Inference Latency by Pipeline (ms) ===")
    if not by_pipeline:
        print("No inference_ms entries found.")
        return

    print(
        f"{'Pipeline':<10} {'N':>4} {'Mean':>8} "
        f"{'Median':>8} {'P95':>8} {'Min':>8} {'Max':>8}"
    )
    print("-" * 58)
    for pipe in sorted(by_pipeline):
        vals = by_pipeline[pipe]
        print(
            f"{pipe:<10} {len(vals):>4} "
            f"{statistics.mean(vals):>8.2f} "
            f"{statistics.median(vals):>8.2f} "
            f"{percentile(vals, 95):>8.2f} "
            f"{min(vals):>8.2f} {max(vals):>8.2f}"
        )


def _numeric_values(rows, field):
    values = []

    for row in rows:
        value = row.get(field, "")

        if value in ("", None):
            continue

        try:
            values.append(float(value))
        except ValueError:
            continue

    return values


def analyze_runtime_health(prefixes):
    """Summarize pipeline selection and sensor health per recording."""
    print("\n=== 1b. Runtime Health and Pipeline Selection ===")
    print(
        f"{'Run':<34} {'Windows':>7} {'Pipelines':<18} "
        f"{'Alerts':>6} {'IMU Hz':>8} {'Audio Hz':>10} "
        f"{'PPG Hz':>8} {'PPG Q':>7}"
    )
    print("-" * 112)

    for prefix in prefixes:
        path = Path(f"{prefix}_inference.csv")

        if not path.exists():
            continue

        with path.open("r", newline="") as f:
            rows = list(csv.DictReader(f))

        if not rows:
            continue

        pipeline_counts = Counter(row.get("pipeline", "") for row in rows)
        pipeline_text = ",".join(
            f"{name}:{count}" for name, count in sorted(pipeline_counts.items())
        )
        alerts = sum(row.get("alert") == "True" for row in rows)

        imu = _numeric_values(rows, "imu_rate_hz")
        audio = _numeric_values(rows, "audio_rate_hz")
        ppg = _numeric_values(rows, "ppg_rate_hz")
        quality = _numeric_values(rows, "ppg_quality")

        def median_or_blank(values, digits=1):
            if not values:
                return "-"
            return f"{statistics.median(values):.{digits}f}"

        print(
            f"{prefix:<34} {len(rows):>7} {pipeline_text:<18} "
            f"{alerts:>6} {median_or_blank(imu):>8} "
            f"{median_or_blank(audio, 0):>10} "
            f"{median_or_blank(ppg):>8} "
            f"{median_or_blank(quality, 2):>7}"
        )


def analyze_switches(prefixes):
    print("\n=== 2. Pipeline Switching & Recovery Delays ===")
    found = False
    print(
        f"{'Run':<24} {'Transition':<14} {'Type':<10} "
        f"{'Delay (ms)':>10} {'IMU Hz':>8} {'Audio Hz':>10}"
    )
    print("-" * 82)

    for prefix in prefixes:
        path = Path(f"{prefix}_switches.csv")
        if not path.exists():
            continue
        with path.open("r", newline="") as f:
            for row in csv.DictReader(f):
                t_start = row.get("ms_since_fault_start", "")
                t_end = row.get("ms_since_fault_end", "")
                if t_end != "":
                    kind, delay = "recovery", float(t_end)
                elif t_start != "":
                    kind, delay = "degrade", float(t_start)
                else:
                    continue
                found = True
                trans = f"{row['from_pipeline']} -> {row['to_pipeline']}"
                print(
                    f"{prefix:<24} {trans:<14} {kind:<10} "
                    f"{delay:>10.1f} {float(row['imu_rate_hz']):>8.1f} "
                    f"{float(row['audio_rate_hz']):>10.0f}"
                )

    if not found:
        print("No mid-run switch latency rows found.")


def analyze_e2e_detection_latency(prefixes, lookback_sec=4.0, min_impact_g=1.8):
    print("\n=== 3. End-to-End Fall Detection Latency (Impact -> Alert) ===")
    print(f"{'Run':<24} {'Win':>4} {'Pipe':<5} {'Peak (g)':>9} {'E2E Delay (s)':>14}")
    print("-" * 62)

    all_delays = []
    for prefix in prefixes:
        imu_path = Path(f"{prefix}_imu_samples.csv")
        inf_path = Path(f"{prefix}_inference.csv")
        if not imu_path.exists() or not inf_path.exists():
            continue

        imu_samples = []
        with imu_path.open("r", newline="") as f:
            for row in csv.DictReader(f):
                ts = parse_ts(row["host_timestamp"])
                mag = math.sqrt(
                    float(row["ax"]) ** 2
                    + float(row["ay"]) ** 2
                    + float(row["az"]) ** 2
                )
                imu_samples.append((ts, mag))

        with inf_path.open("r", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("alert") != "True":
                    continue
                pipe = row["pipeline"]
                if pipe == "F":
                    continue  # No IMU impact reference in audio-only mode

                t_alert = parse_ts(row["host_timestamp"])
                window_samples = [
                    (ts, mag)
                    for ts, mag in imu_samples
                    if t_alert - lookback_sec <= ts <= t_alert
                ]
                if not window_samples:
                    continue

                t_impact, peak_g = max(window_samples, key=lambda x: x[1])
                if peak_g < min_impact_g:
                    continue

                delay_s = t_alert - t_impact
                all_delays.append(delay_s)
                print(
                    f"{prefix:<24} {int(row['window_number']):>4} "
                    f"{pipe:<5} {peak_g:>9.2f} {delay_s:>14.3f}"
                )

    if all_delays:
        print("-" * 62)
        print(
            f"Summary (N={len(all_delays)}): "
            f"mean={statistics.mean(all_delays):.3f}s, "
            f"median={statistics.median(all_delays):.3f}s, "
            f"min={min(all_delays):.3f}s, max={max(all_delays):.3f}s"
        )
    else:
        print("No IMU-backed alerts with impact >= 1.8g found.")


def main():
    parser = argparse.ArgumentParser(
        description="Compute latency and switching metrics from pipeline logs."
    )
    parser.add_argument(
        "patterns",
        nargs="*",
        default=[
            "eval_switch_*",
            "phase3_*",
            "pipeline_a_*",
        ],
        help=(
            "Output prefix glob patterns (default: eval_switch_* phase3_* pipeline_a_*)"
        ),
    )
    args = parser.parse_args()
    prefixes = collect_prefixes(args.patterns)
    if not prefixes:
        print("No matching *_inference.csv files found.")
        return

    print(f"Found {len(prefixes)} runs: {', '.join(prefixes)}")
    analyze_inference_latency(prefixes)
    analyze_runtime_health(prefixes)
    analyze_switches(prefixes)
    analyze_e2e_detection_latency(prefixes)


if __name__ == "__main__":
    main()
