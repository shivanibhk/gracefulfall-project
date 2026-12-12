# Reproducing GracefulFall Results

This guide covers both **offline reproduction** (no hardware required, using committed traces and unit tests) and **live hardware experiments** (Arduino Nano 33 BLE Sense Rev2 + Mac host).

## 1. Tested Environment & Installation

- **OS:** macOS (Apple Silicon / MacBook Pro, tested on macOS 15+)
- **Python:** 3.11+ (Conda environment `ecem202a`)
- **Dependencies (`requirements.txt`):** `bleak>=0.22`, `numpy>=1.24`, `pyserial>=3.5`, `scipy>=1.10`, `scikit-learn>=1.3`, `torch>=2.1`, (plus `librosa` / audio feature libraries if running live audio CNN)
- **Hardware (for live runs only):** Arduino Nano 33 BLE Sense Rev2 powered over USB to laptop/power bank; IMU, PPG, and audio are received over BLE.

```bash
conda create -n ecem202a python=3.11 -y
conda activate ecem202a
pip install -r requirements.txt
```


## 2. Reproducing Reported Metrics (No Hardware Required)
All reported latency and switching numbers can be reproduced directly from the committed CSV traces in results/ (~700 KB total):

A. Reproduce Inference Latency, Switching Delays, and E2E Fall Latency
```bash
python evaluate_metrics.py
```
B. Run Offline Degradation Hierarchy Tests (B -> C -> E -> F -> D)
```bash
python -m tools.test_fault_injection --csv results/real_imu_run.csv
```
Expected Output: 4/4 tests pass (Nominal -> B, Audio Stall -> C, BLE Lag -> E, BLE Stale + Audio Alive -> F / Full Outage -> D).


## 3. Datasets & Model Weights

### SisFall

SisFall Dataset (IMU): Publicly available fall & ADL accelerometer dataset (Sucerquia et al., Sensors 2017). Place raw files under SisFall/ (excluded from Git via .gitignore).

To retrain and export Pipeline D (`arduino/tiny_model.h`):

```bash
python imu/train_export_pipeline_d.py --sisfall-dir ./SisFall/SisFall_dataset --epochs 200 --output-header arduino/tiny_model.h
```



### HIFD: IMU + Heart rate model

Pipeline A's IMU+PPG branch is trained from the
[HIFD Heart Rate & IMU fall-detection dataset](https://github.com/nhoyh/HR_IMU_falldetection_dataset).

Important compatibility note: HIFD's `heart` signal and the Nano's MAX30101 IR signal are not identical measurements. `imu/with_ppg/nano_hifd_adapter.py`
resamples the live streams to a 100-sample, two-second window, removes the
approximate acceleration gravity component, normalizes the PPG shape, and
applies the HIFD training normalization. Treat this as a reproducible research
baseline; a stronger final model should be retrained with labeled Nano sensor
captures.

### 3.3 SAFE audio dataset for Pipeline A/B/F

The audio CNN is trained from the
[SAFE Fall Audio Detection Dataset on Kaggle](https://www.kaggle.com/datasets/antonygarciag/fall-audio-detection-dataset).

The audio preprocessing resamples to 16 kHz, converts a three-second mono
window to a normalized 64-bin log-mel spectrogram, and pads or truncates files
to that three-second window. The live BLE audio stream is therefore expected
to represent the same 16 kHz time scale, even if the measured host delivery
rate is lower because of BLE packet loss.

## 4. Running Live Hardware Experiments
a. Flash firmware in wearable-node/ to the Arduino Nano 33 BLE Sense Rev2 and power it.
b. The Python pipelines discover the NanoBLE device and receive IMU, PPG, and audio data over BLE.
c. A serial monitor is only needed for firmware diagnostics; the live pipeline commands do not require a port argument.

### 4.1 Standalone Pipeline Smoke Tests (Individual Tiers)
Run each fallback tier independently to verify sensor streaming, inference latency, and logging:

```bash
# Pipeline C: IMU-only CNN on Mac + record raw IMU trace for offline replay
python -m pipelines.pipeline_c --duration 30 --output test_c.csv --imu-log real_imu_run.csv

# Replay the newly recorded IMU trace through the offline fault-injection harness
python -m tools.test_fault_injection --csv real_imu_run.csv

# Pipeline E: Rate-invariant IMU threshold fallback on Mac
python -m pipelines.pipeline_e --duration 30 --output test_e.csv \
  --imu-log real_imu_e.csv

# Pipeline F: Audio-only CNN emergency fallback on Mac
python -m pipelines.pipeline_f --duration 30 --output test_f.csv
```

### 4.2 Current system without PPG: Pipelines B–F (Phase 3 Steady-State Evaluation)

These tests cover the current fallback system when the PPG sensor is not
connected or is intentionally excluded. Pipeline B is the highest-capability
path in this configuration; the controller degrades through C, E, and F.

Each command runs the adaptive controller (pipelines/pipeline_b.py) under a constant sensor condition for 30 seconds (20 seconds for full outage) and writes raw IMU samples,
inference rows, and switch rows.

```bash
# 1. Nominal operation (IMU + Audio healthy -> stays in Pipeline B)
python -m pipelines.pipeline_b --duration 30 \
  --output-prefix phase3_nominal

# 2. Audio outage (microphone stream disabled -> degrades to Pipeline C)
python -m pipelines.pipeline_b --duration 30 \
  --disable-audio --output-prefix phase3_no_audio

# 3. BLE packet lag (drop 1 of every 3 IMU packets -> degrades to Pipeline E)
python -m pipelines.pipeline_b --duration 30 \
  --imu-drop-every 3 --output-prefix phase3_ble_lag_e

# 4. IMU outage (BLE IMU disabled, audio healthy -> degrades to Pipeline F)
python -m pipelines.pipeline_b --duration 30 \
  --disable-imu --output-prefix phase3_no_imu

# 5. Full sensor outage (both IMU & audio disabled -> UNAVAILABLE / local Nano fallback D)
python -m pipelines.pipeline_b --duration 20 \
  --disable-audio --disable-imu --output-prefix phase3_full_outage
```

### 4.3 Mid-Run Fault Injection & Automatic Recovery (40 s Runs)
Each run starts nominal in Pipeline B, injects a fault from $t = 12\text{ s}$ to $t = 26\text{ s}$, and measures both degradation delay and automatic recovery delay once the fault clears:
```bash
# Test 1: Mid-run audio outage (B -> C -> B)
python -m pipelines.pipeline_b --duration 40 \
  --disable-audio --fault-start-sec 12 --fault-end-sec 26 \
  --output-prefix eval_switch_b_to_c

# Test 2: Mid-run BLE packet lag / 33% drop (B -> E -> B)
python -m pipelines.pipeline_b --duration 40 \
  --imu-drop-every 3 --fault-start-sec 12 --fault-end-sec 26 \
  --output-prefix eval_switch_b_to_e

# Test 3: Mid-run complete IMU outage (B -> E -> F -> E -> B)
python -m pipelines.pipeline_b --duration 40 \
  --disable-imu --fault-start-sec 12 --fault-end-sec 26 \
  --output-prefix eval_switch_b_to_f
```

### 4.4 Adaptive Pipeline A: IMU + Audio + PPG

Pipeline A requires the PPG stream to be present and healthy. It produces four
files for every run:

```text
<prefix>_imu_samples.csv
<prefix>_ppg_samples.csv
<prefix>_inference.csv
<prefix>_switches.csv
```

Run the healthy baseline first:

```bash
python -m pipelines.pipeline_a --duration 60 \
  --output-prefix results/pipeline_a_baseline
```

#### Pipeline A permanent sensor cases

```bash
# All sensors enabled: expected to select A if all admission thresholds hold
python -m pipelines.pipeline_a --duration 60 \
  --output-prefix results/pipeline_a_baseline

# PPG absent: A is blocked; expected fallback is B
python -m pipelines.pipeline_a --duration 30 \
  --disable-ppg --output-prefix results/pipeline_a_no_ppg

# Audio absent: A/B are blocked; expected fallback is C
python -m pipelines.pipeline_a --duration 30 \
  --disable-audio --output-prefix results/pipeline_a_no_audio

# IMU absent but audio present: expected fallback is F
python -m pipelines.pipeline_a --duration 30 \
  --disable-imu --output-prefix results/pipeline_a_no_imu

# IMU and audio absent: no host pipeline has enough data
python -m pipelines.pipeline_a --duration 20 \
  --disable-imu --disable-audio \
  --output-prefix results/pipeline_a_no_imu_no_audio

# All three streams disabled: complete outage / UNAVAILABLE
python -m pipelines.pipeline_a --duration 20 \
  --disable-imu --disable-audio --disable-ppg \
  --output-prefix results/pipeline_a_full_outage
```

#### Pipeline A packet-loss and delay cases

```bash
# PPG loss: A should degrade to B while IMU and audio remain available
python -m pipelines.pipeline_a --duration 30 \
  --ppg-drop-every 2 --output-prefix results/pipeline_a_ppg_loss

# Audio loss: A should degrade to C while IMU and PPG remain available
python -m pipelines.pipeline_a --duration 30 \
  --audio-drop-every 2 --output-prefix results/pipeline_a_audio_loss

# IMU loss: expected C or E, depending on the measured remaining IMU rate
python -m pipelines.pipeline_a --duration 30 \
  --imu-drop-every 3 --output-prefix results/pipeline_a_imu_loss

# PPG delay: tests the PPG health gate
python -m pipelines.pipeline_a --duration 30 \
  --ppg-delay-ms 150 --output-prefix results/pipeline_a_slow_ppg

# Audio delay: tests the audio health gate
python -m pipelines.pipeline_a --duration 30 \
  --audio-delay-ms 100 --output-prefix results/pipeline_a_slow_audio

# IMU delay: tests C/E degradation behavior
python -m pipelines.pipeline_a --duration 30 \
  --imu-delay-ms 30 --output-prefix results/pipeline_a_slow_imu

# Inference delay: tests computation latency without a sensor fault
python -m pipelines.pipeline_a --duration 30 \
  --inference-delay-ms 100 --output-prefix results/pipeline_a_slow_inference
```

#### Pipeline A timed degradation and recovery cases

These runs start with all sensors enabled, inject a fault from 5–20 seconds,
and then restore the sensor. The exact fallback can depend on measured BLE
rates, so confirm the actual transition in the switches CSV.

```bash
# A -> B -> A: PPG outage
python -m pipelines.pipeline_a --duration 30 \
  --disable-ppg --fault-start-sec 5 --fault-end-sec 20 \
  --output-prefix results/pipeline_a_timed_ppg

# A -> C -> A: audio outage
python -m pipelines.pipeline_a --duration 30 \
  --disable-audio --fault-start-sec 5 --fault-end-sec 20 \
  --output-prefix results/pipeline_a_timed_audio

# A -> F -> A: IMU outage
python -m pipelines.pipeline_a --duration 30 \
  --disable-imu --fault-start-sec 5 --fault-end-sec 20 \
  --output-prefix results/pipeline_a_timed_imu

# A -> C/E -> A: simultaneous audio and PPG outage
python -m pipelines.pipeline_a --duration 30 \
  --disable-audio --disable-ppg \
  --fault-start-sec 5 --fault-end-sec 20 \
  --output-prefix results/pipeline_a_timed_audio_ppg

# Complete host-side outage: expected UNAVAILABLE during the fault
python -m pipelines.pipeline_a --duration 30 \
  --disable-imu --disable-audio --disable-ppg \
  --fault-start-sec 5 --fault-end-sec 20 \
  --output-prefix results/pipeline_a_timed_full_outage
```

The full matrix can also be run sequentially. This requires the board to be
available for the entire run and can take several minutes:

```bash
python -m tools.run_pipeline_a_scenarios \
  --duration 30 \
  --output-dir results
```

Run only selected scenarios when debugging:

```bash
python -m tools.run_pipeline_a_scenarios \
  --only baseline no_ppg timed_audio_outage \
  --duration 30 \
  --output-dir results
```

### 4.5 Evaluating Newly Collected Logs

The evaluator now includes `<prefix>_*` runs by default:

```bash
python evaluate_metrics.py
```

To evaluate only Pipeline A based on existing recorded runs:

```bash
python evaluate_metrics.py 'pipeline_a_*'
```

To evaluate only the baseline Pipeline A:

```bash
python evaluate_metrics.py pipeline_a_baseline
```

To evaluate the current no-PPG system:

```bash
python evaluate_metrics.py 'phase3_*' 'eval_switch_*'
```

`evaluate_metrics.py` reports inference latency, switch/degradation delay,
recovery delay, and IMU-impact-to-alert latency. It does not calculate
accuracy, precision, recall, or false-positive rate because the CSVs do not
contain ground-truth fall labels. For those metrics, record a labeled fall
timeline and compare the `alert` column against that timeline separately.

Move the generated files into `results/` if they were written elsewhere,
then rerun the evaluator.
