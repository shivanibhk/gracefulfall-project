# Reproducing GracefulFall Results

This guide covers both **offline reproduction** (no hardware required, using committed traces and unit tests) and **live hardware experiments** (Arduino Nano 33 BLE Sense Rev2 + Mac host).

## 1. Tested Environment & Installation

- **OS:** macOS (Apple Silicon / MacBook Pro, tested on macOS 15+)
- **Python:** 3.11+ (Conda environment `ecem202a`)
- **Dependencies (`requirements.txt`):** `bleak>=0.22`, `numpy>=1.24`, `pyserial>=3.5`, `scipy>=1.10`, `scikit-learn>=1.3`, `torch>=2.1`, (plus `librosa` / audio feature libraries if running live audio CNN)
- **Hardware (for live runs only):** Arduino Nano 33 BLE Sense Rev2 connected via USB-C (audio) and BLE (IMU).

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
SisFall Dataset (IMU): Publicly available fall & ADL accelerometer dataset (Sucerquia et al., Sensors 2017). Place raw files under SisFall/ (excluded from Git via .gitignore).
To retrain and export Pipeline D (arduino/tiny_model.h):

```bash
python imu/train_export_pipeline_d.py --sisfall-dir ./SisFall/SisFall_dataset --epochs 200 --output-header arduino/tiny_model.h
```

Audio Fall Dataset: [TODO: Add dataset source/link and preprocessing notes from Gul]


## 4. Running Live Hardware Experiments
a. Flash firmware in wearable-node/ to the Arduino Nano 33 BLE Sense Rev2 and connect via USB.
b. Identify the USB serial port.
c. Replace /dev/cu.usbmodem21101 below with your device's port.

### 4.1 Standalone Pipeline Smoke Tests (Individual Tiers)
Run each fallback tier independently to verify sensor streaming, inference latency, and logging:

```bash
# Pipeline C: IMU-only CNN on Mac + record raw IMU trace for offline replay
python -m pipelines.pipeline_c --duration 30 --output test_c.csv --imu-log real_imu_run.csv

# Replay the newly recorded IMU trace through the offline fault-injection harness
python -m tools.test_fault_injection --csv real_imu_run.csv

# Pipeline E: Rate-invariant IMU threshold fallback on Mac
python -m pipelines.pipeline_e --duration 30 --output test_e.csv

# Pipeline F: Audio-only CNN emergency fallback on Mac
python -m pipelines.pipeline_f --port /dev/cu.usbmodem21101 --duration 30 --output test_f.csv
```

### 4.2 Full-Session Fault Scenarios (Phase 3 Steady-State Evaluation)
Each command runs the adaptive controller (pipelines/pipeline_b.py) under a constant sensor condition for 30s (20s for full outage) and writes <prefix>_imu_samples.csv, <prefix>_inference.csv, and <prefix>_switches.csv

```bash
# 1. Nominal operation (IMU + Audio healthy -> stays in Pipeline B)
python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 30 \
  --output-prefix phase3_nominal

# 2. Audio outage (microphone stream disabled -> degrades to Pipeline C)
python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 30 \
  --disable-audio --output-prefix phase3_no_audio

# 3. BLE packet lag (drop 1 of every 3 IMU packets -> degrades to Pipeline E)
python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 30 \
  --imu-drop-every 3 --output-prefix phase3_ble_lag_e

# 4. IMU outage (BLE IMU disabled, audio healthy -> degrades to Pipeline F)
python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 30 \
  --disable-imu --output-prefix phase3_no_imu

# 5. Full sensor outage (both IMU & audio disabled -> UNAVAILABLE / local Nano fallback D)
python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 20 \
  --disable-audio --disable-imu --output-prefix phase3_full_outage
```

### 4.3 Mid-Run Fault Injection & Automatic Recovery (40 s Runs)
Each run starts nominal in Pipeline B, injects a fault from $t = 12\text{ s}$ to $t = 26\text{ s}$, and measures both degradation delay and automatic recovery delay once the fault clears:
```bash
# Test 1: Mid-run audio outage (B -> C -> B)
python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 40 \
  --disable-audio --fault-start-sec 12 --fault-end-sec 26 \
  --output-prefix eval_switch_b_to_c

# Test 2: Mid-run BLE packet lag / 33% drop (B -> E -> B)
python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 40 \
  --imu-drop-every 3 --fault-start-sec 12 --fault-end-sec 26 \
  --output-prefix eval_switch_b_to_e

# Test 3: Mid-run complete IMU outage (B -> E -> F -> E -> B)
python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 40 \
  --disable-imu --fault-start-sec 12 --fault-end-sec 26 \
  --output-prefix eval_switch_b_to_f
```

### 4.4 Adaptive Pipeline A (IMU + Audio + PPG)
When running with the IMU+PPG BLE firmware (imu/with_ppg/ble_nano_imu_ppg_stream/) and trained HIFD weights (imu/with_ppg/hifd_imu_ppg_model.pth):
```bash
python -m pipelines.pipeline_a --port /dev/cu.usbmodem21101 --duration 60 \
  --output-prefix pipeline_a_live
```

### 4.5 Evaluating Newly Collected Logs
Move the generated `<prefix>_*.csv` files into `results/` and re-run `python evaluate_metrics.py` to compute updated latency, switching, and E2E detection tables.