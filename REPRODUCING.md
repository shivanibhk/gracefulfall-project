# Reproducing GracefulFall Results

This guide covers both **offline reproduction** (no hardware required, using committed traces and unit tests) and **live hardware experiments** (Arduino Nano 33 BLE Sense Rev2 + Mac host).

## 1. Tested Environment

- **OS:** macOS (Apple Silicon / MacBook Pro, tested on macOS 15+)
- **Python:** 3.11+ (Conda environment `ecem202a`)
- **Key Dependencies:** `torch`, `numpy`, `scipy`, `bleak`, `pyserial`, `scikit-learn` (plus `librosa` / audio feature libraries if running live audio CNN)
- **Hardware (for live runs only):** Arduino Nano 33 BLE Sense Rev2 (BMI270/BMM150 IMU + onboard PDM microphone) connected via USB-C (audio) and BLE (IMU).

```bash
conda create -n ecem202a python=3.11 -y
conda activate ecem202a
pip install torch numpy scipy bleak pyserial scikit-learn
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
c. Run the three mid-run fault-injection experiments (40 s each, fault active from $t=12\text{ s}$ to $t=26\text{ s}$):

```bash
# Test 1: Audio outage (B -> C -> B)
python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 40 \
  --disable-audio --fault-start-sec 12 --fault-end-sec 26 --output-prefix eval_switch_b_to_c

# Test 2: BLE packet lag / 33% drop (B -> E -> B)
python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 40 \
  --imu-drop-every 3 --fault-start-sec 12 --fault-end-sec 26 --output-prefix eval_switch_b_to_e

# Test 3: Complete IMU outage (B -> E -> F -> E -> B)
python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 40 \
  --disable-imu --fault-start-sec 12 --fault-end-sec 26 --output-prefix eval_switch_b_to_f
```


---
need add and explain the rest

```bash
% python -m pipelines.pipeline_c --duration 30 --output test_c.csv --imu-log real_imu_run.csv    
% python -m tools.test_fault_injection --csv real_imu_run.csv   
% python -m pipelines.pipeline_e --duration 30 --output test_e.csv          
% python -m pipelines.pipeline_f --port /dev/cu.usbmodem21101 --duration 30 --output test_f.csv
% python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 30 --output-prefix phase3_nominal
% python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 30 --disable-audio --output-prefix phase3_no_audio
% python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 30 --imu-drop-every 3 --output-prefix phase3_ble_lag_e
% python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 30 --disable-imu --output-prefix phase3_no_imu  
% python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 20 --disable-audio --disable-imu --output-prefix phase3_full_outage
% python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 40 --disable-audio --fault-start-sec 12 --fault-end-sec 26 --output-prefix eval_switch_b_to_c
% python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 40 --imu-drop-every 3 --fault-start-sec 12 --fault-end-sec 26 --output-prefix eval_switch_b_to_e
% python -m pipelines.pipeline_b --port /dev/cu.usbmodem21101 --duration 40 --disable-imu --fault-start-sec 12 --fault-end-sec 26 --output-prefix eval_switch_b_to_f     
```