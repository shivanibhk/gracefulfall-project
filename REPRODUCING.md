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

---
add the differet commands used to test fault injection and degradation