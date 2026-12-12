# GracefulFall - Adaptive Wearable Fall Detection Under Sensor & Resource Degradation

**Course:** UCLA ECE M202A (Fall 2026) — **Group 06**  
**Team:** Shivani Hukkeri, Gul Nayab  
**Project Website (Final Web Report):** https://shivanibhk.github.io/gracefulfall-project/

## Overview & Key Findings

Wearable fall detectors typically assume continuous, high-rate sensor streams and reliable wireless links. In real deployments, BLE packet drops, microphone disconnects, or host compute loss silently break single-pipeline detectors. **GracefulFall** pairs an **Arduino Nano 33 BLE Sense Rev2** with a **Mac host** and a live runtime controller that continuously monitors sensor health and degrades gracefully across tiered detection pipelines (`A -> B -> C -> E -> F -> D`) without dropping coverage.

**Main Measured Results (Live Hardware + Fault Injection, 9 Runs):**
- **~20× compute reduction across degradation tiers:** Steady-state median inference latency drops from **9.59 ms** (`B`, multimodal IMU+Audio CNN) → **1.46 ms** (`C`, IMU-only CNN) → **0.47 ms** (`E`, rate-invariant threshold fallback), with audio-only fallback (`F`) at **8.97 ms**.
- **Sub-window fault switching:** Live mid-run fault injection triggers degradation in **193.9 ms** (`B -> C`), **965.4 ms** (`B -> E`), and **370.5 ms / 1337.9 ms** (`B -> E -> F`), with automatic recovery in **0.21–1.28 s** once sensors return.
- **End-to-end fall detection latency:** **1.385 s mean** (**1.362 s median**, range **0.106–2.887 s**, $N=9$ IMU-backed falls), bounded by sliding-window alignment rather than inference time.
- **Offline verification:** 4/4 fault-injection hierarchy tests (`B`, `C`, `E`, `F`, `D`) pass in `tools/test_fault_injection.py`.

### Benchmark Summary (`python evaluate_metrics.py`)

| Pipeline | $N$ | Mean (ms) | Median (ms) | P95 (ms) | Min (ms) | Max (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **A** (IMU + Audio + PPG) | 15 | 44.86 | 11.77 | 171.30 | 7.29 | 489.23 |
| **B** (IMU + Audio CNN) | 50 | 127.09 | 10.21 | 620.38 | 5.71 | 722.09 |
| **C** (IMU CNN) | 31 | 2.70 | 1.65 | 7.19 | 0.94 | 16.25 |
| **E** (IMU Threshold) | 5 | 0.47 | 0.47 | 0.53 | 0.37 | 0.54 |
| **F** (Audio CNN) | 13 | 44.88 | 9.59 | 195.23 | 6.36 | 472.17 |

## Implemented Scope & Limitations

| Pipeline | Sensors | Execution | Method | Status |
| :--- | :--- | :--- | :--- | :--- |
| **A (`full_mac`)** | IMU + Audio + PPG | Mac | HIFD IMU+PPG (`NanoHIFDAdapter`) + Audio CNN late fusion + motion-signature gate | **Implemented; live smoke-tested** |
| **B (`imu_audio_mac`)** | IMU + Audio | Mac | Late-fusion IMU+Audio CNN + motion-signature gate | **Implemented & hardware-tested** |
| **C (`imu_mac`)** | IMU | Mac | 1D CNN (`imu/sisfall_heavy_model.pth`) + motion-signature gate | **Implemented & hardware-tested** |
| **D (`local_imu`)** | IMU | Nano 33 BLE | Exported Tiny MLP (`arduino/tiny_model.h`, 6→16→1, 72.2% val acc) | **Trained & exported; offline-tested** |
| **E (`imu_threshold`)** | IMU | Mac / Nano | Rate-invariant motion-signature heuristic | **Implemented & hardware-tested** |
| **F (`audio_mac`)** | Audio | Mac | Audio CNN (`audio_fall_detection/audio_model.pth`) | **Implemented & hardware-tested** |

**Known Limitations:**
- Audio-only mode (`F`) cannot use the IMU motion-signature gate and is more susceptible to percussive false positives (e.g., loud impacts or claps).
- Pipeline `B` exhibits a one-time ~700 ms cold-start warmup on Window 1 due to PyTorch/audio initialization before settling to ~9.6 ms steady-state latency.

## Quick Start

```bash
pip install -r requirements.txt
python evaluate_metrics.py
python -m tools.test_fault_injection --csv results/real_imu_run.csv
```

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| `pipelines/` | Main runtime entry points: `pipeline_a.py` (adaptive IMU+Audio+PPG controller), `pipeline_b.py` (adaptive IMU+Audio controller + mid-run fault injection), `pipeline_c.py`, `pipeline_e.py`, `pipeline_f.py` |
| `controller.py` | Pipeline selection state machine (`A–F` degradation logic) |
| `fault_injection.py` | Software fault-injection utilities (audio disable, IMU disable, BLE packet drop, timed fault windows) |
| `imu/` | IMU CNN model, training scripts, and `train_export_pipeline_d.py` (Tiny MLP → C++ header exporter) |
| `audio_fall_detection/` | Audio CNN model and spectrogram/feature extraction |
| `detectors/` | Shared motion-signature and detection helpers |
| `sensors/` | BLE IMU and USB audio streaming interfaces |
| `arduino/` & `wearable-node/` | Arduino Nano 33 BLE Sense Rev2 firmware and exported `tiny_model.h` |
| `tools/` | Offline test harness (`test_fault_injection.py`) |
| `evaluate_metrics.py` | Computes inference latency, switching/recovery delay, and E2E detection latency from CSV logs |
| `results/` | Committed evaluation CSV traces from live hardware and fault-injection runs |
| `docs/` | GitHub Pages final web report (`docs/index.html`) and presentation slides (`docs/slides/`) |

## Documentation & Artifacts

- **Installation & Reproduction Steps:** [REPRODUCING.md](REPRODUCING.md)
- **Team Member Contributions:** [CONTRIBUTIONS.md](CONTRIBUTIONS.md)
- **Final Web Report:** https://shivanibhk.github.io/gracefulfall-project/
- **Presentation Slides:** [docs/slides/](docs/slides/) (Midterm Checkpoint & Final Presentation)