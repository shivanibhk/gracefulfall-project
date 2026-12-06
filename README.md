# GracefulFall — Adaptive Wearable Fall Detection Under Sensor & Resource Degradation

**Course:** UCLA ECE M202A (Fall 2026) — **Group 06**  
**Team:** Shivani Hukkeri, Gul Nayab  
**Project Website (Final Web Report):** https://shivanibhk.github.io/gracefulfall-project/

## Overview & Key Findings

Wearable fall detectors typically assume continuous, high-rate sensor streams and reliable wireless links. In real deployments, BLE packet drops, microphone disconnects, or host compute loss silently break single-pipeline detectors. **GracefulFall** pairs an **Arduino Nano 33 BLE Sense Rev2** with a **Mac host** and a live runtime controller that continuously monitors sensor health and degrades gracefully across tiered detection pipelines (`A -> B -> C -> E -> F -> D`) without dropping coverage.

**Main Measured Results (Live Hardware + Fault Injection):**
- **~20× compute reduction across degradation tiers:** Steady-state median inference latency drops from **9.59 ms** (`B`, multimodal IMU+Audio CNN) → **1.46 ms** (`C`, IMU-only CNN) → **0.47 ms** (`E`, rate-invariant threshold fallback).
- **Sub-window fault switching:** Live mid-run fault injection triggers degradation in **194 ms** (`B -> C`), **965 ms** (`B -> E`), and **371 ms / 1338 ms** (`B -> E -> F`), with automatic recovery in **0.7–1.3 s** once sensors return.
- **End-to-end fall detection latency:** **1.385 s mean** (**1.362 s median**, range 0.106–2.887 s, $N=9$ IMU-backed falls), bounded by sliding-window alignment rather than inference time.
- **Offline verification:** 4/4 fault-injection hierarchy tests (`B`, `C`, `E`, `F`, `D`) pass in `tools/test_fault_injection.py`.

## Implemented Scope & Limitations

| Pipeline | Sensors | Execution | Method | Status |
| :--- | :--- | :--- | :--- | :--- |
| **A (`full_mac`)** | IMU + Audio + PPG | Mac | Multimodal + cardiac context | Planned |
| **B (`imu_audio_mac`)** | IMU + Audio | Mac | Late-fusion CNN + motion-signature gate | **Implemented & hardware-tested** |
| **C (`imu_mac`)** | IMU | Mac | 1D CNN (`sisfall_heavy_model.pth`) | **Implemented & hardware-tested** |
| **D (`local_imu`)** | IMU | Nano 33 BLE | Exported Tiny MLP (`arduino/tiny_model.h`, 71.7% val acc) | **Trained & exported; offline-tested** |
| **E (`imu_threshold`)** | IMU | Mac / Nano | Rate-invariant motion-signature heuristic | **Implemented & hardware-tested** |
| **F (`audio_mac`)** | Audio | Mac | Audio CNN (`audio_model.pth`) | **Implemented & hardware-tested** |

**Known Limitations:** Audio-only mode (`F`) cannot use the IMU motion-signature gate and is more susceptible to percussive false positives (e.g., loud impacts/claps). Pipeline `B` exhibits a one-time ~700 ms cold-start warmup on Window 1 due to PyTorch/audio initialization before settling to ~9.6 ms.

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| `pipelines/` | Main runtime entry points: `pipeline_b.py` (adaptive host controller + mid-run fault injection), `pipeline_c.py`, `pipeline_e.py`, `pipeline_f.py` |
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