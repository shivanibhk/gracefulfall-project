# Team Contributions — Group 06 (GracefulFall)

## Shivani Hukkeri
- **Degraded Detection Pipelines (`C`, `D`, `E`, `F`):**
  - Standardized `pipelines/pipeline_c.py` (IMU-only neural fallback) with modular `IMUBuffer`/`FallDetectorNN` interfaces, `BLEHealthMonitor`, and `IMUAlertPolicy`.
  - Implemented `pipelines/pipeline_e.py` (rate-invariant threshold fallback using `fall_motion_signature()` and `ThresholdAlertPolicy`) for sub-millisecond fall detection under BLE lag/packet drops.
  - Standardized `pipelines/pipeline_f.py` (audio-only fallback) and fixed audio staleness detection via `AudioHealthMonitor` (>1.5 s frozen/unplugged stream detection).
  - Built `imu/train_export_pipeline_d.py` to train a Tiny MLP on SisFall (71.7% validation accuracy) and export weights + normalization constants to C++ (`arduino/tiny_model.h`, `run_pipeline_d()`) for on-device Nano 33 BLE fallback.
- **Adaptive Switching, Fault Injection & Evaluation:**
  - Integrated Pipeline `E` fallback, mid-run timed fault injection (`fault_injection.py`), and millisecond switch/recovery latency logging into `pipelines/pipeline_b.py`.
  - Fixed live USB audio streaming issues and built the offline fault-injection verification suite (`tools/test_fault_injection.py`).
  - Wrote `evaluate_metrics.py` and executed live hardware switching and latency benchmarks (`results/eval_switch_*`, `results/phase3_*`).
- **Documentation & Project Website:**
  - Created the GitHub Pages final web report (`docs/index.html`), `README.md`, and `REPRODUCING.md`.

## Gul Nayab
- `[TODO: Add Gul Nayab's specific contributions — e.g., Nano 33 BLE firmware/BLE streaming, Pipeline A, Pipeline B multimodal fusion & audio model training, controller design, hardware experiments, and presentation slides.]`