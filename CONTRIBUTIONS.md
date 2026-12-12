# Team Contributions — Group 06 (GracefulFall)

## Shivani Hukkeri
- **Degraded Detection Pipelines (`C`, `D`, `E`, `F`):**
  - Standardized `pipelines/pipeline_c.py` (IMU-only neural fallback) with modular `IMUBuffer`/`FallDetectorNN` interfaces, `BLEHealthMonitor`, and `IMUAlertPolicy`.
  - Implemented `pipelines/pipeline_e.py` (rate-invariant threshold fallback using `fall_motion_signature()` and `ThresholdAlertPolicy`) for sub-millisecond fall detection under BLE lag/packet drops.
  - Standardized `pipelines/pipeline_f.py` (audio-only fallback) and fixed audio staleness detection via `AudioHealthMonitor` (>1.5 s frozen/unplugged stream detection).
  - Built `imu/train_export_pipeline_d.py` to train a Tiny MLP on SisFall (72.7% validation accuracy) and export weights + normalization constants to C++ (`arduino/tiny_model.h`, `run_pipeline_d()`) for on-device Nano 33 BLE fallback.
- **Adaptive Switching, Fault Injection & Evaluation:**
  - Integrated Pipeline `E` fallback, mid-run timed fault injection (`fault_injection.py`), and millisecond switch/recovery latency logging into `pipelines/pipeline_b.py`.
  - Fixed live USB audio streaming issues and built the offline fault-injection verification suite (`tools/test_fault_injection.py`).
  - Wrote `evaluate_metrics.py` measuring per-pipeline latency, switching/recovery delays, and E2E fall detection latency benchmarks (`results/eval_switch_*`, `results/phase3_*`).
- **Documentation & Project Website:**
  - Created the GitHub Pages final web report (`docs/index.html`), `README.md`, and `REPRODUCING.md`.

## Gul Nayab
- **Multimodal Sensing & Primary Pipelines (`A`, `B`, `F`):** 
  - Developed the audio fall detection pipeline (`audio_fall_detection/train_audio_model.py`, `test_audio_mac.py`, `audio_model.pth`, `data/audio/`), late-fusion multimodal detector (`detectors/audio_detector.py`, `detectors/fusion_detector.py`), and adaptive host runners (`pipelines/pipeline_a.py`, `pipelines/pipeline_b.py`).
- **IMU + PPG Modeling (Pipeline A):** 
  - Implemented the HIFD IMU+PPG models, Nano adapter, and PPG streaming stack (`imu/with_ppg/`, `sensors/ppg_stream.py`).
  - Implemented binary IMU/PPG packets, shared runtime functions, and raw sensor-sample CSV logging.
- **Audio USB Serial -> BLE**
  - Converted microphone streaming from USB serial to BLE notifications, including the firmware audio packet format, IMA ADPCM encoding, and Python-side decoding.
  - Modularized entire pipeline system for code reuse, especially with BLE sensor streams.
- **Sensor Streaming & Wearable Firmware:** 
  - Built BLE/USB streaming interfaces (`sensors/imu_stream.py`, `sensors/audio_stream.py`) and Arduino Nano 33 BLE Sense Rev2 firmware (`wearable-node/wearable-node.ino`, `arduino/imu_ble.ino`).
- **Controller & Reporting:** 
  - Designed the `A–F` pipeline controller (`controller.py`) and fault-injection framework (`fault_injection.py`), and contributed to the final web report (`docs/`) and presentations (`docs/slides/`).

## Joint Efforts
- System architecture design for tiered graceful degradation (`A -> B -> C -> E -> F -> D`).
- End-to-end hardware integration, live fall-testing protocol, and debugging of BLE/USB sensor synchronization.
- Midterm checkpoint presentation, final presentation (`docs/slides/`).