# Portable IOP / Glaucoma-Screening Digital Twin

End-to-end prototype: NodeMCU firmware (pump + VL53L0X) → ML classifier
trained on synthetic data → live 3D digital twin (PySide6/OpenGL) that
fetches a real acquisition cycle, runs the prediction, and animates it.

**This is a research/education prototype, not a validated medical
device.** The classifier is trained entirely on a synthetic dataset
(`generate_synthetic_dataset.py`) built from a simplified, non-clinical
model of corneal response — swap in real labeled recordings before
drawing any real conclusions from it.

## Files

```
firmware/nodemcu_iop_device.ino   NodeMCU (ESP8266) firmware
features.py                       Shared feature extraction (device + synthetic)
generate_synthetic_dataset.py     Synthetic 10s-cycle generator (3 classes)
train_model.py                    Trains + saves glaucoma_model.joblib
test_model.py                     Evaluates the saved model, saves confusion_matrix.png
digital_twin_live.py              The final live GUI app
requirements.txt
```

## 1. Firmware

Open `firmware/nodemcu_iop_device.ino` in the Arduino IDE.

- Install libraries: **VL53L0X** (Pololu) and **ArduinoJson** (v6).
- Board: NodeMCU 1.0 (ESP-12E Module).
- Wiring:
  - VL53L0X: SDA → D2, SCL → D1, VIN → 3V3, GND → GND
  - Pump driver PWM input → D5 (through a MOSFET/relay driver — never
    drive a pump directly off a GPIO pin)
- Set `WIFI_SSID` / `WIFI_PASSWORD` at the top of the file.
- Flash, open Serial Monitor at 9600 baud, and note the printed IP
  address once it joins WiFi.

The device continuously runs 10-second pump/sensor cycles in the
background and always keeps the latest one cached:

- `GET http://<device-ip>/status` → JSON of the most recent completed cycle
- `GET http://<device-ip>/start` → force a fresh cycle now, returns it when done
- `GET http://<device-ip>/` → plain-text status page

## 2. Python environment

```bash
pip install -r requirements.txt
```

## 3. Train the model (synthetic data)

```bash
python generate_synthetic_dataset.py   # optional: writes synthetic_glaucoma_dataset.csv
python train_model.py                  # writes glaucoma_model.joblib
python test_model.py                   # sanity-check on a fresh batch, writes confusion_matrix.png
```

## 4. Run the live digital twin

```bash
python digital_twin_live.py
```

- Enter the NodeMCU's IP address and click **Fetch from device** to
  pull a real 10-second cycle (this blocks for ~10 s on the device
  side but the GUI stays responsive).
- Or click **Simulate cycle** to demo the whole pipeline with no
  hardware attached — it draws a fresh synthetic cycle from a random
  class, runs it through the same feature extraction and model, and
  animates it exactly like a real reading would be.
- **Visualization gain** just scales how visible the deformation looks
  on screen (real-world displacements can be small); it never touches
  the values used for the ML prediction.
- Play/Pause/Reset and the slider scrub through the acquired cycle
  frame-by-frame, same as the original demo.

## Notes / things to swap in for a real project

- `SENSOR_BASELINE_MM` in `generate_synthetic_dataset.py` and the
  class-conditional response model in `simulate_cycle()` are
  placeholders — replace with values/relationships derived from your
  own bench measurements once you have real recordings.
- `est_iop` in `digital_twin_live.py` is a placeholder linear
  calibration, not a real IOP formula — replace it once you have
  paired IOP-reference measurements (e.g. against a calibrated
  tonometer) to fit against.
- The firmware's acquisition loop is intentionally simple (blocking,
  single 10 s cycle) — fine for a demo/prototype, but consider a
  non-blocking state machine if you need the device to stay fully
  responsive during acquisition for a production build.
