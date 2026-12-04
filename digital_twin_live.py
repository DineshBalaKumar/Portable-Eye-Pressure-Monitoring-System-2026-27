"""
Live 3D digital twin for the portable IOP / glaucoma-screening device.

Builds on the original demo (which just animated a mathematical
Gaussian deformation) by adding:

  - A worker thread that pulls one real 10-second acquisition cycle
    from the NodeMCU device's HTTP API (GET /start then GET /status),
    without freezing the GUI.
  - A "Simulate" mode that generates a synthetic cycle instead, so the
    app is fully demoable with no hardware attached.
  - Feature extraction (features.py) + a trained ML model
    (glaucoma_model.joblib, produced by train_model.py) that classifies
    the cycle as Normal / Glaucoma Suspect / Glaucoma and shows a
    confidence score.
  - The eye mesh now deforms frame-by-frame directly from the acquired
    distance trace (real or simulated), instead of a hardcoded formula.

This is a research/education prototype. It is NOT a diagnostic medical
device, and the classifier is trained entirely on synthetic data.
"""

import sys
import time

import numpy as np

from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
import pyqtgraph.opengl as gl

from features import extract_features, feats_to_vector
import generate_synthetic_dataset as synth

# ---------------------------------------------------------------
# Geometry constants (mm, exaggerated for visibility)
# ---------------------------------------------------------------
EYE_RADIUS = 12.0
CORNEA_HALF_ANGLE = 0.55      # rad, how localized the deforming patch is
MAX_INDENT = 3.2              # mm, max corneal deformation depth (idle demo)

NOZZLE_TIP_X = EYE_RADIUS + 3.0
NOZZLE_LEN = 5.0
NOZZLE_BASE_X = NOZZLE_TIP_X + NOZZLE_LEN
BODY_LEN = 8.0
DEVICE_X = NOZZLE_BASE_X

SENSOR_POS = np.array([EYE_RADIUS + 7.5, 0.0, 9.0])

FLOOR_Z = -14.0
POLE_X = DEVICE_X + BODY_LEN + 3.0
POLE_TOP_Z = SENSOR_POS[2] + 2.0

N_FRAMES = 100
FRAME_INTERVAL_MS = 35

CLASS_COLORS = {
    "Normal": "#2ecc71",
    "Glaucoma Suspect": "#f39c12",
    "Glaucoma": "#e74c3c",
}


def deformation_depth(t: float) -> float:
    """Idle-mode placeholder curve, used until a real/simulated cycle is loaded."""
    return MAX_INDENT * np.exp(-((t - 0.5) / 0.14) ** 2)


# ---------------------------------------------------------------
# Background worker: talks to the NodeMCU device over HTTP
# ---------------------------------------------------------------
class AcquisitionWorker(QtCore.QThread):
    finished_ok = QtCore.Signal(dict)
    failed = QtCore.Signal(str)

    def __init__(self, base_url, parent=None):
        super().__init__(parent)
        self.base_url = base_url.rstrip("/")

    def run(self):
        try:
            import requests
        except ImportError:
            self.failed.emit("The 'requests' package is required (pip install requests).")
            return
        try:
            # /start blocks on the device for ~10 s and returns the fresh
            # cycle directly; poll /status briefly afterward just in case.
            r = requests.get(f"{self.base_url}/start", timeout=20)
            r.raise_for_status()
            data = r.json()
            if not data.get("ready"):
                for _ in range(20):
                    time.sleep(0.5)
                    r = requests.get(f"{self.base_url}/status", timeout=5)
                    r.raise_for_status()
                    data = r.json()
                    if data.get("ready"):
                        break
            if not data.get("ready"):
                self.failed.emit("Device never reported a completed cycle.")
                return
            self.finished_ok.emit(data)
        except Exception as e:
            self.failed.emit(str(e))


class EyeTwinWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Portable IOP Device — Live Digital Twin (Qt / OpenGL)")
        self.resize(1360, 860)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)

        # ---------------- 3D view (left) ----------------
        self.view = gl.GLViewWidget()
        self.view.setCameraPosition(distance=75, elevation=10, azimuth=30)
        self.view.setBackgroundColor((18, 18, 24))
        root.addWidget(self.view, stretch=4)

        grid = gl.GLGridItem()
        grid.setSize(60, 60, 1)
        grid.setSpacing(5, 5, 1)
        grid.translate(0, 0, -14)
        self.view.addItem(grid)

        self._build_scene()

        # ---------------- Control panel (right) ----------------
        panel = QtWidgets.QWidget()
        panel.setFixedWidth(360)
        pv = QtWidgets.QVBoxLayout(panel)
        root.addWidget(panel)

        title = QtWidgets.QLabel("Live Readout")
        title.setStyleSheet("font-size:18px; font-weight:bold; padding:6px 0;")
        pv.addWidget(title)

        self.time_label = self._readout_label("Time: 0 %")
        self.depth_label = self._readout_label("Corneal deformation: 0.00 mm")
        self.dist_label = self._readout_label("IR sensor distance: 0.00 mm")
        self.iop_label = self._readout_label("Est. IOP: -- mmHg")
        for w in (self.time_label, self.depth_label, self.dist_label, self.iop_label):
            pv.addWidget(w)

        pv.addSpacing(10)

        # --- Acquisition controls ---
        acq_title = QtWidgets.QLabel("Acquire a cycle")
        acq_title.setStyleSheet("font-size:13px; font-weight:bold;")
        pv.addWidget(acq_title)

        ip_row = QtWidgets.QHBoxLayout()
        ip_row.addWidget(QtWidgets.QLabel("Device IP:"))
        self.ip_edit = QtWidgets.QLineEdit("192.168.1.50")
        ip_row.addWidget(self.ip_edit)
        pv.addLayout(ip_row)

        acq_row = QtWidgets.QHBoxLayout()
        self.fetch_btn = QtWidgets.QPushButton("📡  Fetch from device")
        self.fetch_btn.clicked.connect(self.fetch_live)
        self.sim_btn = QtWidgets.QPushButton("🎲  Simulate cycle")
        self.sim_btn.clicked.connect(self.simulate_cycle)
        acq_row.addWidget(self.fetch_btn)
        acq_row.addWidget(self.sim_btn)
        pv.addLayout(acq_row)

        self.status_label = QtWidgets.QLabel("No cycle loaded yet — showing idle demo.")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color:#aaa; font-size:11px; padding:4px 0;")
        pv.addWidget(self.status_label)

        gain_row = QtWidgets.QHBoxLayout()
        gain_row.addWidget(QtWidgets.QLabel("Visualization gain:"))
        self.gain_spin = QtWidgets.QDoubleSpinBox()
        self.gain_spin.setRange(0.5, 10.0)
        self.gain_spin.setSingleStep(0.5)
        self.gain_spin.setValue(3.0)
        self.gain_spin.setToolTip(
            "Multiplies measured displacement for on-screen visibility only.\n"
            "The ML prediction always uses the raw, unscaled measurements."
        )
        gain_row.addWidget(self.gain_spin)
        pv.addLayout(gain_row)

        pv.addSpacing(10)

        # --- ML prediction panel ---
        ml_title = QtWidgets.QLabel("ML Assessment (synthetic-trained)")
        ml_title.setStyleSheet("font-size:13px; font-weight:bold;")
        pv.addWidget(ml_title)

        self.ml_label = QtWidgets.QLabel("No prediction yet")
        self.ml_label.setAlignment(QtCore.Qt.AlignCenter)
        self.ml_label.setStyleSheet(
            "font-size:15px; font-weight:bold; padding:10px; border-radius:6px; "
            "background:#333; color:#eee;"
        )
        pv.addWidget(self.ml_label)

        disclaimer = QtWidgets.QLabel(
            "Research prototype only — trained on synthetic data, not a "
            "validated diagnostic device."
        )
        disclaimer.setWordWrap(True)
        disclaimer.setStyleSheet("color:#888; font-size:10px; padding:2px 0 6px 0;")
        pv.addWidget(disclaimer)

        pv.addSpacing(6)

        btn_row = QtWidgets.QHBoxLayout()
        self.play_btn = QtWidgets.QPushButton("▶  Play")
        self.play_btn.clicked.connect(self.toggle_play)
        reset_btn = QtWidgets.QPushButton("⟲  Reset")
        reset_btn.clicked.connect(self.reset)
        btn_row.addWidget(self.play_btn)
        btn_row.addWidget(reset_btn)
        pv.addLayout(btn_row)

        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, N_FRAMES - 1)
        self.slider.valueChanged.connect(self.on_slider)
        pv.addWidget(self.slider)

        pv.addSpacing(12)
        trend_title = QtWidgets.QLabel("IR Distance Trend (this cycle)")
        trend_title.setStyleSheet("font-size:13px; font-weight:bold;")
        pv.addWidget(trend_title)

        pg.setConfigOption("background", (30, 30, 36))
        pg.setConfigOption("foreground", "w")
        self.plot = pg.PlotWidget()
        self.plot.setLabel("left", "distance (mm)")
        self.plot.setLabel("bottom", "frame")
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.curve = self.plot.plot(pen=pg.mkPen((231, 76, 60), width=2))
        self.marker = self.plot.plot(pen=None, symbol="o",
                                      symbolBrush=(231, 76, 60), symbolSize=8)
        pv.addWidget(self.plot, stretch=1)

        # ---------------- model ----------------
        self.model_bundle = None
        self._load_model()

        # ---------------- animation state ----------------
        self.frame = 0
        self.playing = False
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.advance)
        self.timer.setInterval(FRAME_INTERVAL_MS)

        self.worker = None
        self._load_idle_demo()
        self.update_frame(0)

    # ---------------- Model loading ----------------
    def _load_model(self):
        try:
            import joblib
            self.model_bundle = joblib.load("glaucoma_model.joblib")
        except Exception:
            self.model_bundle = None

    # ---------------- UI helpers ----------------
    def _readout_label(self, text):
        lbl = QtWidgets.QLabel(text)
        lbl.setStyleSheet(
            "font-size:14px; padding:6px 10px; background:#2c3e50; "
            "color:#ecf0f1; border-radius:6px; margin-bottom:4px;"
        )
        return lbl

    # ---------------- Scene construction ----------------
    def _build_scene(self):
        R = EYE_RADIUS

        md = gl.MeshData.sphere(rows=90, cols=90, radius=R)
        self.base_verts = md.vertexes().copy()
        self.faces = md.faces().copy()
        self.vertex_colors = self._eye_vertex_colors(self.base_verts)
        self.eye_mesh = gl.GLMeshItem(
            meshdata=gl.MeshData(vertexes=self.base_verts, faces=self.faces,
                                  vertexColors=self.vertex_colors),
            smooth=True, shader="shaded", glOptions="opaque"
        )
        self.view.addItem(self.eye_mesh)

        cone = gl.MeshData.cylinder(rows=12, cols=28, radius=[0.35, 2.2], length=NOZZLE_LEN)
        self.nozzle = gl.GLMeshItem(meshdata=cone, smooth=True, shader="shaded",
                                     color=(0.12, 0.13, 0.15, 1.0))
        self.nozzle.rotate(90, 0, 1, 0)
        self.nozzle.translate(NOZZLE_TIP_X, 0, 0)
        self.view.addItem(self.nozzle)

        cyl = gl.MeshData.cylinder(rows=12, cols=28, radius=[3.2, 3.2], length=BODY_LEN)
        self.device_body = gl.GLMeshItem(meshdata=cyl, smooth=True, shader="shaded",
                                          color=(0.62, 0.64, 0.67, 1.0))
        self.device_body.rotate(90, 0, 1, 0)
        self.device_body.translate(DEVICE_X, 0, 0)
        self.view.addItem(self.device_body)

        ring = gl.MeshData.cylinder(rows=2, cols=28, radius=[2.3, 2.3], length=0.6)
        self.ring = gl.GLMeshItem(meshdata=ring, smooth=True, shader="shaded",
                                   color=(0.75, 0.15, 0.15, 1.0))
        self.ring.rotate(90, 0, 1, 0)
        self.ring.translate(DEVICE_X - 0.3, 0, 0)
        self.view.addItem(self.ring)

        box = gl.GLMeshItem(meshdata=self._box_mesh(4.0, 4.0, 2.2), smooth=False,
                             shader="shaded", color=(0.20, 0.20, 0.24, 1.0))
        box.translate(*SENSOR_POS)
        self.view.addItem(box)

        emitter_md = gl.MeshData.sphere(rows=8, cols=8, radius=0.5)
        self.emitter = gl.GLMeshItem(meshdata=emitter_md, smooth=True, shader="shaded",
                                      color=(1.0, 0.2, 0.2, 1.0))
        self.emitter.translate(SENSOR_POS[0] - 1.3, SENSOR_POS[1], SENSOR_POS[2] - 1.0)
        self.view.addItem(self.emitter)

        self._build_stand()

        self.beam = gl.GLLinePlotItem(color=(1, 0.15, 0.15, 0.9), width=2.5, antialias=True)
        self.view.addItem(self.beam)

        self.puff = gl.GLScatterPlotItem(size=7, color=(0.35, 0.68, 1.0, 0.9))
        self.view.addItem(self.puff)

    @staticmethod
    def _eye_vertex_colors(verts):
        x = verts[:, 0]
        u = np.arccos(np.clip(x / EYE_RADIUS, -1, 1))

        pupil_r = 0.24
        iris_r = 0.55
        limbus_r = 0.60

        sclera = np.array([0.93, 0.91, 0.87, 1.0])
        iris = np.array([0.25, 0.42, 0.60, 1.0])
        pupil = np.array([0.02, 0.02, 0.02, 1.0])
        limbus = np.array([0.75, 0.74, 0.70, 1.0])

        colors = np.tile(sclera, (len(verts), 1))

        def band(lo, hi, color_in, color_out):
            edge = (u >= lo) & (u <= hi)
            f = np.clip((u[edge] - lo) / (hi - lo), 0, 1)[:, None]
            colors[edge] = color_in * (1 - f) + color_out * f

        colors[u < pupil_r] = pupil
        band(pupil_r, pupil_r + 0.03, pupil, iris)
        colors[(u >= pupil_r + 0.03) & (u < iris_r)] = iris
        band(iris_r, limbus_r, iris, limbus)

        return colors

    def _build_stand(self):
        pole_top = np.array([POLE_X, 0.0, POLE_TOP_Z])
        device_attach = np.array([DEVICE_X + BODY_LEN, 0.0, 0.0])

        foot = gl.MeshData.cylinder(rows=2, cols=24, radius=[4.0, 4.0], length=0.8)
        self.stand_foot = gl.GLMeshItem(meshdata=foot, smooth=True, shader="shaded",
                                         color=(0.30, 0.30, 0.33, 1.0))
        self.stand_foot.translate(POLE_X, 0.0, FLOOR_Z)
        self.view.addItem(self.stand_foot)

        pole = gl.MeshData.cylinder(rows=8, cols=16, radius=[0.7, 0.7],
                                     length=POLE_TOP_Z - FLOOR_Z)
        self.stand_pole = gl.GLMeshItem(meshdata=pole, smooth=True, shader="shaded",
                                         color=(0.42, 0.43, 0.46, 1.0))
        self.stand_pole.translate(POLE_X, 0.0, FLOOR_Z)
        self.view.addItem(self.stand_pole)

        self.arm_device = gl.GLLinePlotItem(
            pos=np.array([[POLE_X, 0.0, 0.0], device_attach]),
            color=(0.5, 0.5, 0.53, 1.0), width=6, antialias=True
        )
        self.view.addItem(self.arm_device)

        self.arm_sensor = gl.GLLinePlotItem(
            pos=np.array([pole_top, SENSOR_POS]),
            color=(0.5, 0.5, 0.53, 1.0), width=6, antialias=True
        )
        self.view.addItem(self.arm_sensor)

    @staticmethod
    def _box_mesh(sx, sy, sz):
        hx, hy, hz = sx / 2, sy / 2, sz / 2
        verts = np.array([
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
        ])
        faces = np.array([
            [0, 1, 2], [0, 2, 3],
            [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1],
            [1, 5, 6], [1, 6, 2],
            [2, 6, 7], [2, 7, 3],
            [3, 7, 4], [3, 4, 0],
        ])
        return gl.MeshData(vertexes=verts, faces=faces)

    # ---------------- Data acquisition ----------------
    def _load_idle_demo(self):
        """Fallback curve shown before any real/simulated cycle is loaded."""
        all_t = np.linspace(0, 1, N_FRAMES)
        depth = np.array([deformation_depth(t) for t in all_t])
        distance = np.array([
            np.linalg.norm(SENSOR_POS - np.array([EYE_RADIUS - dd, 0, 0])) for dd in depth
        ])
        self._set_cycle(
            t_s=all_t * 10.0,
            distance_mm=distance,
            pump_pwm=np.zeros(N_FRAMES),
            source="idle demo",
        )
        self.ml_label.setText("No prediction yet")
        self.ml_label.setStyleSheet(
            "font-size:15px; font-weight:bold; padding:10px; border-radius:6px; "
            "background:#333; color:#eee;"
        )

    def _set_cycle(self, t_s, distance_mm, pump_pwm, source):
        n = min(len(t_s), len(distance_mm), len(pump_pwm), N_FRAMES)
        self.acq_t = np.asarray(t_s[:n], dtype=float)
        self.acq_distance = np.asarray(distance_mm[:n], dtype=float)
        self.acq_pump = np.asarray(pump_pwm[:n], dtype=float)

        valid = self.acq_distance > 0
        n_base = max(3, valid.sum() // 10) if valid.any() else 1
        self.acq_baseline = float(np.median(self.acq_distance[valid][:n_base])) if valid.any() \
            else float(self.acq_distance[0])

        self.n_frames_active = n
        self.slider.setRange(0, n - 1)
        self.status_label.setText(f"Loaded cycle from: {source} ({n} samples)")

    def fetch_live(self):
        ip = self.ip_edit.text().strip()
        if not ip:
            self.status_label.setText("Enter the device's IP address first.")
            return
        base_url = ip if ip.startswith("http") else f"http://{ip}"
        self.fetch_btn.setEnabled(False)
        self.status_label.setText("Fetching cycle from device (~10 s)…")
        self.worker = AcquisitionWorker(base_url)
        self.worker.finished_ok.connect(self._on_fetch_ok)
        self.worker.failed.connect(self._on_fetch_failed)
        self.worker.start()

    def _on_fetch_ok(self, data):
        self.fetch_btn.setEnabled(True)
        t = data.get("t_s", [])
        d = data.get("distance_mm", [])
        p = data.get("pump_pwm", [])
        if not t or not d:
            self.status_label.setText("Device response was missing data.")
            return
        self._set_cycle(t, d, p, source=f"device @ {self.ip_edit.text().strip()}")
        self._run_prediction()
        self.reset()

    def _on_fetch_failed(self, msg):
        self.fetch_btn.setEnabled(True)
        self.status_label.setText(f"Fetch failed: {msg}")

    def simulate_cycle(self):
        label = int(np.random.default_rng().integers(0, 3))
        t, d, p, true_iop = synth.simulate_cycle(label)
        self._set_cycle(t, d, p, source=f"simulated ({synth.CLASSES[label]}, true IOP≈{true_iop:.1f})")
        self._run_prediction()
        self.reset()

    def _run_prediction(self):
        feats = extract_features(self.acq_t, self.acq_distance, self.acq_pump)
        if self.model_bundle is None:
            self.ml_label.setText("Model not found — run train_model.py first")
            self.ml_label.setStyleSheet(
                "font-size:13px; font-weight:bold; padding:10px; border-radius:6px; "
                "background:#333; color:#e74c3c;"
            )
            return

        clf = self.model_bundle["model"]
        scaler = self.model_bundle["scaler"]
        classes = self.model_bundle["classes"]

        x = feats_to_vector(feats).reshape(1, -1)
        x_s = scaler.transform(x)
        proba = clf.predict_proba(x_s)[0]
        pred_idx = int(np.argmax(proba))
        pred_name = classes[pred_idx]
        confidence = float(proba[pred_idx]) * 100.0

        color = CLASS_COLORS.get(pred_name, "#888")
        self.ml_label.setText(f"{pred_name}  ({confidence:.0f}% confidence)")
        self.ml_label.setStyleSheet(
            f"font-size:15px; font-weight:bold; padding:10px; border-radius:6px; "
            f"background:{color}; color:#111;"
        )

    # ---------------- Frame update ----------------
    def update_frame(self, frame_idx: int):
        n = getattr(self, "n_frames_active", N_FRAMES)
        frame_idx = min(frame_idx, n - 1)
        self.frame = frame_idx

        distance = float(self.acq_distance[frame_idx])
        gain = self.gain_spin.value()
        depth = max(0.0, self.acq_baseline - distance) * gain

        verts = self.base_verts.copy()
        x = verts[:, 0]
        u = np.arccos(np.clip(x / EYE_RADIUS, -1, 1))
        falloff = np.exp(-(u / CORNEA_HALF_ANGLE) ** 2)
        verts[:, 0] = x - depth * falloff
        new_md = gl.MeshData(vertexes=verts, faces=self.faces, vertexColors=self.vertex_colors)
        self.eye_mesh.setMeshData(meshdata=new_md)

        apex = np.array([EYE_RADIUS - depth, 0.0, 0.0])
        self.beam.setData(pos=np.array([SENSOR_POS, apex]))

        pump_frac = float(self.acq_pump[frame_idx]) / 1023.0 if self.acq_pump[frame_idx] else 0.0
        if pump_frac > 0.03:
            n_particles = 10
            spread = np.linspace(0, 1, n_particles)
            travel = np.clip(pump_frac - spread * 0.15, 0, 1)
            px = NOZZLE_TIP_X + (apex[0] - NOZZLE_TIP_X) * travel
            py = 0.9 * np.sin(spread * 6 + frame_idx * 0.3) * travel
            pz = 0.9 * np.cos(spread * 6 + frame_idx * 0.3) * travel
            pos = np.column_stack([px, py, pz])
            self.puff.setData(pos=pos)
        else:
            self.puff.setData(pos=np.zeros((0, 3)))

        dist = float(np.linalg.norm(SENSOR_POS - apex))
        est_iop = 6.0 + 1.1 * distance - 4.0  # placeholder calibration only

        t_frac = self.acq_t[frame_idx] / max(self.acq_t[-1], 1e-6) * 100.0
        self.time_label.setText(f"Time: {t_frac:5.1f} %")
        self.depth_label.setText(f"Corneal deformation (visual): {depth:5.2f} mm")
        self.dist_label.setText(f"IR sensor distance: {distance:5.2f} mm")
        self.iop_label.setText(f"Est. IOP: {est_iop:5.1f} mmHg")

        xs = np.arange(frame_idx + 1)
        ys = self.acq_distance[: frame_idx + 1]
        self.curve.setData(xs, ys)
        self.marker.setData([frame_idx], [self.acq_distance[frame_idx]])

        self.slider.blockSignals(True)
        self.slider.setValue(frame_idx)
        self.slider.blockSignals(False)

    # ---------------- Controls ----------------
    def advance(self):
        n = getattr(self, "n_frames_active", N_FRAMES)
        nxt = self.frame + 1
        if nxt >= n:
            nxt = 0
        self.update_frame(nxt)

    def toggle_play(self):
        self.playing = not self.playing
        if self.playing:
            self.play_btn.setText("⏸  Pause")
            self.timer.start()
        else:
            self.play_btn.setText("▶  Play")
            self.timer.stop()

    def reset(self):
        self.playing = False
        self.timer.stop()
        self.play_btn.setText("▶  Play")
        self.update_frame(0)

    def on_slider(self, value):
        self.playing = False
        self.timer.stop()
        self.play_btn.setText("▶  Play")
        self.update_frame(value)


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    win = EyeTwinWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
