"""
Synthetic dataset generator for the glaucoma-screening ML pipeline.

There is no real patient data here. This module fabricates plausible
10-second acquisition cycles (pump pressure profile + resulting ToF
distance trace) for three classes, based on a simplified, NOT clinically
validated model of corneal biomechanics:

  - Normal:            compliant cornea -> larger, smooth, symmetric
                        deformation response; roughly normal IOP.
  - Glaucoma Suspect:   stiffer cornea, mildly asymmetric recovery,
                        borderline-elevated IOP.
  - Glaucoma:           stiff cornea, small/fast/asymmetric response
                        (reduced corneal hysteresis), higher IOP.

This exists purely so the ML pipeline (train_model.py / test_model.py /
digital_twin_live.py) has a learnable, reproducible signal to develop
and demo against. Swap this out for real device recordings before
drawing any real conclusions.
"""

import numpy as np
import pandas as pd

from features import extract_features, FEATURE_ORDER

RNG = np.random.default_rng(42)

SENSOR_BASELINE_MM = 42.0   # rest distance sensor<->target, arbitrary demo units
DURATION_S = 10.0
N_SAMPLES = 100              # matches the NodeMCU's 100 ms sampling over 10 s
T = np.linspace(0, DURATION_S, N_SAMPLES)

CLASSES = {0: "Normal", 1: "Glaucoma Suspect", 2: "Glaucoma"}


def _pump_profile(peak_pwm, center=5.0, width=1.4):
    return peak_pwm * np.exp(-((T - center) / width) ** 2)


def simulate_cycle(label):
    """Generate one synthetic (t, distance_mm, pump_pwm, true_iop) cycle."""
    if label == 0:      # Normal
        iop = RNG.normal(15, 2.5)
        compliance = RNG.normal(1.0, 0.08)
        hysteresis = RNG.normal(1.0, 0.05)   # 1.0 == symmetric in/out slopes
    elif label == 1:     # Suspect
        iop = RNG.normal(23, 2.0)
        compliance = RNG.normal(0.80, 0.08)
        hysteresis = RNG.normal(0.75, 0.08)
    else:                # Glaucoma
        iop = RNG.normal(29, 3.5)
        compliance = RNG.normal(0.55, 0.10)
        hysteresis = RNG.normal(0.50, 0.10)

    iop = max(iop, 6.0)
    compliance = float(np.clip(compliance, 0.25, 1.3))
    hysteresis = float(np.clip(hysteresis, 0.2, 1.3))

    peak_pwm = RNG.uniform(700, 950)   # applied puff strength varies run to run
    pump = _pump_profile(peak_pwm)

    max_depth = 3.4 * compliance * (peak_pwm / 850.0) / (1 + 0.015 * iop)
    center = 5.0 + RNG.normal(0, 0.05)

    width_in = 1.3
    width_out = width_in / hysteresis   # low hysteresis -> faster (narrower) recovery

    depth = np.where(
        T <= center,
        max_depth * np.exp(-((T - center) / width_in) ** 2),
        max_depth * np.exp(-((T - center) / width_out) ** 2),
    )

    distance = SENSOR_BASELINE_MM - depth
    distance += RNG.normal(0, 0.03, size=N_SAMPLES)  # sensor noise

    return T.copy(), distance, pump, float(iop)


def build_dataset(n_per_class=400):
    rows = []
    for label, name in CLASSES.items():
        for _ in range(n_per_class):
            t, d, p, iop = simulate_cycle(label)
            feats = extract_features(t, d, p)
            feats["label"] = label
            feats["label_name"] = name
            feats["true_iop_mmHg"] = iop
            rows.append(feats)
    df = pd.DataFrame(rows)
    cols = FEATURE_ORDER + ["true_iop_mmHg", "label", "label_name"]
    return df[cols]


if __name__ == "__main__":
    df = build_dataset(n_per_class=500)
    df.to_csv("synthetic_glaucoma_dataset.csv", index=False)
    print(f"Saved {len(df)} rows -> synthetic_glaucoma_dataset.csv")
    print(df["label_name"].value_counts())
