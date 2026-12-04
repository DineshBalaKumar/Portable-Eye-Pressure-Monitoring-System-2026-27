"""
Shared feature extraction for the 10-second acquisition cycle produced
by the NodeMCU device (real hardware) or by the synthetic generator
(training/testing). Keeping this in one module guarantees the live GUI
computes features exactly the same way the model was trained on.
"""

import numpy as np

FEATURE_ORDER = [
    "baseline_distance_mm",
    "peak_deformation_mm",
    "peak_time_s",
    "fwhm_s",
    "in_slope",
    "out_slope",
    "hysteresis_asymmetry",
    "noise_std",
    "peak_pump_pwm",
]


def extract_features(t, distance, pump=None):
    """
    t:        array of timestamps (s), typically 0..10
    distance: array of ToF distances (mm)
    pump:     optional array of pump PWM values (0-1023), same length as t

    Returns a dict of scalar features describing this one 10 s cycle.
    """
    t = np.asarray(t, dtype=float)
    d = np.asarray(distance, dtype=float)

    # Ignore zero/dropout samples (sensor timeout) when computing baseline.
    valid = d > 0
    if valid.sum() < 3:
        valid = np.ones_like(d, dtype=bool)

    n_base = max(3, valid.sum() // 10)
    baseline = float(np.median(d[valid][:n_base]))

    delta = baseline - d  # positive = target moved toward the sensor
    peak_idx = int(np.argmax(delta))
    peak_depth = float(delta[peak_idx])
    peak_time = float(t[peak_idx])

    half = peak_depth / 2.0
    above = delta >= half
    if above.any():
        idxs = np.where(above)[0]
        fwhm = float(t[idxs[-1]] - t[idxs[0]])
    else:
        fwhm = 0.0

    pre = delta[: peak_idx + 1]
    post = delta[peak_idx:]
    t_pre = t[: peak_idx + 1]
    t_post = t[peak_idx:]
    in_slope = float(np.polyfit(t_pre, pre, 1)[0]) if len(t_pre) > 1 else 0.0
    out_slope = float(np.polyfit(t_post, post, 1)[0]) if len(t_post) > 1 else 0.0
    hysteresis_asymmetry = float(abs(in_slope) - abs(out_slope))

    noise_std = float(np.std(np.diff(d))) if len(d) > 1 else 0.0

    feats = {
        "baseline_distance_mm": baseline,
        "peak_deformation_mm": peak_depth,
        "peak_time_s": peak_time,
        "fwhm_s": fwhm,
        "in_slope": in_slope,
        "out_slope": out_slope,
        "hysteresis_asymmetry": hysteresis_asymmetry,
        "noise_std": noise_std,
        "peak_pump_pwm": float(np.max(pump)) if pump is not None else 0.0,
    }
    return feats


def feats_to_vector(feats):
    return np.array([feats.get(k, 0.0) for k in FEATURE_ORDER], dtype=float)
