"""
Evaluate the trained model on a fresh synthetic batch (unseen samples,
same generator) and save a confusion matrix image.

Usage:
    python test_model.py
"""

import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from features import FEATURE_ORDER
from generate_synthetic_dataset import build_dataset, CLASSES


def main():
    bundle = joblib.load("glaucoma_model.joblib")
    clf, scaler = bundle["model"], bundle["scaler"]

    df = build_dataset(n_per_class=150)  # fresh synthetic batch
    X = scaler.transform(df[FEATURE_ORDER].values)
    y = df["label"].values

    pred = clf.predict(X)
    print("Test accuracy:", accuracy_score(y, pred))
    print(classification_report(
        y, pred, target_names=[CLASSES[i] for i in sorted(CLASSES)]
    ))

    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES.values(), rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES)))
    ax.set_yticklabels(CLASSES.values())
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig("confusion_matrix.png", dpi=150)
    print("Saved confusion_matrix.png")


if __name__ == "__main__":
    main()
