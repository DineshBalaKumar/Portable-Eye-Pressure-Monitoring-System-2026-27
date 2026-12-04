"""
Train the glaucoma-severity classifier on the synthetic dataset and
save a model bundle (model + scaler + feature order + class names) for
use by test_model.py and digital_twin_live.py.

Usage:
    python train_model.py
"""

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib

from features import FEATURE_ORDER
from generate_synthetic_dataset import build_dataset, CLASSES


def main():
    df = build_dataset(n_per_class=500)
    df.to_csv("synthetic_glaucoma_dataset.csv", index=False)

    X = df[FEATURE_ORDER].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=7, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = RandomForestClassifier(
        n_estimators=300, max_depth=8, random_state=7, class_weight="balanced"
    )
    clf.fit(X_train_s, y_train)

    pred = clf.predict(X_test_s)
    print("Held-out accuracy:", accuracy_score(y_test, pred))
    print(classification_report(
        y_test, pred, target_names=[CLASSES[i] for i in sorted(CLASSES)]
    ))

    joblib.dump(
        {
            "model": clf,
            "scaler": scaler,
            "features": FEATURE_ORDER,
            "classes": CLASSES,
        },
        "glaucoma_model.joblib",
    )
    print("Saved model -> glaucoma_model.joblib")


if __name__ == "__main__":
    main()
