import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

LABEL_NAMES = {
    0: "Bug / Crash",
    1: "UX / Performance",
    2: "Praise / General",
}


def compute_multiclass_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(y_true)

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)

        if np.any(mask):
            bin_acc = np.mean(accuracies[mask])
            bin_conf = np.mean(confidences[mask])
            ece += (np.sum(mask) / n_total) * abs(bin_acc - bin_conf)

    return float(ece)


def compute_multiclass_brier(y_true: np.ndarray, probs: np.ndarray, n_classes: int = 3) -> float:
    scores = []
    for c in range(n_classes):
        y_binary = (y_true == c).astype(int)
        scores.append(brier_score_loss(y_binary, probs[:, c]))
    return float(np.mean(scores))


def safe_roc_auc_ovr_macro(y_true: np.ndarray, y_proba: np.ndarray) -> float | None:
    present_classes = np.unique(y_true)
    if len(present_classes) < 2:
        return None
    try:
        return float(
            roc_auc_score(
                y_true,
                y_proba,
                multi_class="ovr",
                average="macro",
                labels=[0, 1, 2],
            )
        )
    except ValueError:
        return None


def main():
    parser = argparse.ArgumentParser(description="Train calibrated TF-IDF + LinearSVC baseline.")
    parser.add_argument("--train-csv", type=str, default="data/processed/train.csv")
    parser.add_argument("--test-csv", type=str, default="data/processed/test.csv")
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    parser.add_argument("--max-features", type=int, default=15000)
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()

    artifacts_dir = Path(args.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.train_csv).dropna(subset=["clean_text", "label"])
    test_df = pd.read_csv(args.test_csv).dropna(subset=["clean_text", "label"])

    X_train = train_df["clean_text"].astype(str).tolist()
    y_train = train_df["label"].astype(int).to_numpy()

    X_test = test_df["clean_text"].astype(str).tolist()
    y_test = test_df["label"].astype(int).to_numpy()

    _, class_counts = np.unique(y_train, return_counts=True)
    min_class_count = int(np.min(class_counts))
    if min_class_count < 2:
        raise ValueError(
            f"Need at least 2 training samples per class for calibration, got {min_class_count}."
        )

    effective_cv = min(args.cv_folds, min_class_count)
    if effective_cv < args.cv_folds:
        print(
            f"[INFO] Smallest training class has {min_class_count} samples; "
            f"using cv={effective_cv} instead of {args.cv_folds}."
        )

    base_svm = LinearSVC(C=1.0, class_weight="balanced", random_state=42)
    calibrated_svm = CalibratedClassifierCV(
        estimator=base_svm,
        method="sigmoid",
        cv=effective_cv,
        ensemble=True,
    )

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=args.max_features,
                    sublinear_tf=True,
                    stop_words="english",
                ),
            ),
            ("clf", calibrated_svm),
        ]
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)

    accuracy = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    per_class_f1_arr = f1_score(y_test, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    per_class_f1 = {LABEL_NAMES[i]: float(per_class_f1_arr[i]) for i in range(3)}

    roc_auc_ovr_macro = safe_roc_auc_ovr_macro(y_test, y_proba)
    ece = compute_multiclass_ece(y_test, y_proba, n_bins=10)
    brier = compute_multiclass_brier(y_test, y_proba, n_classes=3)

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2],
        target_names=[LABEL_NAMES[0], LABEL_NAMES[1], LABEL_NAMES[2]],
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "model_name": "TF-IDF (1-2 ngrams) + Calibrated LinearSVC (Platt)",
        "test_samples": int(len(y_test)),
        "cv_folds_used": int(effective_cv),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "roc_auc_ovr_macro": round(roc_auc_ovr_macro, 4) if roc_auc_ovr_macro is not None else None,
        "expected_calibration_error": round(ece, 4),
        "brier_score": round(brier, 4),
        "per_class_f1": {k: round(v, 4) for k, v in per_class_f1.items()},
        "classification_report": report_dict,
    }

    model_path = artifacts_dir / "baseline_pipeline.joblib"
    metrics_path = artifacts_dir / "metrics_report.json"

    joblib.dump(pipeline, model_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=== Baseline Model Evaluation (Unseen Test Set) ===")
    print(f"Accuracy                        : {metrics['accuracy'] * 100:.2f}%")
    print(f"Macro F1                        : {metrics['macro_f1']:.4f}")
    print(f"ROC-AUC (OvR Macro)             : {metrics['roc_auc_ovr_macro']}")
    print(f"Expected Calibration Error (ECE): {metrics['expected_calibration_error']:.4f}")
    print(f"Brier Score                     : {metrics['brier_score']:.4f}")
    print("\nPer-Class F1:")
    for cls_name, score in metrics["per_class_f1"].items():
        print(f"  - {cls_name}: {score:.4f}")
    print(f"\nSaved model   -> {model_path}")
    print(f"Saved metrics -> {metrics_path}")


if __name__ == "__main__":
    main()