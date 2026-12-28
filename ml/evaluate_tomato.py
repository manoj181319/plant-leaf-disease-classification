"""Evaluate the selected tomato checkpoint once on the untouched test split."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from train_tomato import dataset, records

MODEL_DIR = Path("artifacts/tomato_continued")
OUTPUT_DIR = Path("artifacts/tomato_test_evaluation")


def main() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"{OUTPUT_DIR} already exists; test results should not be overwritten")
    labels = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))
    rows = records("test", None)
    if len(rows) != 3639 or len(labels) != 10:
        raise ValueError("Unexpected tomato test count or label list")
    y_true = np.array([labels.index(row["label"]) for row in rows])
    test_data = dataset(rows, labels, batch_size=32, training=False)
    model = tf.keras.models.load_model(MODEL_DIR / "best.keras")
    probabilities = model.predict(test_data.map(lambda image, target: image), verbose=2)
    y_pred = probabilities.argmax(axis=1)

    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    per_class = classification_report(y_true, y_pred, labels=list(range(len(labels))), target_names=labels, output_dict=True, zero_division=0)
    summary = {
        "checkpoint": str(MODEL_DIR / "best.keras"),
        "test_images": len(rows),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "per_class": {label: per_class[label] for label in labels},
        "note": "PlantVillage color test split only; not a phone-photo or field-performance estimate.",
    }
    OUTPUT_DIR.mkdir(parents=True)
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (OUTPUT_DIR / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["actual/predicted", *labels])
        for label, counts in zip(labels, matrix):
            writer.writerow([label, *counts])
    with (OUTPUT_DIR / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "actual", "predicted", "predicted_score"])
        for row, predicted, scores in zip(rows, y_pred, probabilities):
            writer.writerow([row["image_path"], row["label"], labels[predicted], float(scores[predicted])])

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.imshow(matrix, cmap="Blues")
    short_labels = [label.removeprefix("Tomato___").replace("_", " ") for label in labels]
    ax.set_xticks(range(len(labels)), short_labels, rotation=65, ha="right")
    ax.set_yticks(range(len(labels)), short_labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title("Tomato test confusion matrix (counts)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=7, color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    print(f"Test images: {len(rows)}")
    print(f"Accuracy: {summary['accuracy']:.4f}")
    print(f"Macro F1: {summary['macro_f1']:.4f}")
    print(f"Saved results to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
