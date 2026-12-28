"""Export tomato class scores and shared features for the crop eligibility gate."""

import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from train_tomato import dataset, records

SOURCE = Path("artifacts/tomato_continued/best.keras")
GATE = Path("artifacts/rejection_probe/gate.json")
OUTPUT = Path("artifacts/tomato_guarded")


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} already exists; review it before exporting again")
    model = tf.keras.models.load_model(SOURCE)
    combined = tf.keras.Model(model.input, [model.output, model.layers[-2].output])
    converted = tf.lite.TFLiteConverter.from_keras_model(combined).convert()
    interpreter = tf.lite.Interpreter(model_content=converted)
    interpreter.allocate_tensors()
    outputs = interpreter.get_output_details()
    score_output = next(item for item in outputs if tuple(item["shape"]) == (1, 10))
    feature_output = next(item for item in outputs if tuple(item["shape"]) == (1, 1280))
    gate = json.loads(GATE.read_text(encoding="utf-8"))
    labels = json.loads(Path("artifacts/tomato_mobile/labels.json").read_text(encoding="utf-8"))
    rows = [row for row in records("val", None) if row["label"] == "Tomato___healthy"][:10]
    max_score_error = max_feature_error = 0.0
    for image, _ in dataset(rows, labels, batch_size=1, training=False):
        expected_scores, expected_features = combined(image, training=False)
        interpreter.set_tensor(interpreter.get_input_details()[0]["index"], image.numpy())
        interpreter.invoke()
        max_score_error = max(max_score_error, float(np.max(np.abs(expected_scores.numpy() - interpreter.get_tensor(score_output["index"])))))
        max_feature_error = max(max_feature_error, float(np.max(np.abs(expected_features.numpy() - interpreter.get_tensor(feature_output["index"])))))
    report = {
        "model_bytes": len(converted), "sha256": hashlib.sha256(converted).hexdigest(),
        "input_shape": [1, 224, 224, 3], "score_tensor_index": int(score_output["index"]),
        "feature_tensor_index": int(feature_output["index"]),
        "max_score_difference": max_score_error, "max_feature_difference": max_feature_error,
        "samples_compared": len(rows), "gate_threshold": gate["threshold"],
        "note": "Gate calibrated on tomato validation and other PlantVillage crops; not validated on arbitrary phone photos.",
    }
    OUTPUT.mkdir(parents=True)
    (OUTPUT / "tomato_guarded.tflite").write_bytes(converted)
    (OUTPUT / "tomato_labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "tomato_gate.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "export_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
