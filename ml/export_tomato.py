"""Export the selected tomato model to float32 TFLite and compare predictions."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf

from train_tomato import dataset, records

SOURCE = Path("artifacts/tomato_continued")
OUTPUT = Path("artifacts/tomato_mobile")


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} already exists; review it before exporting again")
    labels = json.loads((SOURCE / "labels.json").read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(SOURCE / "best.keras")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converted = converter.convert()

    interpreter = tf.lite.Interpreter(model_content=converted)
    interpreter.allocate_tensors()
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    if tuple(input_info["shape"]) != (1, 224, 224, 3) or input_info["dtype"] != np.float32:
        raise ValueError(f"Unexpected TFLite input: {input_info}")
    if tuple(output_info["shape"]) != (1, 10) or output_info["dtype"] != np.float32:
        raise ValueError(f"Unexpected TFLite output: {output_info}")

    # Use validation images for a conversion check. The held-out test remains untouched.
    samples = defaultdict(list)
    for row in records("val", None):
        if len(samples[row["label"]]) < 3:
            samples[row["label"]].append(row)
    rows = [row for label in labels for row in samples[label]]
    if len(rows) != 30:
        raise ValueError("Expected three validation samples for each of ten labels")
    maximum_errors = []
    matching_predictions = 0
    for images, _ in dataset(rows, labels, batch_size=1, training=False):
        keras_scores = model(images, training=False).numpy()
        interpreter.set_tensor(input_info["index"], images.numpy())
        interpreter.invoke()
        tflite_scores = interpreter.get_tensor(output_info["index"])
        maximum_errors.append(float(np.max(np.abs(keras_scores - tflite_scores))))
        matching_predictions += int(keras_scores.argmax() == tflite_scores.argmax())

    report = {
        "source_model": str(SOURCE / "best.keras"),
        "format": "TensorFlow Lite float32",
        "model_bytes": len(converted),
        "sha256": hashlib.sha256(converted).hexdigest(),
        "input_shape": [1, 224, 224, 3],
        "input_dtype": "float32",
        "input_preprocessing": "Decode RGB, resize to 224x224, convert to float32, then pixel / 127.5 - 1.0 (MobileNetV2 preprocessing).",
        "output_shape": [1, 10],
        "output_dtype": "float32",
        "output_meaning": "Softmax scores in the same order as labels.json",
        "validation_samples_compared": len(rows),
        "matching_top1_predictions": matching_predictions,
        "maximum_absolute_score_difference": max(maximum_errors),
        "note": "Conversion check only; not a mobile-device benchmark or field evaluation.",
    }
    OUTPUT.mkdir(parents=True)
    (OUTPUT / "tomato_float32.tflite").write_bytes(converted)
    (OUTPUT / "labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "model_info.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
