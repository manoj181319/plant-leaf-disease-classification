"""Save one validation photo and its TFLite prediction for a phone parity check."""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from train_tomato import dataset, records


def main() -> None:
    output = Path("artifacts/phone_test")
    output.mkdir(parents=True, exist_ok=True)
    row = next(row for row in records("val", None) if row["label"] == "Tomato___healthy")
    image_path = Path("data/plantvillage/images") / row["image_path"]
    (output / "tomato_validation.jpg").write_bytes(image_path.read_bytes())
    labels = json.loads(Path("artifacts/tomato_mobile/labels.json").read_text(encoding="utf-8"))
    interpreter = tf.lite.Interpreter(model_path="artifacts/tomato_mobile/tomato_float32.tflite")
    interpreter.allocate_tensors()
    image, _ = next(iter(dataset([row], labels, batch_size=1, training=False)))
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], image.numpy())
    interpreter.invoke()
    scores = interpreter.get_tensor(interpreter.get_output_details()[0]["index"])[0]
    best = int(np.argmax(scores))
    report = {"source_image": row["image_path"], "actual_label": row["label"], "predicted_label": labels[best], "predicted_score": float(scores[best])}
    (output / "expected.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
