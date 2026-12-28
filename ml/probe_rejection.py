"""Probe whether existing tomato features can reject other PlantVillage crops."""

import json
import argparse
import random
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from train_tomato import records

ROOT = Path("data/plantvillage")
SEED = 20261227


def balanced_sample(paths, per_class):
    groups = defaultdict(list)
    for path in paths:
        groups[path.split("/")[2]].append(path)
    rng = random.Random(SEED)
    result = []
    for label, members in sorted(groups.items()):
        rng.shuffle(members)
        result.extend(members[:per_class])
    return result


def extract(model, paths, archive):
    features, scores = [], []
    for offset in range(0, len(paths), 32):
        batch = []
        for path in paths[offset:offset + 32]:
            image = tf.io.decode_image(archive.read(path), channels=3, expand_animations=False)
            image = tf.image.resize(image, (224, 224))
            batch.append(tf.keras.applications.mobilenet_v2.preprocess_input(image).numpy())
        z, p = model(np.stack(batch), training=False)
        features.append(z.numpy())
        scores.append(p.numpy())
    return np.concatenate(features), np.concatenate(scores)


def hard_negative_features(model, paths):
    """Use supplied non-leaf photos and simple flips as extra gate negatives."""
    images = []
    for path in paths:
        with ImageOps.exif_transpose(Image.open(path)).convert('RGB') as image:
            pixels = np.asarray(image)
        resized = tf.image.resize(pixels, (224, 224)).numpy()
        prepared = tf.keras.applications.mobilenet_v2.preprocess_input(resized)
        images.extend([prepared, np.flip(prepared, axis=1), np.flip(prepared, axis=0)])
    if not images:
        return np.empty((0, 1280), dtype=np.float32)
    features, _ = model(np.stack(images), training=False)
    return features.numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hard-negative', action='append', type=Path, default=[],
                        help='Locally supplied non-tomato image; may be given more than once')
    args = parser.parse_args()
    model = tf.keras.models.load_model("artifacts/tomato_continued/best.keras")
    two_outputs = tf.keras.Model(model.input, [model.layers[-2].output, model.output])
    tomato_train = balanced_sample([row["image_path"] for row in records("train", None)], 100)
    tomato_val = balanced_sample([row["image_path"] for row in records("val", None)], 30)
    other_train = balanced_sample([line.strip() for line in (ROOT / "splits/color_train.txt").read_text().splitlines() if line.startswith("raw/color/") and not line.startswith("raw/color/Tomato___")], 20)
    other_test = balanced_sample([line.strip() for line in (ROOT / "splits/color_test.txt").read_text().splitlines() if line.startswith("raw/color/") and not line.startswith("raw/color/Tomato___")], 10)
    with zipfile.ZipFile(ROOT / "data.zip") as archive:
        z_train, p_train = extract(two_outputs, tomato_train, archive)
        z_val, p_val = extract(two_outputs, tomato_val, archive)
        z_other_train, _ = extract(two_outputs, other_train, archive)
        z_other_test, p_other_test = extract(two_outputs, other_test, archive)
    extra_features = hard_negative_features(two_outputs, args.hard_negative)
    z_other_train = np.concatenate([z_other_train, extra_features])
    scaler = StandardScaler().fit(np.concatenate([z_train, z_other_train]))
    classifier = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
    classifier.fit(scaler.transform(np.concatenate([z_train, z_other_train])), np.r_[np.ones(len(z_train)), np.zeros(len(z_other_train))])
    positive = classifier.predict_proba(scaler.transform(z_val))[:, 1]
    negative = classifier.predict_proba(scaler.transform(z_other_test))[:, 1]
    threshold = float(np.quantile(positive, 0.05))
    softmax_threshold = float(np.quantile(p_val.max(axis=1), 0.05))
    synthetic = []
    for rgb in ((0, 0, 0), (255, 255, 255), (128, 128, 128), (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0)):
        synthetic.append(np.full((224, 224, 3), rgb, dtype=np.float32))
    rng = np.random.default_rng(SEED)
    synthetic.append(rng.integers(0, 256, (224, 224, 3)).astype(np.float32))
    gradient = np.linspace(0, 255, 224, dtype=np.float32)
    synthetic.append(np.broadcast_to(gradient[None, :, None], (224, 224, 3)).copy())
    synthetic.append(np.broadcast_to(gradient[:, None, None], (224, 224, 3)).copy())
    z_synthetic, p_synthetic = two_outputs(tf.keras.applications.mobilenet_v2.preprocess_input(np.stack(synthetic)), training=False)
    synthetic_gate = classifier.predict_proba(scaler.transform(z_synthetic.numpy()))[:, 1]
    raw_weights = (classifier.coef_[0] / scaler.scale_).astype(float)
    raw_bias = float(classifier.intercept_[0] - np.sum(scaler.mean_ * raw_weights))
    other_by_class = defaultdict(list)
    for path, probability in zip(other_test, negative):
        other_by_class[path.split("/")[2]].append(float(probability))
    output = {
        "tomato_train": len(tomato_train), "tomato_validation": len(tomato_val),
        "other_crop_train": len(other_train), "other_crop_test": len(other_test),
        "hard_negative_images": len(args.hard_negative),
        "hard_negative_augmented_samples": len(extra_features),
        "gate_threshold": threshold,
        "tomato_validation_accepted": float(np.mean(positive >= threshold)),
        "other_crop_test_rejected": float(np.mean(negative < threshold)),
        "softmax_threshold_at_same_tomato_acceptance": softmax_threshold,
        "other_crop_test_rejected_by_softmax": float(np.mean(p_other_test.max(axis=1) < softmax_threshold)),
        "other_crop_test_softmax_at_least_0_9": float(np.mean(p_other_test.max(axis=1) >= 0.9)),
        "other_crop_rejection_by_class": {label: float(np.mean(np.array(values) < threshold)) for label, values in sorted(other_by_class.items())},
        "synthetic_nonleaf_rejected": int(np.sum(synthetic_gate < threshold)),
        "synthetic_nonleaf_scores": [float(value) for value in synthetic_gate],
        "synthetic_nonleaf_softmax_top_scores": [float(value) for value in p_synthetic.numpy().max(axis=1)],
    }
    print(json.dumps(output, indent=2))
    destination = Path("artifacts/rejection_probe")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "report.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    (destination / "gate.json").write_text(json.dumps({"feature_size": len(raw_weights), "weights": raw_weights.tolist(), "bias": raw_bias, "threshold": threshold, "tomato_validation_acceptance": output["tomato_validation_accepted"], "other_crop_test_rejection": output["other_crop_test_rejected"], "hard_negative_images": len(args.hard_negative), "hard_negative_augmented_samples": len(extra_features)}, indent=2) + "\n", encoding="utf-8")
    np.savez(destination / "probe.npz", tomato_features=z_train, tomato_val_features=z_val, other_features=z_other_train, other_test_features=z_other_test)


if __name__ == "__main__":
    main()
