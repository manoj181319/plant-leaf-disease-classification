"""Train a frozen MobileNetV2 tomato baseline; leave the test split untouched."""

import argparse
import csv
import json
import random
from pathlib import Path

import tensorflow as tf

ROOT = Path("data/plantvillage")
SIZE = (224, 224)
SEED = 20261227


def records(split: str, limit: int | None):
    with (ROOT / "audit/tomato_manifest.csv").open(encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == split]
    if limit:
        rng = random.Random(SEED)
        rng.shuffle(rows)
        rows = rows[:limit]
    return rows


def dataset(rows, labels, batch_size, training):
    paths = [str(ROOT / "images" / row["image_path"]) for row in rows]
    targets = [labels.index(row["label"]) for row in rows]
    missing = [path for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Run ml/prepare_tomato.py first: {missing[0]}")
    ds = tf.data.Dataset.from_tensor_slices((paths, targets))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)

    def decode(path, target):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape((None, None, 3))
        image = tf.image.resize(image, SIZE)
        image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
        return image, target

    return ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit-per-split", type=int, help="Small code check only; never use for final results")
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(SEED)
    train_rows = records("train", args.limit_per_split)
    val_rows = records("val", args.limit_per_split)
    labels = sorted({row["label"] for row in records("train", None)})
    if len(labels) != 10:
        raise ValueError("Expected ten tomato labels")
    train_ds = dataset(train_rows, labels, args.batch_size, True)
    val_ds = dataset(val_rows, labels, args.batch_size, False)
    backbone = tf.keras.applications.MobileNetV2(input_shape=(*SIZE, 3), include_top=False, weights="imagenet")
    backbone.trainable = False
    inputs = tf.keras.Input(shape=(*SIZE, 3))
    features = backbone(inputs, training=False)
    outputs = tf.keras.layers.Dense(len(labels), activation="softmax")(tf.keras.layers.GlobalAveragePooling2D()(features))
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    output = Path("artifacts/tomato_smoke" if args.limit_per_split else "artifacts/tomato_baseline")
    output.mkdir(parents=True, exist_ok=True)
    (output / "labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
    (output / "config.json").write_text(json.dumps({"seed": SEED, "image_size": SIZE, "preprocessing": "tf.keras.applications.mobilenet_v2.preprocess_input", "train_images": len(train_rows), "validation_images": len(val_rows), "epochs": args.epochs, "batch_size": args.batch_size, "smoke_test": bool(args.limit_per_split)}, indent=2) + "\n", encoding="utf-8")
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, verbose=2, callbacks=[tf.keras.callbacks.ModelCheckpoint(str(output / "best.keras"), monitor="val_loss", save_best_only=True), tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)])
    (output / "history.json").write_text(json.dumps({key: [float(value) for value in values] for key, values in history.history.items()}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved training outputs to {output}")


if __name__ == "__main__":
    main()
