"""Continue the saved tomato baseline for a few more epochs without overwriting it."""

import argparse
import json
from pathlib import Path

import tensorflow as tf

from train_tomato import SEED, dataset, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3, help="Additional epochs to run")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    source = Path("artifacts/tomato_baseline")
    output = Path("artifacts/tomato_continued")
    if not (source / "best.keras").is_file():
        parser.error(f"Missing {source / 'best.keras'}")
    if output.exists():
        parser.error(f"{output} already exists; move it aside before another continuation run")

    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    labels = json.loads((source / "labels.json").read_text(encoding="utf-8"))
    if config["smoke_test"] or config["train_images"] != 12306 or config["validation_images"] != 2210:
        parser.error("Expected the complete audited tomato baseline")
    train_rows = records("train", None)
    val_rows = records("val", None)
    if sorted({row["label"] for row in train_rows}) != labels:
        parser.error("Current manifest labels differ from the saved model")

    tf.keras.utils.set_random_seed(SEED)
    model = tf.keras.models.load_model(source / "best.keras")
    output.mkdir(parents=True)
    (output / "labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
    (output / "config.json").write_text(json.dumps({"source": str(source / "best.keras"), "additional_epochs": args.epochs, "batch_size": config["batch_size"], "seed": SEED}, indent=2) + "\n", encoding="utf-8")
    history = model.fit(
        dataset(train_rows, labels, config["batch_size"], True),
        validation_data=dataset(val_rows, labels, config["batch_size"], False),
        epochs=args.epochs,
        verbose=2,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(str(output / "best.keras"), monitor="val_loss", save_best_only=True),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
        ],
    )
    (output / "history.json").write_text(json.dumps({key: [float(value) for value in values] for key, values in history.history.items()}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved continuation results to {output}")


if __name__ == "__main__":
    main()
