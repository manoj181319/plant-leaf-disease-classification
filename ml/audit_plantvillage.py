"""Audit the pinned PlantVillage archive and create group-safe tomato manifests."""

import argparse
import csv
import hashlib
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

REVISION = "9e97599868962bd0079b8db4b7f1efa9185fa1e7"
SEED = 20261227


def leaf_group(path: str, leaf_map: dict) -> str:
    label, filename = path.split("/")[2:4]
    identifier = filename.replace("_final_masked", "").split("___")[-1].split("copy")[0]
    identifier = Path(identifier).stem.lower().strip()
    suggestions = leaf_map.get(identifier, [])
    matches = [value for value in suggestions if value.startswith(label + ":::")]
    return matches[0] if matches else f"fallback_{label}_{identifier}"


def read_split(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/plantvillage"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/plantvillage/audit"))
    args = parser.parse_args()
    root, output = args.data_dir, args.output_dir
    archive = root / "data.zip"
    train = read_split(root / "splits/color_train.txt")
    test = read_split(root / "splits/color_test.txt")
    leaf_map = json.loads((root / "leaf_grouping/leaf-map.json").read_text(encoding="utf-8"))
    if len(train) != len(set(train)) or len(test) != len(set(test)) or set(train) & set(test):
        raise ValueError("Duplicate or overlapping split paths")
    with zipfile.ZipFile(archive) as zf:
        members = {name for name in zf.namelist() if not name.endswith("/")}
        missing = (set(train) | set(test)) - members
        if missing:
            raise ValueError(f"{len(missing)} split paths missing from archive; example: {sorted(missing)[0]}")
        color = {name for name in members if name.startswith("raw/color/") and name.lower().endswith((".jpg", ".jpeg", ".png"))}
    if color != set(train) | set(test):
        raise ValueError(f"Color images and source split differ: {len(color)} archive, {len(set(train) | set(test))} split")
    all_counts = Counter(path.split("/")[2] for path in color)
    tomato_train = [path for path in train if path.startswith("raw/color/Tomato___")]
    tomato_test = [path for path in test if path.startswith("raw/color/Tomato___")]
    groups = defaultdict(list)
    for path in tomato_train:
        groups[leaf_group(path, leaf_map)].append(path)
    test_groups = {leaf_group(path, leaf_map) for path in tomato_test}
    overlap = test_groups & groups.keys()
    excluded = sorted(path for group in overlap for path in groups.pop(group))
    tomato_train = [path for path in tomato_train if path not in set(excluded)]
    by_label = defaultdict(list)
    for group, paths in groups.items():
        by_label[paths[0].split("/")[2]].append(group)
    rng = random.Random(SEED)
    val_groups = set()
    for label, label_groups in sorted(by_label.items()):
        rng.shuffle(label_groups)
        val_groups.update(label_groups[: max(1, round(len(label_groups) * 0.15))])
    rows = [(path, path.split("/")[2], leaf_group(path, leaf_map), "val" if leaf_group(path, leaf_map) in val_groups else "train") for path in tomato_train]
    rows += [(path, path.split("/")[2], leaf_group(path, leaf_map), "test") for path in tomato_test]
    counts = Counter((row[1], row[3]) for row in rows)
    if len({row[1] for row in rows}) != 10 or any(counts[label, split] == 0 for label in by_label for split in ("train", "val", "test")):
        raise ValueError("Expected ten tomato classes with examples in each split")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "tomato_manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("image_path", "label", "leaf_group", "split"))
        writer.writerows(sorted(rows))
    digest = hashlib.sha256()
    with archive.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(block)
    (output / "excluded_train_overlap.txt").write_text("\n".join(excluded) + ("\n" if excluded else ""), encoding="utf-8")
    report = {"source": "mohanty/PlantVillage", "revision": REVISION, "configuration": "color", "archive_sha256": digest.hexdigest(), "seed": SEED, "validation_group_fraction": 0.15, "source_train_images": len(train), "source_test_images": len(test), "color_images": len(color), "class_counts": dict(sorted(all_counts.items())), "excluded_source_train_images_overlapping_test": len(excluded), "tomato_split_counts": {label: {split: counts[label, split] for split in ("train", "val", "test")} for label in sorted(by_label)}, "tomato_groups": {"train": len(groups.keys() - val_groups), "val": len(val_groups), "test": len(test_groups)}}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("color_images", "tomato_split_counts", "tomato_groups")}, indent=2))
    print(f"Wrote {output / 'tomato_manifest.csv'} and {output / 'report.json'}")


if __name__ == "__main__":
    main()
