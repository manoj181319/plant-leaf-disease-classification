"""Extract only tomato images named in the audited manifest for training."""

import csv
import zipfile
from pathlib import Path

ROOT = Path("data/plantvillage")


def main() -> None:
    with (ROOT / "audit/tomato_manifest.csv").open(encoding="utf-8", newline="") as file:
        paths = [row["image_path"] for row in csv.DictReader(file)]
    destination = ROOT / "images"
    with zipfile.ZipFile(ROOT / "data.zip") as archive:
        for index, name in enumerate(paths, 1):
            if not name.startswith("raw/color/Tomato___") or ".." in Path(name).parts:
                raise ValueError(f"Unexpected archive path: {name}")
            target = destination / name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as source, target.open("wb") as output:
                    output.write(source.read())
            if index % 2000 == 0:
                print(f"Prepared {index}/{len(paths)}", flush=True)
    print(f"Prepared {len(paths)} tomato images in {destination}")


if __name__ == "__main__":
    main()
