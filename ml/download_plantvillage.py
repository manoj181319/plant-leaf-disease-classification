"""Download the complete pinned PlantVillage archive and audit metadata."""

from pathlib import Path

from huggingface_hub import hf_hub_download

REPOSITORY = "mohanty/PlantVillage"
REVISION = "9e97599868962bd0079b8db4b7f1efa9185fa1e7"
FILES = (
    "data.zip",
    "leaf_grouping/leaf-map.json",
    "splits/color_train.txt",
    "splits/color_test.txt",
    "README.md",
    "plant_village.py",
)


def main() -> None:
    destination = Path("data/plantvillage")
    for name in FILES:
        path = hf_hub_download(REPOSITORY, name, repo_type="dataset", revision=REVISION, local_dir=destination)
        print(path, flush=True)


if __name__ == "__main__":
    main()
