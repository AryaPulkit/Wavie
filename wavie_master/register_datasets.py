"""Register an image folder with a dataset tag used by DeepfakeDataset(data=<tag>).

Usage (from anywhere):
    python wavie_master/register_datasets.py <image_folder> <0=real|1=fake> <dataset_tag>

Example:
    python wavie_master/register_datasets.py data/FF++/real 0 FF_full
    python wavie_master/register_datasets.py data/FF++/fake 1 FF_full

This writes an index of the folder's images to <image_folder>/info$na.txt and adds
the folder to wavie_master/<dataset_tag>/realRatio.txt or fakeRatio.txt.
Folders inside the data root (<repo>/data, or $WAVIE_DATA_ROOT) are recorded relative
to it, so the ratio files stay portable across machines.
"""
import os
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("WAVIE_DATA_ROOT", PACKAGE_DIR.parent / "data")).resolve()

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff'}


def list_images(base_folder: Path):
    """Recursively find image files under base_folder; return paths relative to it."""
    return sorted(
        str(p.relative_to(base_folder))
        for p in base_folder.rglob('*')
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )


def _ratio_entry(base_folder: Path) -> str:
    """Path to record in the ratio file: relative to DATA_ROOT when possible."""
    try:
        return str(base_folder.relative_to(DATA_ROOT))
    except ValueError:
        return str(base_folder)


def _save(data, base_folder: Path, dataset: str, ratio_name: str):
    with open(base_folder / "info$na.txt", "w") as f:
        for i in data:
            f.write(f"{i}\n")

    ratio_dir = PACKAGE_DIR / dataset
    ratio_dir.mkdir(exist_ok=True)
    ratio_file = ratio_dir / ratio_name
    entry = _ratio_entry(base_folder)

    existing = []
    if ratio_file.exists():
        existing = [ln.split()[0] for ln in ratio_file.read_text().splitlines() if ln.strip()]
    if entry not in existing:
        with open(ratio_file, "a") as f:
            f.write(f"{entry} {len(data)} \n")


def saveRealData(data, base_folder, dataset):
    _save(data, Path(base_folder).resolve(), dataset, "realRatio.txt")


def saveFakeData(data, base_folder, dataset):
    _save(data, Path(base_folder).resolve(), dataset, "fakeRatio.txt")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[2] not in ("0", "1"):
        sys.exit(__doc__)
    loc = Path(sys.argv[1]).resolve()
    image_type = sys.argv[2]
    dataset = sys.argv[3]
    images = list_images(loc)

    if image_type == "0":
        saveRealData(images, loc, dataset)
    else:
        saveFakeData(images, loc, dataset)
    print(f"Registered {len(images)} images from {loc} as {'real' if image_type == '0' else 'fake'} in '{dataset}'")
