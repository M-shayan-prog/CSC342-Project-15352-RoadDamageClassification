"""Build a balanced set of road damage crops from the RDD2022 training images.

Usage: python src/prepare_data.py --raw <raw data folder> --out <crop folder>
The raw folder is the output of download_data.py: <country>/train/images and .../annotations/xmls.
"""
import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from common import CLASS_CODES, CLASS_NAMES, SEED, crop_and_resize, square_region

RESULTS = Path(__file__).resolve().parent.parent / "results"
MIN_BOX_SIDE = 32     # the longer side of a box must have at least this many pixels
MAX_PER_CLASS = 2500  # keeps CPU training manageable
BLOCK = 20            # consecutive image numbers that must stay in the same split


def read_annotations(folder):
    """Return one row per usable annotated box, and the number of boxes dropped."""
    rows, dropped = [], {"other_class": 0, "invalid_or_small": 0, "duplicate": 0}
    country = folder.name
    for xml_path in sorted((folder / "train" / "annotations" / "xmls").glob("*.xml")):
        stem = xml_path.stem
        image_path = folder / "train" / "images" / f"{stem}.jpg"
        if stem.startswith(".") or not image_path.exists():
            continue
        root = ET.parse(xml_path).getroot()
        width, height = (int(float(root.findtext(f"size/{k}"))) for k in ("width", "height"))
        seen = set()
        for obj in root.iter("object"):
            code = (obj.findtext("name") or "").strip()
            if code not in CLASS_CODES:
                dropped["other_class"] += 1
                continue
            box = [float(obj.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")]
            box = [max(box[0], 0), max(box[1], 0), min(box[2], width), min(box[3], height)]
            if box[2] <= box[0] or box[3] <= box[1] or max(box[2] - box[0], box[3] - box[1]) < MIN_BOX_SIDE:
                dropped["invalid_or_small"] += 1
                continue
            key = (code, *box)
            if key in seen:
                dropped["duplicate"] += 1
                continue
            seen.add(key)
            number = int(re.findall(r"\d+", stem)[-1])
            rows.append(dict(path=f"{country}/train/images/{image_path.name}", image=stem, country=country,
                             group=f"{country}_{number // BLOCK}", label=code,
                             xmin=box[0], ymin=box[1], xmax=box[2], ymax=box[3]))
    return rows, dropped


def balance(boxes):
    """Take the same number of boxes per class, spread over countries as evenly as possible."""
    target = min(MAX_PER_CLASS, boxes["label"].value_counts().min())
    chosen = []
    for _, group in boxes.groupby("label"):
        shuffled = group.sample(frac=1, random_state=SEED)
        # Rank 0 is the first box of every country, rank 1 the second, and so on.
        rank = shuffled.groupby("country").cumcount()
        chosen.append(shuffled.assign(rank=rank).sort_values("rank", kind="stable").head(target))
    return pd.concat(chosen).drop(columns="rank").reset_index(drop=True)


def split(boxes):
    """70/15/15 split. Blocks of consecutive images always stay in the same split."""
    folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    boxes["split"] = "train"
    for i, (_, index) in enumerate(folds.split(boxes, boxes["label"], boxes["group"])):
        if i < 3:
            boxes.loc[index, "split"] = "test"
        elif i < 6:
            boxes.loc[index, "split"] = "val"
    assert boxes.groupby("group")["split"].nunique().max() == 1, "an image block is in two splits"
    return boxes


def save_crops(boxes, raw, out):
    files = pd.Series(index=boxes.index, dtype=object)
    for path, in_image in boxes.groupby("path"):
        with Image.open(raw / path) as image:
            for i, row in in_image.iterrows():
                region = square_region(row.xmin, row.ymin, row.xmax, row.ymax, *image.size)
                relative = f"{row.split}/{row.label}/{row.image}_{i}.jpg"
                (out / relative).parent.mkdir(parents=True, exist_ok=True)
                crop_and_resize(image, region).save(out / relative, quality=95)
                files[i] = relative
    return files


def plot_samples(boxes, out):
    fig, axes = plt.subplots(4, 6, figsize=(12, 8.6))
    for r, code in enumerate(CLASS_CODES):
        sample = boxes[(boxes.label == code) & (boxes.split == "train")].sample(6, random_state=SEED)
        for ax, (_, row) in zip(axes[r], sample.iterrows()):
            ax.imshow(Image.open(out / row.file))
            ax.set_title(row.country, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[r][0].set_ylabel(f"{code}\n{CLASS_NAMES[r]}", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "sample_crops.png", dpi=130)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/crops"))
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty. Choose a new folder.")
    RESULTS.mkdir(exist_ok=True)

    rows = []
    for folder in sorted(p for p in args.raw.iterdir() if (p / "train" / "annotations").is_dir()):
        found, dropped = read_annotations(folder)
        print(f"{folder.name}: {len(found)} usable boxes, dropped {dropped}")
        rows += found
    boxes = pd.DataFrame(rows)
    print("\nUsable boxes:\n", pd.crosstab(boxes.country, boxes.label, margins=True))

    boxes = split(balance(boxes))
    boxes["file"] = save_crops(boxes, args.raw, args.out)
    boxes.to_csv(args.out / "crops.csv", index=False)
    plot_samples(boxes, args.out)

    print("\nSelected crops by country:\n", pd.crosstab(boxes.country, boxes.label, margins=True))
    print("\nSelected crops by split:\n", pd.crosstab(boxes.split, boxes.label, margins=True))
    pd.crosstab([boxes.split, boxes.country], boxes.label).to_csv(RESULTS / "dataset_counts.csv")


if __name__ == "__main__":
    main()
