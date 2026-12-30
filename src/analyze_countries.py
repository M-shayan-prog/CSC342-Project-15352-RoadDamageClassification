"""Check whether the fine-tuned model relies on the country instead of the damage.

Usage: python src/analyze_countries.py --data <crop folder>
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from tensorflow import keras

from common import CLASS_CODES
from train import MODELS, RESULTS, load_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/crops"))
    data = parser.parse_args().data

    table = pd.read_csv(data / "crops.csv")
    x, _ = load_split(data, table, "test")
    model = keras.models.load_model(MODELS / "finetune.keras")
    test = table[table.split == "test"].copy()
    test["correct"] = [CLASS_CODES[i] for i in model.predict(x, batch_size=64, verbose=0).argmax(1)] == test.label

    by_group = test.groupby(["label", "country"]).correct.agg(correct="sum", crops="count").reset_index()
    by_group["recall"] = by_group.correct / by_group.crops
    by_group.to_csv(RESULTS / "recall_by_class_and_country.csv", index=False)

    # A rule that ignores the image and predicts the most common training class of the country.
    rule = table[table.split == "train"].groupby("country").label.agg(lambda s: s.value_counts().index[0])
    potholes = test[test.label == "D40"]
    summary = {
        "pothole_recall_india": potholes[potholes.country == "India"].correct.mean(),
        "pothole_recall_other_countries": potholes[potholes.country != "India"].correct.mean(),
        "accuracy_model": test.correct.mean(),
        "accuracy_country_only_rule": (test.country.map(rule) == test.label).mean(),
    }
    summary = {k: round(float(v), 4) for k, v in summary.items()}
    (RESULTS / "country_check.json").write_text(json.dumps(summary, indent=2))
    print(by_group.round(3).to_string(index=False))
    print(summary)


if __name__ == "__main__":
    main()
