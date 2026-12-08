"""Score the detector against answers.csv.

    .venv\Scripts\python to_detect\check.py

Reads every image in this folder, classifies it, and prints what the model said
next to the truth. Add --device cpu to keep off the GPU while something else is
using it.
"""
import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import ROOT                       # noqa: E402
from predict import classify, load            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "tea_leaf_classifier.pt"))
    ap.add_argument("--device", choices=["cuda", "cpu"])
    args = ap.parse_args()

    answers = {r["file"]: r for r in csv.DictReader(open(HERE / "answers.csv", encoding="utf-8"))}
    model, size, classes, device = load(args.model, args.device)
    print(f"{len(classes)} classes on {device}\n")
    print(f"{'file':14s} {'predicted':18s} {'conf':>6s}  {'truth':18s} ok")

    scored = correct = 0
    for name in sorted(answers):
        path = HERE / name
        if not path.is_file():
            continue
        prob = classify(model, size, device, path)
        k = int(prob.argmax())
        truth = answers[name]["true_class"]
        if truth.startswith("NOT A TEA LEAF"):
            mark = "--"            # no right answer exists; left out of the score
        else:
            scored += 1
            hit = classes[k] == truth
            correct += hit
            mark = "yes" if hit else "NO"
        print(f"{name:14s} {classes[k]:18s} {prob[k]:6.1%}  {truth:18s} {mark}")

    print(f"\n{correct}/{scored} correct on the tea leaves "
          f"({correct / scored:.1%})" if scored else "\nnothing scored")
    print("Most of these were training images - see README.txt before quoting that number.")


if __name__ == "__main__":
    main()
