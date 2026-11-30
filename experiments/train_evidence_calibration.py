"""Fit and evaluate an evidence calibration layer for the bilingual verifier."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from experiments.train_bilingual_verifier import DATA, load_split
from src.verification.evidence_calibration import LABELS, features
from src.verification.verifier import MODEL_NAME, nli_pair_scores


def encode(rows):
    scores = []
    for start in range(0, len(rows), 12):
        batch = rows[start:start + 12]
        scores.extend(nli_pair_scores(
            [row["evidence"] for row in batch], [row["answer"] for row in batch],
        ))
    return [{**row, "scores": score} for row, score in zip(rows, scores)]


def tensors(rows):
    inputs = torch.tensor([features(r["answer"], r["evidence"], r["scores"]) for r in rows], dtype=torch.float64)
    return inputs, inputs[:, :len(LABELS)], torch.tensor([LABELS.index(r["label"]) for r in rows])


def fit(inputs, logits, labels, regularization):
    layer = torch.nn.Linear(inputs.shape[1], len(LABELS), dtype=inputs.dtype)
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    optimizer = torch.optim.LBFGS(layer.parameters(), max_iter=120, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        objective = F.cross_entropy(logits + layer(inputs), labels)
        objective = objective + regularization * layer.weight.square().sum()
        objective.backward()
        return objective

    optimizer.step(loss)
    return layer.eval()


def select_regularization(rows, inputs, logits, labels):
    groups = list(dict.fromkeys(row["group"] for row in rows))
    random.Random(42).shuffle(groups)
    folds = {group: index % 4 for index, group in enumerate(groups)}
    membership = torch.tensor([folds[row["group"]] for row in rows])
    accuracy = {}
    for regularization in (0.1, 0.025, 0.005, 0.001, 0.0002):
        correct = 0
        for fold in range(4):
            valid = membership == fold
            trained = fit(inputs[~valid], logits[~valid], labels[~valid], regularization)
            with torch.no_grad():
                prediction = (logits[valid] + trained(inputs[valid])).argmax(dim=1)
                correct += (prediction == labels[valid]).sum().item()
        accuracy[regularization] = correct
    return max(accuracy, key=accuracy.get), accuracy


def evaluate(rows, predictions):
    return {
        key: {
            "correct": sum(prediction == LABELS.index(row["label"]) for row, prediction in samples),
            "total": len(samples),
            "confusion": dict(Counter(
                f"{row['label']} -> {LABELS[prediction]}" for row, prediction in samples
                if row["label"] != LABELS[prediction]
            )),
        }
        for key in ("all", "en", "hi", *LABELS)
        for samples in [[
            (row, prediction) for row, prediction in zip(rows, predictions)
            if key in ("all", row["language"], row["label"])
        ]]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached-scores", type=Path, help="Read train.jsonl and test.jsonl with cached base scores.")
    parser.add_argument("--output", type=Path, default=Path("data/processed/evidence_calibration.json"))
    args = parser.parse_args()
    if args.cached_scores:
        training, testing = (load_split(args.cached_scores / f"{name}.jsonl") for name in ("train", "test"))
    else:
        training, testing = (encode(load_split(DATA / f"{name}.jsonl")) for name in ("train", "test"))
    if {r["group"] for r in training} & {r["group"] for r in testing}:
        raise ValueError("Train and test groups must be disjoint.")
    inputs, logits, labels = tensors(training)
    regularization, validation = select_regularization(training, inputs, logits, labels)
    trained = fit(inputs, logits, labels, regularization)
    test_inputs, test_logits, _ = tensors(testing)
    with torch.no_grad():
        prediction = (test_logits + trained(test_inputs)).argmax(dim=1).tolist()
    report = {
        "train_validation_correct": validation,
        "base": evaluate(testing, test_logits.argmax(dim=1).tolist()),
        "calibrated": evaluate(testing, prediction),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "base_model": MODEL_NAME, "labels": LABELS,
        "weights": trained.weight.tolist(), "intercept": trained.bias.tolist(),
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
