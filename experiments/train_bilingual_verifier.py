"""Train and evaluate a small classifier on frozen multilingual NLI scores."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from src.retrieval.tokenizer import tokenize
from src.verification.verifier import MODEL_NAME, nli_pair_scores

DATA = Path(__file__).resolve().parents[1] / "data/eval/bilingual_qa"
LABELS = ("entailment", "neutral", "contradiction")


def load_split(path):
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows or {row["label"] for row in rows} != set(LABELS):
        raise ValueError(f"{path} must contain all three evidence relations")
    return rows


def features(row, scores):
    evidence = {word for word in tokenize(row["evidence"]) if len(word) > 2}
    answer = {word for word in tokenize(row["answer"]) if len(word) > 2}
    shared = len(evidence & answer)
    return [
        *(scores[label] for label in LABELS),
        shared / max(len(answer), 1),
        shared / max(len(evidence), 1),
    ]


def encode(rows):
    inputs, logits = [], []
    for offset in range(0, len(rows), 8):
        batch = rows[offset:offset + 8]
        scores = nli_pair_scores([row["evidence"] for row in batch], [row["answer"] for row in batch])
        inputs.extend(features(row, score) for row, score in zip(batch, scores))
        logits.extend([math.log(max(score[label], 1e-8)) for label in LABELS] for score in scores)
    labels = torch.tensor([LABELS.index(row["label"]) for row in rows])
    return torch.tensor(inputs), torch.tensor(logits), labels


def train(inputs, logits, labels):
    layer = torch.nn.Linear(inputs.shape[1], len(LABELS))
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    optimizer = torch.optim.LBFGS(layer.parameters(), max_iter=80)

    def loss():
        optimizer.zero_grad()
        objective = F.cross_entropy(logits + layer(inputs), labels)
        objective = objective + 0.025 * (layer.weight.square().sum() + layer.bias.square().sum())
        objective.backward()
        return objective

    optimizer.step(loss)
    return layer.eval()


def evaluate(rows, original, trained, labels):
    summaries = {}
    for name, logits in (("base", original), ("trained", trained)):
        predictions = logits.argmax(dim=1).tolist()
        summaries[name] = {
            subset: {"correct": sum(predictions[i] == labels[i].item() for i in indexes), "total": len(indexes)}
            for subset in ("en", "hi", "all")
            for indexes in [[i for i, row in enumerate(rows) if subset == "all" or row["language"] == subset]]
        }
        summaries[name]["errors"] = [
            {"group": row["group"], "language": row["language"], "expected": row["label"],
             "predicted": LABELS[prediction]}
            for row, prediction in zip(rows, predictions) if row["label"] != LABELS[prediction]
        ]
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=Path("data/processed/bilingual_nli_head.json"))
    args = parser.parse_args()
    training_rows = load_split(args.data / "train.jsonl")
    testing_rows = load_split(args.data / "test.jsonl")
    if ({row["group"] for row in training_rows} & {row["group"] for row in testing_rows}
            or {row["question"].casefold() for row in training_rows}
            & {row["question"].casefold() for row in testing_rows}):
        raise ValueError("Training and test questions must belong to disjoint groups")

    training_inputs, training_logits, training_labels = encode(training_rows)
    layer = train(training_inputs, training_logits, training_labels)
    testing_inputs, testing_logits, testing_labels = encode(testing_rows)
    with torch.no_grad():
        report = {
            "train_examples": len(training_rows),
            "test_examples": len(testing_rows),
            "test_labels": dict(Counter(row["label"] for row in testing_rows)),
            **evaluate(testing_rows, testing_logits, testing_logits + layer(testing_inputs), testing_labels),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "base_model": MODEL_NAME, "labels": LABELS, "weight": layer.weight.tolist(),
        "bias": layer.bias.tolist(), "test_report": report,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
