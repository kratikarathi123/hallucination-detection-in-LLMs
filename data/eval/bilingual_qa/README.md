# English and Hindi question-and-answer verification

Each JSONL row contains a question, a standalone answer, an evidence passage,
and its relation to the answer. Each question has one supporting example, one
contradicting example, and one example with insufficient evidence. The last two
use the same answer and different passages. This tests whether the verifier
reads the evidence instead of treating a wrong answer as a contradiction by default.

Each split contains 200 distinct questions and 600 evidence rows. Each has 100
English and 100 Hindi questions. The splits share no question, answer, or exact
evidence text. Hindi includes Devanagari and Romanized answers, sometimes with
English evidence. The passages are authored evaluation text. Many describe
fictional records. Newly added rows identify their topic and origin. The Mars
regression stays in the test split.

The app's evidence calibration uses the base model scores plus text
alignment features. Its weights were fitted on the expanded training split.
Regularization is selected using folds grouped by question, and the test split
is used only for scoring. Run from the repository root with the multilingual
model available locally.

```sh
USE_TF=0 OMP_NUM_THREADS=4 python3 -m experiments.train_evidence_calibration
```

The benchmark measures evidence classification using supplied passages and
standalone answers. The [latest accuracy report](../../results/accuracy_report.json)
also includes a separate app replay with claim extraction.
