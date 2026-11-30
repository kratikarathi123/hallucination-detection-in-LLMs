# Claim verification (Person 3)

Takes each claim and its retrieved evidence (Person 2) and labels the claim
**supported / contradicted / unsupported**, with raw scores for the confidence + explanation step (Person 4).

## How it works
1. `src/verification/pipeline.py` reads `data/processed/evidence.json`.
2. Each passage is prefixed with its title and split into sentence-based chunks of at most 800 characters
   (the NLI model only reads about 512 tokens).
3. `src/verification/verifier.py` scores every (chunk, claim) pair with a multilingual NLI model
   (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`): evidence = premise, claim = hypothesis.
   Entailment maps to supported, contradiction to contradicted, and neutral to insufficient evidence.
4. The verifier adjusts scores for original claim wording, reviews relevant excerpts, and uses the
   confirmed evidence to assign a label. Conflicting evidence can leave the claim unsupported.

## Run
```
pip install torch transformers sentencepiece
python -m src.verification.pipeline                       # evidence.json -> verification.json
python -m src.verification.pipeline --evidence A.json --out B.json
python -m experiments.inspect_verification 1:2            # show per-passage scores for sample 1, claim 2
```
The first run downloads the model (about 1 GB). 75 claims take several minutes on CPU.

## Output: `data/processed/verification.json` (one record per claim)
```
{
  "sample_id": 1, "claim_id": 2, "claim": "...", "language": "en",
  "retrieval_status": "success",
  "label": "supported" | "contradicted" | "unsupported",
  "support_score": 0.90,          # strongest entailment probability over all chunks
  "contradict_score": 0.88,       # strongest contradiction probability over all chunks
  "best_evidence": { "text", "title", "url", "source_type", "docid", "rank", "chunk", ... },
  "reason": null,                 # "no evidence retrieved" when there was nothing to score
  "num_passages": 10, "num_chunks_scored": 15,
  "passage_scores": [ { "title", "url", "source_type", "chunk", "text_preview",
                        "entailment", "neutral", "contradiction" }, ... ]   # one entry per chunk
}
```
`source_type` is one of `miracl`, `marathi_wikipedia`, `sangraha_verified`, `web_search`.

## Evaluation tools (`experiments/`)
- `score_verification.py`: scores `verification.json` against hand labels and compares decision rules
  and evidence sources per language, without re-running the model (`--split dev|test` is supported).
- `evaluate_verification.py` + `adapters/fever.py`, `adapters/xnli.py`: label-based evaluation on public datasets.
- `check_claims_dataset.py`: sanity checks on a claims file.
- `data/eval/`: draft gold labels and a draft false-claim set (en/hi/bn/mr).
  **All labels and the Hindi/Bengali/Marathi translations are unreviewed drafts** (see `review_sheet.csv`).

## Latest accuracy report

The report includes the held-out English and Hindi evidence benchmark and the
app replay with supplied passages. [Accuracy report](../data/results/accuracy_report.json)
