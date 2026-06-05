# RAG Bad Case Analysis

This file is a template for documenting retrieval failures after running `eval/rag_eval.py`.

## Evaluation Setup

```text
Question set: eval/rag_questions.jsonl
Vector DB: vector_db/chroma
Embedding model: BAAI/bge-m3
Modes:
- naive
- category
- rerank
```

## Summary Table

| Mode | hit@1 | hit@3 | hit@5 | Notes |
| --- | ---: | ---: | ---: | --- |
| naive | 0.700 | 0.800 | 0.850 | Baseline retrieval without filters. |
| category | 0.750 | 0.825 | 0.825 | Uses known category labels; improves top-1 precision. |
| rerank | 0.625 | 0.775 | 0.850 | Lexical overlap reranking hurts top-1 because many scientific terms are shared across workflows. |

## Common Bad Cases

### 1. Query is too broad

Example:

```text
Why does training fail?
```

Problem:

The query does not specify DeepMD, DP-GEN, Gaussian, or config files, so retrieved chunks may mix unrelated troubleshooting notes.

Fix:

Add a UI prompt asking the user to choose a workflow category or upload the relevant file.

### 2. Similar terms across workflows

Example:

```text
failed jobs
```

Problem:

`failed` can refer to DP-GEN model deviation classification, Gaussian jobs, or Slurm jobs.

Fix:

Use category filtering and return source type metadata in the answer.

### 3. Missing numeric context

Example:

```text
Is my force error good?
```

Problem:

The retrieval may return general DeepMD convergence advice, but the user did not provide `rmse_f_trn`, `rmse_f_val`, units, or training step.

Fix:

Route the user to the lcurve parser and answer using parsed metrics.

## Engineering Decision

For this project, deterministic tools should handle numeric evidence first. RAG should provide background and troubleshooting context. The final answer should combine:

```text
parsed metrics + retrieved sources + conservative diagnosis
```

The category-filtering result is the most useful engineering signal. If the user uploads a DeepMD file or selects a workflow tab, the system should pass that category into retrieval instead of relying on global search.
