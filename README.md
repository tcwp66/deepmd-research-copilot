# DeepMD Research Copilot

RAG + Agent assistant for machine-learning force-field training workflows.

This project packages a local research copilot for DeepMD-kit, DP-GEN, and Gaussian workflows. It is designed for practical force-field training diagnosis rather than generic PDF chatting.

## Why This Project

Machine-learning force-field training is usually blocked by scattered evidence:

- DeepMD `lcurve.out` tells whether force and energy errors are converging.
- DP-GEN `model_devi.out` tells whether active learning is selecting useful candidate structures.
- Gaussian logs tell whether first-principles labels are trustworthy.
- `input.json` controls descriptor, cutoff, learning rate, batch size, and training schedule.
- Experimental notes and server logs contain the real troubleshooting history.

DeepMD Research Copilot combines deterministic tools, RAG retrieval, and an agent-style config checker so a beginner can upload files, inspect metrics, and get source-grounded suggestions.

## Architecture

```mermaid
flowchart LR
    U["User"] --> UI["Streamlit UI"]
    U --> API["FastAPI Backend"]

    UI --> T["Scientific Tools"]
    API --> T

    T --> L["DeepMD lcurve parser"]
    T --> D["DP-GEN deviation parser"]
    T --> G["Gaussian log parser"]
    T --> C["input.json config checker"]

    UI --> R["RAG Retriever"]
    API --> R
    R --> V["Chroma Vector DB"]
    V --> K["DeepMD / DP-GEN / Gaussian notes"]

    R --> A["Answer with citations"]
    T --> A
```

## Core Features

| Module | What it does | Current status |
| --- | --- | --- |
| Document RAG | Retrieves DeepMD, DP-GEN, Gaussian, notes, and troubleshooting chunks from Chroma. Returned answers are required to cite source IDs. | Implemented |
| Training log analysis tool | Parses DeepMD `lcurve.out`, extracts learning curve columns, final RMSE values, train/validation gaps, and convergence hints. | Implemented |
| DP-GEN deviation tool | Parses `model_devi.out`, classifies frames into accurate/candidate/failed using `f_trust_lo` and `f_trust_hi`. | Implemented |
| DP-GEN run log tool | Parses `dpgen_run.log` signals such as failed jobs, Gaussian failures, walltime gates, and no valid Gaussian data. | Implemented |
| Gaussian log tool | Extracts SCF energy, normal termination, optimization status, and force/displacement metrics. | Implemented |
| Config checker Agent | Reads DeepMD `input.json` and reports risks in descriptor cutoff, learning rate, batch size, training steps, and data coverage. | Implemented |
| RAG evaluation | Provides 40 curated questions and a script to compare naive retrieval, category filtering, and lexical reranking. | Implemented |
| LoRA experiment | QLoRA adapter was trained as an experimental module; current conclusion is that small SFT data causes template-like answers, so production use should prefer tools + RAG. | Experimental |

## Repository Layout

```text
backend/
  api.py                  FastAPI endpoints
  rag_service.py          Chroma retrieval service
tools/
  deepmd_lcurve_parser.py DeepMD lcurve parser
  dpgen_deviation_parser.py
  dpgen_run_log_parser.py
  gaussian_parser.py
  deepmd_config_checker.py
  diagnostics.py
scripts/
  build_index.py          Build Chroma index from JSONL chunks
  rag_answer.py           CLI RAG answer with Ollama
eval/
  rag_questions.jsonl     40 retrieval evaluation questions
  rag_eval.py             Retrieval evaluation script
data/
  chunks.jsonl            Curated retrieval chunks
vector_db/
  chroma/                 Local Chroma database
lora_config/
  ...                     LLaMA-Factory LoRA experiment configs
app.py                    Streamlit frontend
Dockerfile
docker-compose.yml
```

## Quick Start

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run the FastAPI backend:

```powershell
uvicorn backend.api:app --host 0.0.0.0 --port 8000
```

Open API docs:

```text
http://localhost:8000/docs
```

Run the Streamlit demo UI in another terminal:

```powershell
streamlit run copilot_ui.py
```

Open:

```text
http://localhost:8501
```

## Build or Update the RAG Knowledge Base

Convert PDF / Markdown / TXT / log files into JSONL chunks:

```powershell
python scripts\ingest_documents.py docs examples --out data\chunks.jsonl --category DeepMD
```

Append new experiment notes without deleting existing chunks:

```powershell
python scripts\ingest_documents.py D:\my_deepmd_notes --out data\chunks.jsonl --category DeepMD --append
```

Rebuild the Chroma index:

```powershell
python scripts\build_index.py
```

Run with Docker Compose:

```powershell
docker compose up --build
```

Services:

```text
FastAPI:   http://localhost:8000
Streamlit: http://localhost:8501
```

## API Examples

Health check:

```powershell
curl http://localhost:8000/health
```

RAG retrieval:

```powershell
curl -X POST http://localhost:8000/rag/query `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"DeepMD force loss does not decrease. What should I check?\",\"top_k\":5,\"category\":\"DeepMD\",\"mode\":\"category\"}"
```

Analyze a DeepMD training curve:

```powershell
curl -X POST "http://localhost:8000/tools/analyze-log" `
  -F "file=@examples/lcurve_sample.out"
```

Check a DeepMD config:

```powershell
curl -X POST "http://localhost:8000/agent/check-config-file" `
  -F "file=@examples/input_sample.json"
```

## RAG Evaluation

The evaluation set contains 40 questions across DeepMD, DP-GEN, Gaussian, data generation, strain, and RAG usage.

Run naive retrieval:

```powershell
python eval\rag_eval.py --mode naive --top-k 8 --out eval\rag_eval_naive.csv
```

Run category-filtered retrieval:

```powershell
python eval\rag_eval.py --mode category --top-k 8 --out eval\rag_eval_category.csv
```

Run lexical rerank after retrieval:

```powershell
python eval\rag_eval.py --mode rerank --top-k 8 --out eval\rag_eval_rerank.csv
```

Metrics reported:

- `hit_at_1`
- `hit_at_3`
- `hit_at_5`
- top retrieved source path and topic

Current local evaluation:

| Mode | hit@1 | hit@3 | hit@5 |
| --- | ---: | ---: | ---: |
| naive | 0.700 | 0.800 | 0.850 |
| category filter | 0.750 | 0.825 | 0.825 |
| lexical rerank | 0.625 | 0.775 | 0.850 |

Takeaway: category filtering improves top-1 precision, while naive lexical reranking is not always helpful because DeepMD, DP-GEN, and Gaussian troubleshooting notes share many terms.

The goal is not to claim benchmark-level performance, but to show a reproducible evaluation loop and bad-case analysis for a domain RAG application.

## LoRA Experiment

This repository includes a QLoRA experiment using Qwen2.5-7B-Instruct and LLaMA-Factory.

Summary:

```text
SFT examples: 435
Train split: 391
Validation split: 44
Best checkpoint observed: checkpoint-100
checkpoint-100 eval_loss: 0.7101
final checkpoint eval_loss: 0.7957
```

Important conclusion:

Small, template-like SFT data made the LoRA adapter learn some diagnostic style, but it also produced repetitive answers. For this project, LoRA is treated as an experiment, while deterministic tools and source-grounded RAG are the reliable production path.

## Resume-Safe Project Description

> Built DeepMD Research Copilot, a RAG + Agent assistant for machine-learning force-field training workflows. The system supports DeepMD `lcurve.out`, DP-GEN `model_devi.out` / run logs, Gaussian logs, and DeepMD `input.json` analysis; integrates Chroma-based retrieval over domain notes; exposes both Streamlit and FastAPI interfaces; and includes a 40-question retrieval evaluation set with bad-case analysis. Also ran a Qwen2.5-7B QLoRA experiment to study the limits of small-sample domain SFT.

## Limitations

- RAG quality depends on the curated chunk database and local embedding model availability.
- The config checker is heuristic and should not replace expert review.
- LoRA is experimental in this version and should not be advertised as a production expert model.
- Docker image does not bundle large local model weights or private server logs.
