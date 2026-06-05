# Resume Package: DeepMD Research Copilot

## Project Name

DeepMD Research Copilot: RAG + Agent Assistant for Machine-Learning Force-Field Training

## Resume Bullet Version

Built a domain AI assistant for DeepMD / DP-GEN / Gaussian force-field training workflows. The system supports file upload, automatic log-type detection, DeepMD `lcurve.out` analysis, DP-GEN model-deviation classification, Gaussian convergence parsing, DeepMD `input.json` risk checking, Chroma-based RAG retrieval with citations, and a FastAPI + Streamlit engineering interface.

## Chinese Resume Version

构建面向机器学习力场训练的 DeepMD Research Copilot 科研助手，支持 DeepMD `lcurve.out`、DP-GEN `model_devi.out` / run log、Gaussian log 和 DeepMD `input.json` 的上传解析、指标提取、可视化诊断与风险建议；基于 Chroma 搭建领域 RAG 检索，并使用 FastAPI + Streamlit 完成工程化封装，构造 40 个问题评测 naive retrieval、类别过滤和 rerank 策略效果。

## What To Emphasize

- Domain differentiation: DeepMD / DP-GEN / Gaussian workflow, not a generic PDF chatbot.
- Deterministic tools: numeric parsing is more reliable than pure LLM answers.
- RAG with citations: answers can be traced back to source chunks.
- Agent-style workflow: route different files to different tools.
- Evaluation: 40-question retrieval set with hit@1 / hit@3 / hit@5 and bad-case analysis.
- LoRA honesty: QLoRA was an experiment; small SFT data caused template-like responses, so production design uses tools + RAG as the core.

## What Not To Claim

- Do not claim you invented a new RAG algorithm.
- Do not claim the LoRA is a production expert model.
- Do not claim the config checker replaces expert review.
- Do not claim all answers are always correct.

## Interview Explanation

The project is built around the observation that force-field training diagnosis is file-driven. A generic chatbot cannot reliably infer convergence or candidate selection from raw logs. Therefore, I separated the system into three layers:

1. Tools parse numeric evidence from logs and configs.
2. RAG retrieves source-grounded workflow knowledge.
3. The LLM summarizes parsed evidence and retrieved sources into actionable suggestions.

## Evaluation Results

| Mode | hit@1 | hit@3 | hit@5 |
| --- | ---: | ---: | ---: |
| naive retrieval | 0.700 | 0.800 | 0.850 |
| category filter | 0.750 | 0.825 | 0.825 |
| lexical rerank | 0.625 | 0.775 | 0.850 |

Interpretation:

Category filtering improved top-1 precision. Simple lexical reranking was not robust because DeepMD, DP-GEN, and Gaussian notes share overlapping vocabulary such as "failed", "force", "training", and "candidate".

## Demo Flow

1. Open Streamlit UI.
2. Upload `examples/lcurve_sample.out`.
3. Show parsed DeepMD loss metrics and diagnostic advice.
4. Upload `examples/model_devi_sample.out`.
5. Show accurate / candidate / failed classification.
6. Upload `examples/input_sample.json` to the FastAPI endpoint or config checker.
7. Run a RAG query such as:

```text
DeepMD force loss does not decrease. What should I check?
```

8. Show retrieved sources and explain why answers need citations.

## One-Sentence Pitch

This is a domain AI engineering project that turns DeepMD / DP-GEN / Gaussian troubleshooting from scattered logs and notes into a source-grounded RAG + Agent workflow.
