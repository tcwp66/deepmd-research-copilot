# Interview Notes

## One-Minute Pitch

DeepMD Research Copilot is a domain AI application for machine-learning force-field training. Instead of building a generic PDF chatbot, it combines scientific parsers, RAG retrieval, and an agent-style DeepMD config checker. Users can upload `lcurve.out`, `model_devi.out`, Gaussian logs, or `input.json`, and the system returns metrics, plots, risks, and source-grounded suggestions.

## What I Actually Built

- Streamlit UI for local demo.
- FastAPI backend for engineering packaging.
- Chroma vector database over DeepMD / DP-GEN / Gaussian notes.
- Parsers for DeepMD training curves, DP-GEN model deviation, DP-GEN run logs, and Gaussian logs.
- Heuristic DeepMD `input.json` checker.
- RAG evaluation set and script.
- QLoRA experiment with Qwen2.5-7B-Instruct.

## RAG Explanation

RAG retrieves relevant chunks from a domain knowledge base and injects them into the model context. In this project, RAG is used for traceable troubleshooting: answers must cite the retrieved source IDs instead of relying only on the language model's memory.

## Agent Explanation

The agent part is not an autonomous black box. It is a workflow controller that decides which deterministic tool to use:

- lcurve parser for DeepMD training logs
- model deviation parser for DP-GEN exploration
- Gaussian parser for first-principles labeling logs
- input.json checker for DeepMD configuration risks

## LoRA Explanation

LoRA freezes the base model and trains small low-rank adapter matrices. QLoRA additionally loads the base model in 4-bit precision to save VRAM. In this project, LoRA was used as an experiment. The result showed that small SFT data can transfer answer style but may cause template-like repetition, so the final system relies more on tools and RAG.

## Safe Claims

Use these claims:

- "I built and packaged a domain AI assistant around a real DeepMD/DP-GEN workflow."
- "I used mature RAG and LoRA frameworks and focused on scientific workflow integration."
- "I evaluated retrieval with a small curated question set and documented bad cases."
- "I found that deterministic parsers are more reliable than small-sample LoRA for numeric diagnosis."

Avoid these claims:

- "I invented a new RAG algorithm."
- "The LoRA model is a production-grade DeepMD expert."
- "The system automatically fixes all DeepMD configs."

## Likely Questions

### Why not just use ChatGPT?

Because the key evidence is in local files: `lcurve.out`, `model_devi.out`, Gaussian logs, and private experiment notes. The system extracts numeric signals and retrieves local sources before generating suggestions.

### Why is this better than a PDF chatbot?

It has domain tools. It can parse training curves and model deviation distributions, which a generic chatbot cannot reliably compute from raw files.

### What is the biggest limitation?

The RAG database and heuristics need more expert-curated cases. The LoRA experiment also showed that 435 SFT examples are not enough for robust domain reasoning.
