# AtomSim LoRA Training

This folder contains a starter QLoRA setup for fine-tuning a Qwen2.5-style research assistant on the AtomSim SFT data.

## 1. Convert Data

From `G:\rag`:

```powershell
python scripts\convert_lora_data.py
```

Outputs:

- `lora_data/atomsim_messages_train.jsonl`
- `lora_data/atomsim_messages_val.jsonl`
- `lora_data/atomsim_alpaca_train.json`
- `lora_data/atomsim_alpaca_val.json`
- `lora_data/dataset_info.json`
- `lora_data/conversion_summary.json`

The `messages_*.jsonl` files are useful for custom TRL scripts. The `alpaca_*.json` files and `dataset_info.json` are prepared for LLaMA-Factory.

## 2. Prepare LLaMA-Factory

On a GPU server:

```bash
git clone https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,bitsandbytes]"
```

Copy these project files into LLaMA-Factory:

```bash
cp /path/to/rag/lora_data/atomsim_alpaca_train.json data/
cp /path/to/rag/lora_data/atomsim_alpaca_val.json data/
cp /path/to/rag/lora_data/dataset_info.json data/dataset_info.json
cp /path/to/rag/lora_config/llamafactory_qwen2_5_7b_qlora.yaml .
```

If `data/dataset_info.json` already exists, merge the two AtomSim dataset entries into the existing file instead of replacing it.

## 3. Train

```bash
llamafactory-cli train llamafactory_qwen2_5_7b_qlora.yaml
```

Recommended starting point:

- Base model: `Qwen/Qwen2.5-7B-Instruct`
- Method: 4-bit QLoRA
- LoRA rank: 16
- Epochs: 3
- Effective batch size: 8
- Cutoff length: 2048

For a smaller GPU, reduce `cutoff_len` to `1536` or `1024`. For a larger GPU, increase `per_device_train_batch_size` before changing LoRA rank.

## 4. Merge Adapter

After training:

```bash
cp /path/to/rag/lora_config/llamafactory_merge_qwen2_5_7b_lora.yaml .
llamafactory-cli export llamafactory_merge_qwen2_5_7b_lora.yaml
```

The merged model will be written to:

```text
exports/atomsim-qwen2.5-7b-lora-merged
```

## 5. What This LoRA Should Learn

This LoRA is meant to teach stable diagnostic behavior:

- explain DeepMD `lcurve.out` and `dp test` signals;
- diagnose DP-GEN candidate/failed patterns;
- explain Gaussian FP failures and wrapper gates;
- reason about structure generation and contact-fix data;
- answer strain workflow questions;
- separate RAG knowledge lookup, deterministic parser tools, and LoRA response style.

It is not a replacement for parser tools or RAG retrieval. Keep using deterministic tools for file parsing and RAG for project-specific source lookup.
