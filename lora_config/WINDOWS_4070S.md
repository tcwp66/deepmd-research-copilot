# Windows Native LoRA Training on RTX 4070 Super

This guide is for training the AtomSim LoRA directly on Windows with an RTX 4070 Super.

## 1. Prepare Data

In PowerShell:

```powershell
cd G:\rag
python scripts\convert_lora_data.py
```

You should have:

```text
G:\rag\lora_data\atomsim_alpaca_train.json
G:\rag\lora_data\atomsim_alpaca_val.json
G:\rag\lora_data\dataset_info.json
G:\rag\lora_config\llamafactory_qwen2_5_7b_qlora_windows_4070s.yaml
```

## 2. Create a Training Environment

Use a fresh virtual environment. Python 3.10 or 3.11 is recommended.

```powershell
cd G:\
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd G:\LLaMA-Factory
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
```

Install PyTorch with CUDA from the official PyTorch selector. Example:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

If this command changes on the PyTorch website, use the current Windows + Pip + CUDA command from:

```text
https://pytorch.org/get-started/locally/
```

Install LLaMA-Factory:

```powershell
pip install -e ".[torch,metrics]"
```

For Windows QLoRA, install the Windows bitsandbytes wheel recommended by LLaMA-Factory:

```powershell
pip install https://github.com/jllllll/bitsandbytes-windows-webui/releases/download/wheels/bitsandbytes-0.41.2.post2-py3-none-win_amd64.whl
```

## 3. Check CUDA

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Expected result:

```text
True
NVIDIA GeForce RTX 4070 SUPER
```

## 4. Copy AtomSim Data

From inside `G:\LLaMA-Factory`:

```powershell
Copy-Item G:\rag\lora_data\atomsim_alpaca_train.json .\data\
Copy-Item G:\rag\lora_data\atomsim_alpaca_val.json .\data\
Copy-Item G:\rag\lora_data\dataset_info.json .\data\dataset_info.json
Copy-Item G:\rag\lora_config\llamafactory_qwen2_5_7b_qlora_windows_4070s.yaml .
```

If `.\data\dataset_info.json` already contains other datasets, merge the two AtomSim entries instead of replacing the file.

## 5. Train

```powershell
llamafactory-cli train .\llamafactory_qwen2_5_7b_qlora_windows_4070s.yaml
```

The adapter will be saved to:

```text
G:\LLaMA-Factory\saves\atomsim-qwen2.5-7b-qlora-windows-4070s
```

## 6. If VRAM Is Not Enough

Edit `llamafactory_qwen2_5_7b_qlora_windows_4070s.yaml`:

```yaml
cutoff_len: 1024
lora_rank: 8
gradient_accumulation_steps: 16
```

Keep:

```yaml
per_device_train_batch_size: 1
quantization_bit: 4
fp16: true
bf16: false
```

## 7. Quick Sanity Test After Training

Use LLaMA-Factory chat or export the adapter. Good first test questions:

```text
DeepMD lcurve.out 中 rmse_f_val 高于 rmse_f_trn 应该怎么排查？
DP-GEN candidate=0 failed=100% 是模型很好吗？
Gaussian log 没有 Normal termination 时为什么不能进入训练集？
```

The LoRA should improve diagnostic style and workflow reasoning. It does not replace deterministic parsers or RAG retrieval.
