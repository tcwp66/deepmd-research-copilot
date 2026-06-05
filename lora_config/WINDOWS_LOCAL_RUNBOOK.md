# Windows 本地 LoRA 训练参考手册

这份文档记录你这台电脑当前已经跑通的 AtomSim LoRA 环境。以后不要再用 `python app.py` 或旧的 `G:\LlamaFactory-main\.venv` 路线来启动训练，当前可用路线是：

```text
项目目录:          G:\rag
LLaMA-Factory:     D:\LlamaFactory-main
Python/Conda 环境: D:\lf_py311
GPU:               NVIDIA GeForce RTX 4070 SUPER
PyTorch:           2.5.1+cu121
CUDA:              12.1
bitsandbytes:      0.49.2
```

## 1. 数据在哪里

原始 SFT 数据：

```text
G:\rag\sft_data\atomsim_sft_seed.jsonl
```

已经转换好的 LoRA 数据：

```text
G:\rag\lora_data\atomsim_alpaca_train.json
G:\rag\lora_data\atomsim_alpaca_val.json
G:\rag\lora_data\dataset_info.json
```

当前数据量：

```text
总数: 435
训练集: 391
验证集: 44
```

它们已经复制到：

```text
D:\LlamaFactory-main\data\atomsim_alpaca_train.json
D:\LlamaFactory-main\data\atomsim_alpaca_val.json
```

并且已经注册进：

```text
D:\LlamaFactory-main\data\dataset_info.json
```

数据集名字是：

```text
atomsim_sft_train
atomsim_sft_val
```

## 2. 如果以后要重新转换数据

当你修改或新增了 `G:\rag\sft_data\atomsim_sft_seed.jsonl` 之后，在 PowerShell 里运行：

```powershell
cd G:\rag
python scripts\convert_lora_data.py
```

然后把新生成的数据复制到 LLaMA-Factory：

```powershell
Copy-Item G:\rag\lora_data\atomsim_alpaca_train.json D:\LlamaFactory-main\data\ -Force
Copy-Item G:\rag\lora_data\atomsim_alpaca_val.json D:\LlamaFactory-main\data\ -Force
```

如果 `dataset_info.json` 中已经有 `atomsim_sft_train` 和 `atomsim_sft_val`，一般不用再改。

## 3. 环境检查命令

每次训练前，可以先确认 CUDA、bitsandbytes、LLaMA-Factory 都正常：

```powershell
D:\lf_py311\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda); print(torch.cuda.get_device_name(0))"
D:\lf_py311\python.exe -c "import bitsandbytes as bnb; print('bitsandbytes ok')"
D:\lf_py311\Scripts\llamafactory-cli.exe version
D:\lf_py311\python.exe -m pip check
```

当前已经验证过的结果：

```text
torch 2.5.1+cu121
cuda_available True
cuda_version 12.1
device NVIDIA GeForce RTX 4070 SUPER
bitsandbytes 0.49.2
LLaMA Factory 0.9.6.dev0
No broken requirements found.
```

## 4. 训练配置文件

当前 4070S 使用这个配置：

```text
D:\LlamaFactory-main\llamafactory_qwen2_5_7b_qlora_windows_4070s.yaml
```

源文件在项目里也保留了一份：

```text
G:\rag\lora_config\llamafactory_qwen2_5_7b_qlora_windows_4070s.yaml
```

核心设置：

```yaml
model_name_or_path: D:/models/Qwen2.5-7B-Instruct
dataset: atomsim_sft_train
eval_dataset: atomsim_sft_val
template: qwen
finetuning_type: lora
quantization_bit: 4
quantization_method: bitsandbytes
cutoff_len: 1536
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
lora_rank: 16
fp16: true
bf16: false
```

## 5. 开始训练

在 PowerShell 里运行：

```powershell
$env:HF_HOME="D:\hf_cache"
$env:PYTHONUTF8="1"
cd D:\LlamaFactory-main
D:\lf_py311\Scripts\llamafactory-cli.exe train .\llamafactory_qwen2_5_7b_qlora_windows_4070s.yaml
```

当前配置已经指向本地模型目录 `D:\models\Qwen2.5-7B-Instruct`，正常情况下不会重新下载底座模型。建议仍然把 HuggingFace 缓存放在 `D:\hf_cache`，不要放在 G 盘。

训练输出会保存在：

```text
D:\LlamaFactory-main\saves\atomsim-qwen2.5-7b-qlora-windows-4070s
```

## 5.1 如果你已经下载过 Qwen2.5

当前电脑上已经找到 Ollama 版：

```text
C:\Users\yanami\.ollama\models\manifests\registry.ollama.ai\library\qwen2.5\7b-instruct
```

它对应的是 `qwen2.5:7b-instruct`，主模型 blob 大约 4.68GB。这个可以给 RAG 助手做本地推理，但不能直接作为 LLaMA-Factory 的 LoRA 训练底座。

LoRA 训练需要 HuggingFace/Transformers 格式模型目录，里面通常应该有：

```text
config.json
tokenizer.json
tokenizer_config.json
model-00001-of-00004.safetensors
model-00002-of-00004.safetensors
model-00003-of-00004.safetensors
model-00004-of-00004.safetensors
model.safetensors.index.json
```

现在已经下载并验证过这种本地目录：

```text
D:\models\Qwen2.5-7B-Instruct
```

训练配置里的：

```yaml
model_name_or_path: D:/models/Qwen2.5-7B-Instruct
```

已经改好，可以直接运行训练命令。

## 6. 如果显存不够

4070 SUPER 是 12GB 显存，当前配置是偏保守的 QLoRA。如果仍然 OOM，修改：

```text
D:\LlamaFactory-main\llamafactory_qwen2_5_7b_qlora_windows_4070s.yaml
```

把下面几项调低：

```yaml
cutoff_len: 1024
lora_rank: 8
gradient_accumulation_steps: 16
```

保留：

```yaml
per_device_train_batch_size: 1
quantization_bit: 4
fp16: true
bf16: false
```

## 7. 训练完成后怎么测试

训练完成后可以先问这些问题，看回答是否更贴近你的科研工具助手：

```text
DeepMD lcurve.out 里 rmse_f_val 高于 rmse_f_trn 应该怎么排查？
DP-GEN candidate=0 failed=100% 是模型很好吗？
Gaussian log 没有 Normal termination 时为什么不能进入训练集？
model_devi.out 中 max_devi_f 很高应该优先调整 f_trust_lo 还是检查初始模型？
```

## 8. 常见坑

不要用 Python 3.13 做这套 QLoRA。Windows bitsandbytes 更稳的组合是 Python 3.10/3.11 + CUDA 12.1/12.2。

不要把大模型缓存放在 G 盘。G 盘空间太小，下载 Qwen2.5-7B 很容易中途失败。

不要直接运行：

```powershell
python app.py
```

你的 Streamlit 助手应该用：

```powershell
streamlit run G:\rag\app.py
```

LoRA 训练则用：

```powershell
D:\lf_py311\Scripts\llamafactory-cli.exe train .\llamafactory_qwen2_5_7b_qlora_windows_4070s.yaml
```

## 9. 怎么使用训练好的 LoRA

已经准备了两个推理配置：

```text
G:\rag\lora_config\llamafactory_infer_atomsim_checkpoint100.yaml
G:\rag\lora_config\llamafactory_infer_atomsim_checkpoint147.yaml
D:\LlamaFactory-main\llamafactory_infer_atomsim_checkpoint100.yaml
D:\LlamaFactory-main\llamafactory_infer_atomsim_checkpoint147.yaml
```

优先推荐先用 `checkpoint-100`，因为它的验证集 loss 更低：

```text
checkpoint-100 eval_loss = 0.7101
checkpoint-147 eval_loss = 0.7957
```

命令行聊天：

```powershell
$env:PYTHONUTF8="1"
cd D:\LlamaFactory-main
D:\lf_py311\Scripts\llamafactory-cli.exe chat .\llamafactory_infer_atomsim_checkpoint100.yaml
```

如果想测试最终版本：

```powershell
$env:PYTHONUTF8="1"
cd D:\LlamaFactory-main
D:\lf_py311\Scripts\llamafactory-cli.exe chat .\llamafactory_infer_atomsim_checkpoint147.yaml
```

Web 聊天界面：

```powershell
$env:PYTHONUTF8="1"
cd D:\LlamaFactory-main
D:\lf_py311\Scripts\llamafactory-cli.exe webchat .\llamafactory_infer_atomsim_checkpoint100.yaml
```

OpenAI 风格 API：

```powershell
$env:PYTHONUTF8="1"
cd D:\LlamaFactory-main
D:\lf_py311\Scripts\llamafactory-cli.exe api .\llamafactory_infer_atomsim_checkpoint100.yaml
```

第一次启动会加载 7B 底座和 LoRA adapter，会占用较多显存。使用前建议关闭训练进程和其他占显存程序。

如果遇到：

```text
TypeError: unhashable type: 'set'
```

通常是推理时没有按 4bit 加载，完整模型触发了 CPU/offload 自动切分。当前推理配置已经加入：

```yaml
quantization_bit: 4
quantization_method: bnb
infer_dtype: float16
```

如果遇到：

```text
ImportError: Using `bitsandbytes` 4-bit quantization requires bitsandbytes: `pip install -U bitsandbytes>=0.46.1`
```

在 `D:\lf_py311` 环境升级 bitsandbytes：

```powershell
D:\lf_py311\python.exe -m pip install -U bitsandbytes
```

当前已升级到 `bitsandbytes 0.49.2`，并验证可以加载 LoRA adapter。测试命令如果在非交互环境中出现 `EOFError: EOF when reading a line`，代表程序已经进入 `User:` 输入阶段，只是当前环境不能输入；在 PowerShell 手动运行即可正常聊天。
