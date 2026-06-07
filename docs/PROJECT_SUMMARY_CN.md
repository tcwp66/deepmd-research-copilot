# DeepMD Research Copilot 项目总结

## 1. 项目定位

DeepMD Research Copilot 是一个面向机器学习力场训练工作流的 RAG + Agent 科研助手。

它不是普通的 PDF 聊天机器人，而是围绕 DeepMD、DP-GEN、Gaussian 等材料模拟任务构建的工程化 AI 应用。项目核心目标是帮助用户分析训练日志、检查配置文件、检索领域知识，并给出可追溯的诊断建议。

项目 GitHub 地址：

```text
https://github.com/tcwp66/deepmd-research-copilot
```

## 2. 核心问题

机器学习力场训练中，问题通常分散在多个文件和流程里：

- DeepMD 的 `lcurve.out` 用于判断训练和验证误差是否收敛；
- DP-GEN 的 `model_devi.out` 用于判断 active learning 中的 accurate / candidate / failed 构型；
- Gaussian log 用于判断第一性原理标注是否可靠；
- DeepMD `input.json` 决定 descriptor、cutoff、learning rate、batch size、training steps 等关键参数；
- 实验记录和训练说明中包含大量人工排查经验。

因此，本项目将确定性解析工具、RAG 检索和 Agent 风格配置检查结合起来，形成一个面向真实科研工作流的助手系统。

## 3. 系统架构

```text
用户
  |
  |-- Streamlit 前端
  |-- FastAPI 后端
        |
        |-- 文件解析工具
        |     |-- DeepMD lcurve parser
        |     |-- DP-GEN deviation parser
        |     |-- DP-GEN run log parser
        |     |-- Gaussian log parser
        |     |-- DeepMD input.json checker
        |
        |-- RAG 检索模块
        |     |-- Chroma 向量数据库
        |     |-- BAAI/bge-m3 embedding
        |     |-- DeepMD / DP-GEN / Gaussian 知识片段
        |
        |-- 诊断建议生成
```

## 4. 已实现功能

### 4.1 文档 RAG

项目支持将 PDF、Markdown、TXT、log、out、json 等文件转为 RAG chunks，并使用 Chroma 构建本地知识库。

相关文件：

```text
scripts/ingest_documents.py
scripts/build_index.py
backend/rag_service.py
```

RAG 查询接口：

```text
POST /rag/query
```

特点：

- 支持 top-k 检索；
- 支持按类别过滤，如 DeepMD、DP-GEN、Gaussian；
- 返回 source path、topic、distance，便于回答时引用来源；
- 强调回答必须基于检索来源，减少模型编造。

### 4.2 DeepMD 训练日志分析

支持上传 DeepMD `lcurve.out`。

可解析：

- step；
- learning rate；
- training loss；
- validation loss；
- energy RMSE；
- force RMSE；
- train / validation gap。

相关文件：

```text
tools/deepmd_lcurve_parser.py
tools/diagnostics.py
```

可以判断：

- force RMSE 是否较低；
- loss 是否下降；
- validation 是否明显高于 training；
- 是否可能存在过拟合、数据覆盖不足或学习率问题。

### 4.3 DP-GEN model deviation 分析

支持上传 `model_devi.out`。

可解析：

- `max_devi_f`；
- `min_devi_f`；
- `avg_devi_f`；
- accurate / candidate / failed 分类。

分类逻辑：

```text
max_devi_f <= f_trust_lo              accurate
f_trust_lo < max_devi_f <= f_trust_hi candidate
max_devi_f > f_trust_hi               failed
```

相关文件：

```text
tools/dpgen_deviation_parser.py
tools/diagnostics.py
```

### 4.4 DP-GEN run log 分析

支持上传 `dpgen_run.log`。

可识别：

- candidate / failed 日志信号；
- Gaussian 失败；
- no valid Gaussian data；
- too many unsuccessfully terminated jobs；
- walltime 截断；
- fmax gate 截断。

相关文件：

```text
tools/dpgen_run_log_parser.py
tools/diagnostics.py
```

### 4.5 Gaussian log 分析

支持上传 Gaussian `.log` / `.out` 文件。

可解析：

- `SCF Done`；
- final energy；
- SCF cycles；
- Normal termination；
- Optimization completed；
- Maximum Force；
- RMS Force；
- Maximum Displacement；
- RMS Displacement。

相关文件：

```text
tools/gaussian_parser.py
```

### 4.6 DeepMD input.json 配置检查 Agent

支持上传 DeepMD `input.json`。

可检查：

- descriptor type；
- cutoff `rcut`；
- descriptor network；
- fitting network；
- learning rate；
- decay steps；
- training steps；
- batch size；
- training systems 数量；
- loss prefactor。

相关文件：

```text
tools/deepmd_config_checker.py
backend/api.py
```

接口：

```text
POST /agent/check-config
POST /agent/check-config-file
```

输出：

- risk score；
- low / medium / high 风险等级；
- finding 列表；
- 每个问题的修改建议。

## 5. 工程化实现

### 5.1 FastAPI 后端

核心后端文件：

```text
backend/api.py
backend/rag_service.py
```

主要接口：

```text
GET  /health
POST /rag/query
POST /tools/analyze-log
POST /agent/check-config
POST /agent/check-config-file
```

### 5.2 Streamlit 前端

展示版前端：

```text
copilot_ui.py
```

包含页面：

- RAG；
- Log Tools；
- Config Agent；
- Evaluation。

### 5.3 Docker 部署

相关文件：

```text
Dockerfile
docker-compose.yml
.dockerignore
```

启动：

```powershell
docker compose up --build
```

服务地址：

```text
FastAPI:   http://localhost:8000
Streamlit: http://localhost:8501
```

## 6. RAG 评测

项目构造了 40 个问题，用于评测不同检索策略。

相关文件：

```text
eval/rag_questions.jsonl
eval/rag_eval.py
```

评测模式：

- naive retrieval；
- category filter；
- lexical rerank。

当前评测结果：

| 模式 | hit@1 | hit@3 | hit@5 |
| --- | ---: | ---: | ---: |
| naive retrieval | 0.700 | 0.800 | 0.850 |
| category filter | 0.750 | 0.825 | 0.825 |
| lexical rerank | 0.625 | 0.775 | 0.850 |

结论：

- category filter 能提升 top-1 检索准确率；
- 简单 lexical rerank 不一定有效，因为 DeepMD、DP-GEN、Gaussian 文档中存在大量共享词，如 force、failed、training、candidate；
- 对于真实系统，应该优先利用用户上传文件类型或页面类别约束检索范围。

## 7. LoRA 实验

项目中还进行了 Qwen2.5-7B-Instruct 的 QLoRA 微调实验。

训练数据：

```text
SFT examples: 435
Train split: 391
Validation split: 44
```

训练结果：

```text
checkpoint-100 eval_loss: 0.7101
final checkpoint eval_loss: 0.7957
```

结论：

LoRA 可以让模型学习部分领域术语和回答风格，但由于数据量较小且部分样本较模板化，模型出现了复读和套话问题。因此，本项目最终将 LoRA 定位为实验模块，而不是核心生产能力。

更可靠的设计是：

```text
确定性工具解析数值证据
+ RAG 检索来源材料
+ LLM 组织诊断建议
```

## 8. 项目成果

本项目已经完成：

- DeepMD / DP-GEN / Gaussian 文件解析；
- 自动文件类型检测；
- RAG 知识库检索；
- DeepMD input.json 配置检查；
- FastAPI 后端；
- Streamlit 展示前端；
- Docker 部署文件；
- 40 个问题的 RAG 评测；
- bad case 分析；
- LoRA 微调实验；
- GitHub 项目上传。

## 9. 启动方式

安装依赖：

```powershell
cd G:\rag
pip install -r requirements.txt
```

启动 FastAPI：

```powershell
uvicorn backend.api:app --host 0.0.0.0 --port 8000
```

启动 Streamlit：

```powershell
streamlit run copilot_ui.py
```

访问：

```text
http://localhost:8501
```

API 文档：

```text
http://localhost:8000/docs
```

## 10. 简历表述

可以写成：

> 构建 DeepMD Research Copilot，面向机器学习力场训练的 RAG + Agent 科研助手，支持 DeepMD lcurve、DP-GEN model deviation / run log、Gaussian log 和 DeepMD input.json 的上传解析、指标提取、可视化诊断与风险建议；基于 Chroma 搭建领域 RAG 检索，并使用 FastAPI + Streamlit 完成工程化封装，构造 40 个问题评测 naive retrieval、类别过滤和 rerank 策略效果。

更短版本：

> 基于 FastAPI、Streamlit、Chroma 和本地大模型构建材料模拟科研助手，实现 DeepMD / DP-GEN / Gaussian 训练日志解析、RAG 检索问答、配置风险检查和检索效果评测。

## 11. 面试时应该强调

应该强调：

- 这是材料模拟领域项目，不是普通聊天机器人；
- 工具解析负责数值可靠性；
- RAG 负责来源可追溯；
- Agent 负责工作流路由和配置检查；
- LoRA 是实验模块，暴露了小样本 SFT 的局限；
- 最终系统设计更依赖工具 + RAG，而不是盲目相信微调模型。

不应该夸大：

- 不要说自己发明了 RAG 算法；
- 不要说 LoRA 已经是专家模型；
- 不要说系统能自动解决所有训练问题；
- 不要说配置检查可以替代专家判断。

## 12. 项目价值

这个项目的价值在于把你的材料模拟背景和 AI 工程能力结合起来：

```text
材料模拟领域知识
+ DeepMD / DP-GEN / Gaussian 工作流
+ RAG 检索
+ Agent 工具调用
+ FastAPI / Streamlit 工程化
+ Docker 部署
+ 评测与 bad case 分析
```

相比普通 RAG 聊天机器人，它更有领域差异化，也更容易在简历和面试中讲出真实业务场景。
