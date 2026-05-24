<div align="center">

# 🏥 EMR — Medical Multi-Agent system with Experience

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg?logo=python)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.6.7-green.svg)](https://langchain-ai.github.io/langgraph/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**🤖 基于多智能体协作与经验学习的医学问答系统**

> 💡 让 AI 像资深医生一样「会诊」——多学科专家协同推理，并从历史经验中不断进化！

</div>

---

## ✨ 核心特性

| 特性 | 说明 |
|------|------|
| 🧠 **多智能体协作** | Planner → Department Agents → Summary Agent 三层协作架构 |
| 📚 **经验检索增强** | 基于 BGE 嵌入模型的经验库检索，为每个 Agent 提供 Golden / Warning 经验提示 |
| 🏗️ **分层经验存储** | Principle（原则层）、Pattern（模式层）、Case（案例层）三级抽象 |
| 🔄 **持续学习** | Train 模式自动收集推理轨迹并更新经验库，实现「越用越聪明」 |
| 🏥 **多学科会诊** | 自动分配医学领域，调动多个「科室专家」并行分析 |
| ⚡ **LangGraph 驱动** | 基于 LangGraph 构建工作流，流程清晰、易于扩展 |

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                     🚀 EMR 工作流程                           │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────┐    ┌─────────────────┐    ┌─────────────┐ │
│  │   📋 输入    │───▶│  📝 Planner     │───▶│  🩺 Dept    │ │
│  │  Question   │    │  医学领域分配    │    │  多科室分析  │ │
│  └─────────────┘    └─────────────────┘    └──────┬──────┘ │
│                                                   │         │
│  ┌─────────────┐    ┌─────────────────┐          │         │
│  │   ✅ 答案    │◀───│  📊 Summary     │◀─────────┘         │
│  │  A / B / C   │    │  综合判断输出    │                    │
│  └─────────────┘    └─────────────────┘                    │
│                                                             │
│  💡 每个阶段均支持从 Experience Library 检索相关经验           │
│                                                             │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                   📚 经验库结构 (Experience Library)           │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   🟢 Golden Zone (成功经验)        🔴 Warning Zone (失败教训)  │
│   ├── 🏛️ Principle (原则层)         ├── 🏛️ Principle          │
│   ├── 🧩 Pattern   (模式层)         ├── 🧩 Pattern            │
│   └── 📖 Case      (案例层)         └── 📖 Case               │
│                                                             │
│   自动语义去重 (cosine similarity > 0.98)                     │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 📁 文件结构

```
EMR/
├── 📄 README.md                 # Project documentation (this file!)
├── 📄 run.py                    # 🚀 Main program entry point
├── 📄 run.sh                    # 🖥️ Command-line run example script
├── 📄 environment.yml           # 🐍 Conda environment configuration file
│
└── 📂 EMR/                      # 📦 Core source code package
    ├── 📄 __init__.py           # Package entry, exports core classes and functions
    ├── 📄 agent_state.py        # 🗂️ MedicalState state definition (LangGraph TypedDict)
    ├── 📄 api_backend.py        # 🔌 LLM API backend wrapper (supports DeepSeek / OpenAI, etc.)
    ├── 📄 experience.py         # 📚 ExperienceLibrary & Experience core
    ├── 📄 load_datasets.py      # 📥 Dataset loader (MedQA / MedMCQA / PubMedQA)
    ├── 📄 util.py               # 🛠️ Utility functions (evaluation result saving, etc.)
    │
    └── 📂 agents/               # 🤖 Agent modules
        ├── 📄 planner_agent.py      # 📝 Planner Agent: Medical domain assignment
        ├── 📄 department_agent.py   # 🩺 Department Agent: Multidisciplinary parallel analysis
        ├── 📄 summary_agent.py      # 📊 Summary Agent: Comprehensive judgment and answer extraction
        ├── 📄 collector.py          # 🔍 Experience Collector: Mining experience from reasoning trajectories
        └── 📄 updater.py            # 🔄 Experience Updater: Hierarchical experience library updates
```

---

## 🚀 快速开始

### 1️⃣ 环境配置

```bash
# Create and activate Conda environment
conda env create -f environment.yml
conda activate emr
```

> 💡 环境包含：Python 3.10、LangGraph、FlagEmbedding、Transformers、Torch 等核心依赖。

### 2️⃣ 准备数据与模型

- 📥 **数据集**：准备 MedQA 等医学问答数据集（JSON Lines 格式）
- 🤖 **LLM API**：获取 DeepSeek / OpenAI 等兼容 API 的密钥
- 📚 **Embedding 模型**：下载 [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) 或指定本地路径

### 3️⃣ 运行项目

#### 🎓 Train 模式 — 训练并构建经验库

```bash
python run.py \
  --model_name deepseek-chat \
  --api_key "sk-your-api-key" \
  --dataset_name MedQA \
  --dataset_path ./data/MedQA/US/4_options/phrases_no_exclude_test.jsonl \
  --embedding_model BAAI/bge-m3 \
  --exp_path ./exp_data/exp_library.pkl \
  --test True \
  --test_len 100 \
  --NUM_QD 3 \
  --NUM_OD 2 \
  --mode train
```

#### 🧪 Test 模式 — 加载经验库进行评估

```bash
python run.py \
  --model_name deepseek-chat \
  --api_key "sk-your-api-key" \
  --dataset_name MedQA \
  --dataset_path ./data/MedQA/Mainland/4_options/phrases_no_exclude_test.jsonl \
  --embedding_model BAAI/bge-m3 \
  --exp_path ./exp_data/exp_library.pkl \
  --eval_path ./result_data/eval_result.json \
  --test True \
  --test_len 100 \
  --NUM_QD 3 \
  --NUM_OD 2 \
  --mode test
```

> 📝 也可以直接参考并修改 [`run.sh`](./run.sh) 脚本运行！

---

## ⚙️ 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--model_name` | `str` | `deepseek-chat` | 大语言模型名称 |
| `--api_key` | `str` | **必填** | LLM API 密钥 |
| `--dataset_name` | `str` | **必填** | 数据集名称：`MedQA` / `MedMCQA` / `PubMedQA` |
| `--dataset_path` | `str` | **必填** | 数据集文件路径 |
| `--mode` | `str` | `test` | 运行模式：`train`（收集经验）或 `test`（仅评估） |
| `--test` | `bool` | `True` | 是否启用子集测试模式 |
| `--test_len` | `int` | `3` | 测试模式下处理的样本数 |
| `--NUM_QD` | `int` | `3` | 每道问题分配的医学领域数量 |
| `--NUM_OD` | `int` | `1` | 每个选项分配的医学领域数量 |
| `--embedding_model` | `str` | **必填** | BGE 嵌入模型路径或 HuggingFace 名称 |
| `--exp_path` | `str` | `./exp_library.pkl` | 经验库保存/加载路径 |
| `--eval_path` | `str` | `None` | **Test 模式必填**，评估结果保存路径 |

---

## 📊 支持的数据集

| 数据集 | 状态 | 说明 |
|--------|------|------|
| **MedQA** | ✅ 已支持 | 美国医师执照考试（USMLE）及中国医学考试题目 |
| MedMCQA | ✅ 已支持 | 印度医学入学考试题目 |
| PubMedQA | ✅ 已支持 | 基于 PubMed 摘要的问答数据 |

> 🙋‍♂️ 欢迎贡献新的数据集加载器！

---

## 🎯 工作流程详解

### 1. 📝 Planner Agent — 智能分诊
- 分析题目与选项内容
- 为问题和选项分配相关医学领域（如 Cardiology、Neurology）
- 🔍 **经验检索**：参考历史经验优化领域分配

### 2. 🩺 Department Agent — 多学科会诊
- 为每个分配的医学领域调用「科室专家」
- 各科室基于专业视角分析选项合理性
- 🔍 **经验检索**：同时参考 Golden 成功经验与 Warning 失败教训

### 3. 📊 Summary Agent — 综合诊断
- 汇总所有科室专家意见
- 识别共识与分歧，权衡判断
- 提取最终答案（A/B/C/D）
- 🔍 **经验检索**：规避已知陷阱，复用成功模式

### 4. 🔍 Collector — 经验挖掘（Train 模式）
- 对比预测结果与真实答案
- 从完整推理轨迹中提取 Principle / Pattern / Case 三层经验
- 区分 Golden（成功）与 Warning（失败）

### 5. 🔄 Updater — 经验进化（Train 模式）
- 将新经验写入 Experience Library
- 自动语义去重，避免冗余
- 支持导出 JSON 格式便于人工审阅

---

## 🛠️ 技术栈

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" />
  <img src="https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white" />
</p>

---

<div align="center">

</div>
