<div align="center">

# 🏥 EMR — Medical Multi-Agent system with Experience Mining and Reuse

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg?logo=python)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.6.7-green.svg)](https://langchain-ai.github.io/langgraph/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**🤖 A Medical Question-Answering System Based on Multi-Agent Collaboration and Experience Learning**

> 💡 Let AI "consult" like a senior doctor — multidisciplinary experts collaborate and reason together, continuously evolving from historical experience!

</div>

---

## ✨ Core Features

| Feature | Description |
|---------|-------------|
| 🧠 **Multi-Agent Collaboration** | Three-tier collaborative architecture: Planner → Department Agents → Summary Agent |
| 📚 **Experience Retrieval Augmentation** | Experience library retrieval based on BGE embedding models, providing Golden / Warning experience hints for each Agent |
| 🏗️ **Hierarchical Experience Storage** | Three-level abstraction: Principle, Pattern, and Case layers |
| 🔄 **Continuous Learning** | Train mode automatically collects reasoning trajectories and updates the experience library, achieving "smarter with use" |
| 🏥 **Multidisciplinary Consultation** | Automatically assigns medical domains and mobilizes multiple "department experts" for parallel analysis |
| ⚡ **LangGraph Powered** | Workflow built on LangGraph, with clear processes and easy extensibility |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     🚀 EMR Workflow                           │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────┐    ┌─────────────────┐    ┌─────────────┐ │
│  │   📋 Input   │───▶│  📝 Planner     │───▶│  🩺 Dept    │ │
│  │  Question   │    │ Domain Assignment│   │  Multi-Dept │ │
│  └─────────────┘    └─────────────────┘    └──────┬──────┘ │
│                                                   │         │
│  ┌─────────────┐    ┌─────────────────┐          │         │
│  │   ✅ Answer  │◀───│  📊 Summary     │◀─────────┘         │
│  │  A / B / C   │    │  Final Decision │                    │
│  └─────────────┘    └─────────────────┘                    │
│                                                             │
│  💡 Each stage supports retrieval of relevant experience    │
│      from the Experience Library                            │
│                                                             │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│              📚 Experience Library Structure                 │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   🟢 Golden Zone (Success)        🔴 Warning Zone (Failure) │
│   ├── 🏛️ Principle (Principle)      ├── 🏛️ Principle        │
│   ├── 🧩 Pattern   (Pattern)        ├── 🧩 Pattern          │
│   └── 📖 Case      (Case)           └── 📖 Case             │
│                                                             │
│   Automatic semantic deduplication (cosine similarity > 0.98)│
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 📁 File Structure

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

## 🚀 Quick Start

### 1️⃣ Environment Setup

```bash
# Create and activate Conda environment
conda env create -f environment.yml
conda activate emr
```

> 💡 Environment includes: Python 3.10, LangGraph, FlagEmbedding, Transformers, Torch, and other core dependencies.

### 2️⃣ Prepare Data and Models

- 📥 **Dataset**: Prepare medical QA datasets such as MedQA (JSON Lines format)
- 🤖 **LLM API**: Obtain API keys for DeepSeek / OpenAI or compatible APIs
- 📚 **Embedding Model**: Download [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) or specify a local path

### 3️⃣ Run the Project

#### 🎓 Train Mode — Train and Build Experience Library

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

#### 🧪 Test Mode — Load Experience Library for Evaluation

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

> 📝 You can also refer to and modify the [`run.sh`](./run.sh) script to run directly!

---

## ⚙️ Parameter Description

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--model_name` | `str` | `deepseek-chat` | Large language model name |
| `--api_key` | `str` | **Required** | LLM API key |
| `--dataset_name` | `str` | **Required** | Dataset name: `MedQA` / `MedMCQA` / `PubMedQA` |
| `--dataset_path` | `str` | **Required** | Dataset file path |
| `--mode` | `str` | `test` | Run mode: `train` (collect experience) or `test` (evaluate only) |
| `--test` | `bool` | `True` | Whether to enable subset test mode |
| `--test_len` | `int` | `3` | Number of samples to process in test mode |
| `--NUM_QD` | `int` | `3` | Number of medical domains assigned per question |
| `--NUM_OD` | `int` | `1` | Number of medical domains assigned per option |
| `--embedding_model` | `str` | **Required** | BGE embedding model path or HuggingFace name |
| `--exp_path` | `str` | `./exp_library.pkl` | Experience library save/load path |
| `--eval_path` | `str` | `None` | **Required for Test mode**, evaluation result save path |

---

## 📊 Supported Datasets

| Dataset | Status | Description |
|---------|--------|-------------|
| **MedQA** | ✅ Supported | USMLE and Chinese medical exam questions |
| MedMCQA | ✅ Supported | Indian medical entrance exam questions |
| PubMedQA | ✅ Supported | QA data based on PubMed abstracts |

> 🙋‍♂️ Contributions of new dataset loaders are welcome!

---

## 🎯 Workflow Details

### 1. 📝 Planner Agent — Intelligent Triage
- Analyzes question and option content
- Assigns relevant medical domains to questions and options (e.g., Cardiology, Neurology)
- 🔍 **Experience Retrieval**: References historical experience to optimize domain assignment

### 2. 🩺 Department Agent — Multidisciplinary Consultation
- Invokes "department experts" for each assigned medical domain
- Each department analyzes option rationality from a professional perspective
- 🔍 **Experience Retrieval**: Simultaneously references Golden success experience and Warning failure lessons

### 3. 📊 Summary Agent — Comprehensive Diagnosis
- Aggregates opinions from all department experts
- Identifies consensus and disagreements, weighing judgments
- Extracts the final answer (A/B/C/D)
- 🔍 **Experience Retrieval**: Avoids known pitfalls and reuses successful patterns

### 4. 🔍 Collector — Experience Mining (Train Mode)
- Compares predicted results with ground truth
- Extracts Principle / Pattern / Case three-level experience from complete reasoning trajectories
- Distinguishes between Golden (success) and Warning (failure)

### 5. 🔄 Updater — Experience Evolution (Train Mode)
- Writes new experience into the Experience Library
- Automatic semantic deduplication to avoid redundancy
- Supports export in JSON format for manual review

---

## 🛠️ Tech Stack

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
