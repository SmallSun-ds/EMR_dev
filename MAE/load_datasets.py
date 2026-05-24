"""
医学数据集加载模块

支持 MedQA、MedMCQA、PubMedQA 等主流医学问答数据集的解析与加载。
"""

import json
from MAE.agent_state import MedicalState
from MAE.experience import Experience


def load_MedQA(file_path: str) -> list[MedicalState]:
    """
    加载 MedQA 数据集（JSON Lines 格式）

    文件格式要求：
        每行一个 JSON 对象，包含 question、options、answer、answer_idx 字段

    Args:
        file_path: 数据集文件路径

    Returns:
        MedicalState 对象列表
    """
    with open(file_path, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]

    state_list = []
    for item in data:
        state = MedicalState(
            question=item["question"],
            options=item["options"],
            answer=item["answer"],
            answer_idx=item["answer_idx"],
            question_domains=[],
            options_domains={},
            analysis={},
            experience=Experience(),
            pred_answer="",
            summary_analysis="",
        )
        state_list.append(state)
    return state_list


def load_MedMCQA(file_path: str) -> list[MedicalState]:
    """
    加载 MedMCQA 数据集

    Args:
        file_path: 数据集文件路径

    Returns:
        MedicalState 对象列表

    Raises:
        NotImplementedError: 该数据集加载器尚未实现
    """
    raise NotImplementedError(
        "MedMCQA dataset loader is not implemented yet. "
        "Please contribute or use MedQA instead."
    )


def load_PubMedQA(file_path: str) -> list[MedicalState]:
    """
    加载 PubMedQA 数据集

    Args:
        file_path: 数据集文件路径

    Returns:
        MedicalState 对象列表

    Raises:
        NotImplementedError: 该数据集加载器尚未实现
    """
    raise NotImplementedError(
        "PubMedQA dataset loader is not implemented yet. "
        "Please contribute or use MedQA instead."
    )


def load_datasets(dataset_name: str, file_path: str) -> list[MedicalState]:
    """
    通用数据集加载入口

    Args:
        dataset_name: 数据集名称，可选 "MedQA"、"MedMCQA"、"PubMedQA"
        file_path: 数据集文件路径

    Returns:
        MedicalState 对象列表

    Raises:
        ValueError: 不支持的数据集名称
    """
    loaders = {
        "MedQA": load_MedQA,
        "MedMCQA": load_MedMCQA,
        "PubMedQA": load_PubMedQA,
    }

    loader = loaders.get(dataset_name)
    if loader is None:
        raise ValueError(
            f"Unknown dataset name: '{dataset_name}'. "
            f"Supported datasets: {list(loaders.keys())}"
        )

    return loader(file_path)
