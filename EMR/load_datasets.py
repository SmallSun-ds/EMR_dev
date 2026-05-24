"""
Medical dataset loading module

Supports parsing and loading of mainstream medical QA datasets such as MedQA, MedMCQA, PubMedQA.
"""

import json
from EMR.agent_state import MedicalState
from EMR.experience import Experience


def load_MedQA(file_path: str) -> list[MedicalState]:
    """
    Load MedQA dataset (JSON Lines format)

    File format requirements:
        Each line is a JSON object containing question, options, answer, answer_idx fields

    Args:
        file_path: dataset file path

    Returns:
        List of MedicalState objects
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
    Load MedMCQA dataset

    Args:
        file_path: dataset file path

    Returns:
        List of MedicalState objects

    Raises:
        NotImplementedError: This dataset loader is not yet implemented
    """
    raise NotImplementedError(
        "MedMCQA dataset loader is not implemented yet. "
        "Please contribute or use MedQA instead."
    )


def load_PubMedQA(file_path: str) -> list[MedicalState]:
    """
    Load PubMedQA dataset

    Args:
        file_path: dataset file path

    Returns:
        List of MedicalState objects

    Raises:
        NotImplementedError: This dataset loader is not yet implemented
    """
    raise NotImplementedError(
        "PubMedQA dataset loader is not implemented yet. "
        "Please contribute or use MedQA instead."
    )


def load_datasets(dataset_name: str, file_path: str) -> list[MedicalState]:
    """
    General dataset loading entry

    Args:
        dataset_name: dataset name, options: "MedQA", "MedMCQA", "PubMedQA"
        file_path: dataset file path

    Returns:
        List of MedicalState objects

    Raises:
        ValueError: Unsupported dataset name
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
