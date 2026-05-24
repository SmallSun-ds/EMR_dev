"""
MAE: Medical Multi-Agent system with Experience
基于多智能体协作和经验学习的医学问答系统
"""

from MAE.api_backend import APIBackend
from MAE.agent_state import MedicalState
from MAE.load_datasets import load_datasets
from MAE.experience import ExperienceLibrary, Experience

from MAE.agents.planner_agent import planner_agent
from MAE.agents.department_agent import department_agent
from MAE.agents.summary_agent import summary_agent
from MAE.agents.collector import collect_experience, collect_experience_from_trajectory
from MAE.agents.updater import update_exp_library

__version__ = "1.0.0"
__all__ = [
    "APIBackend",
    "MedicalState",
    "load_datasets",
    "ExperienceLibrary",
    "Experience",
    "planner_agent",
    "department_agent",
    "summary_agent",
    "collect_experience",
    "collect_experience_from_trajectory",
    "update_exp_library",
]
