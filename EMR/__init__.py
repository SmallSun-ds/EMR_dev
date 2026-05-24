"""
EMR: Medical Multi-Agent system with Experience
Medical QA system based on multi-agent collaboration and experience learning
"""

from EMR.api_backend import APIBackend
from EMR.agent_state import MedicalState
from EMR.load_datasets import load_datasets
from EMR.experience import ExperienceLibrary, Experience

from EMR.agents.planner_agent import planner_agent
from EMR.agents.department_agent import department_agent
from EMR.agents.summary_agent import summary_agent
from EMR.agents.collector import collect_experience, collect_experience_from_trajectory
from EMR.agents.updater import update_exp_library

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
