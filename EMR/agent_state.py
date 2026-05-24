from typing_extensions import TypedDict
from EMR.experience import Experience

class MedicalState(TypedDict):
    # ==================== Input Data ====================
    question: str                           # Query
    options: dict[str, str]                 # Options
    answer: str                             # Answer
    answer_idx: str                         # Answer index (A, B, C, D)

    # ==================== Planner Agent Output ====================
    question_domains: list[str]             # Domains involved in the query
    options_domains: dict[str, list[str]]   # Domains involved in the options, e.g. {'A': ['domain1', 'domain2'], 'B': ['domain1']} 
    planner_analysis: str                   # Planner's analysis and reasoning process

    # ==================== Department Agents Output ====================
    analysis: dict[str, str]                # Analysis from each department, e.g. {'Pediatrics': '...', 'Obstetrics and Gynecology': '...'}
    
    # ==================== Summary Agent Output ====================
    pred_answer: str                        # Agent's predicted answer
    summary_analysis: str                   # Summary agent's summarized analysis
    
    # ==================== Experience Collection ====================
    experience: Experience                  # Experience acquired from the current sample (including golden and warning)
    
    # ==================== Complete Reasoning Trajectory (for experience mining) ====================
    # Trajectory format: the complete process including question, options, planner decisions, department analyses, and summary analysis
    trajectory: dict                        # Complete reasoning trajectory for experience extraction
