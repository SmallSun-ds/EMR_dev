from typing_extensions import TypedDict
from MAE.experience import Experience

class MedicalState(TypedDict):
    # ==================== 输入数据 ====================
    question: str                           # 查询
    options: dict[str, str]                 # 选项
    answer: str                             # 答案
    answer_idx: str                         # 答案索引(A, B, C, D)

    # ==================== Planner Agent 输出 ====================
    question_domains: list[str]             # 查询涉及到的领域
    options_domains: dict[str, list[str]]   # 选项涉及到的领域, 例如{'A': ['领域1', '领域2'], 'B': ['领域1']} 
    planner_analysis: str                   # Planner的分析推理过程

    # ==================== Department Agents 输出 ====================
    analysis: dict[str, str]                # 各个科室的分析，例如{'儿科': '...', '妇产科': '...'}
    
    # ==================== Summary Agent 输出 ====================
    pred_answer: str                        # agent预测的回答
    summary_analysis: str                   # summary_agent总结的分析
    
    # ==================== 经验收集 ====================
    experience: Experience                  # 当前样本所获取的经验（包含 golden 和 warning）
    
    # ==================== 完整推理轨迹 (用于经验挖掘) ====================
    # 轨迹格式：包含问题、选项、planner决策、各部门分析、总结分析的完整过程
    trajectory: dict                        # 完整的推理轨迹，用于经验提取
