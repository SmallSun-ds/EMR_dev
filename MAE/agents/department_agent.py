from MAE.agent_state import MedicalState
from MAE.api_backend import APIBackend
from MAE.experience import Experience, ExperienceLibrary
from typing import Dict, List, Any
import logging


def format_retrieved_experiences_for_department(experiences: Dict[str, List[Dict[str, Any]]], level: str) -> str:
    """
    格式化检索到的经验为字符串（供 Department Agent 使用）
    
    Args:
        experiences: 检索结果，包含 golden 和 warning
        level: 经验层次名称
    
    Returns:
        格式化后的经验字符串
    """
    golden_list = experiences.get("golden", [])
    warning_list = experiences.get("warning", [])
    
    lines = [f"【{level}】"]
    
    # Golden 经验
    if golden_list:
        lines.append("  📗 Golden Experiences:")
        for i, exp in enumerate(golden_list, 1):
            score = exp.get('score', 0.0)
            text = exp.get('text', '')
            lines.append(f"    {i}. {text} (相关度: {score:.3f})")
    
    # Warning 经验
    if warning_list:
        lines.append("  📕 Warning Experiences:")
        for i, exp in enumerate(warning_list, 1):
            score = exp.get('score', 0.0)
            text = exp.get('text', '')
            lines.append(f"    {i}. {text} (相关度: {score:.3f})")
    
    if not golden_list and not warning_list:
        lines.append("  暂无相关经验。")
    
    return "\n".join(lines)


# 单科室分析 agent
def department_agent_single(
    state: MedicalState, 
    llm: APIBackend, 
    department: str, 
    exp_library: ExperienceLibrary,
    top_k: int = 3
) -> MedicalState:
    """
    单科室分析 Agent，结合经验库进行检索增强
    检索 Golden 和 Warning 两个分区的经验
    
    Args:
        state: 当前状态
        llm: LLM 后端
        department: 科室名称
        exp_library: 经验库
        top_k: 检索经验数量
    """
    logging.info(f"🩺 Department Agent: {department}")

    question = state['question']
    options = state['options']
    
    # 构建检索查询：结合问题和科室
    query = f"{question} [{department}]"
    
    # 从经验库检索相关经验（同时检索 golden 和 warning 分区）
    retrieved_principles = exp_library.retrieve_principles(query, k=top_k)
    retrieved_patterns = exp_library.retrieve_patterns(query, k=top_k)
    retrieved_cases = exp_library.retrieve_cases(query, k=top_k)
    
    # 格式化检索结果
    principles_str = format_retrieved_experiences_for_department(retrieved_principles, "核心原则")
    patterns_str = format_retrieved_experiences_for_department(retrieved_patterns, "推理模式")
    cases_str = format_retrieved_experiences_for_department(retrieved_cases, "相关案例")
    
    logging.info(f"📚 Retrieved for {department}: "
                 f"{len(retrieved_principles.get('golden', []))} golden + {len(retrieved_principles.get('warning', []))} warning principles, "
                 f"{len(retrieved_patterns.get('golden', []))} golden + {len(retrieved_patterns.get('warning', []))} warning patterns, "
                 f"{len(retrieved_cases.get('golden', []))} golden + {len(retrieved_cases.get('warning', []))} warning cases")

    # 精心设计的 prompt
    prompt = f"""你是一名资深的{department}专家，拥有丰富的临床经验和深厚的医学知识。请基于你的专业背景，结合以下检索到的相关经验，对这道医学选择题进行深入分析。

═══════════════════════════════════════════════════════════════

📋 【题目信息】

【问题】
{question}

【选项】
{options}

═══════════════════════════════════════════════════════════════

📖 【检索到的相关经验】

以下是从经验库中检索到的与当前问题相关的经验，包括成功经验(Golden)和失败教训(Warning)。
请认真参考并融入你的分析中：

{principles_str}

{patterns_str}

{cases_str}

⚠️ 注意：
- 成功经验(Golden)展示了正确的推理路径和验证策略
- 失败教训(Warning)提示了常见的错误模式和应避免的陷阱
- 请结合两者，既要借鉴成功经验，也要规避已知的错误

═══════════════════════════════════════════════════════════════

🎯 【分析要求】

请按以下步骤进行分析：

1️⃣ **题目理解**：
   - 提取题干的关键临床信息（症状、体征、检查结果等）
   - 明确问题的核心诉求

2️⃣ **各选项分析**（重点）：
   - 对每个选项，判断其医学合理性
   - 分析该选项与题干信息的匹配程度
   - 指出该选项可能涉及的病理机制或临床场景
   - 参考检索到的经验，识别可能的陷阱或关键鉴别点

3️⃣ **鉴别诊断/鉴别要点**：
   - 分析各选项之间的关键区别
   - 说明在临床实践中如何区分这些可能性
   - 特别关注 Warning 经验中提到的常见错误

4️⃣ **最终判断**：
   - 给出你认为最可能的答案（A/B/C/D）
   - 总结你的判断依据
   - 说明如何避免类似问题的常见错误

═══════════════════════════════════════════════════════════════

请用专业、严谨的医学语言进行分析，既要展现你的专业知识，也要体现临床思维过程。
"""

    # 调用 LLM
    try:
        logging.info(f"📤 [Department-{department}] LLM Input (Prompt):")
        logging.info("-" * 60)
        logging.info(prompt)
        logging.info("-" * 60)
        
        analysis_text = llm.get_response(prompt)
        
        logging.info(f"📥 [Department-{department}] LLM Output (Response):")
        logging.info("-" * 60)
        logging.info(analysis_text)
        logging.info("-" * 60)
        logging.info(f"✅ Generated analysis for {department}")
    except Exception as e:
        logging.error(f"❌ LLM call failed for {department}: {e}")
        analysis_text = f"作为{department}的专家，分析认为该问题需要结合临床表现进行系统性评估。"

    # 写回对应科室分析
    state['analysis'][department] = analysis_text

    return state


# 多科室调度 agent
def department_agent(
    state: MedicalState, 
    llm: APIBackend, 
    exp_library: ExperienceLibrary,
    top_k: int = 3
) -> MedicalState:
    """
    多科室调度 Agent
    
    Args:
        state: 当前状态
        llm: LLM 后端
        exp_library: 经验库（用于检索增强）
        top_k: 检索经验数量
    """
    # 生成各个科室的分析
    for department in state['analysis'].keys():
        state = department_agent_single(
            state=state,
            llm=llm,
            department=department,
            exp_library=exp_library,
            top_k=top_k
        )

    return state
