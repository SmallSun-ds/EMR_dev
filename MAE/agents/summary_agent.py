from MAE.agent_state import MedicalState
from MAE.api_backend import APIBackend
from MAE.experience import Experience, ExperienceLibrary
from typing import Dict, List, Any
import logging
import re


def format_retrieved_experiences_for_summary(experiences: Dict[str, List[Dict[str, Any]]], level: str) -> str:
    """
    格式化检索到的经验为字符串（供 Summary Agent 使用）
    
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
        lines.append("  📗 Golden Experiences (成功经验 - 值得借鉴):")
        for i, exp in enumerate(golden_list, 1):
            score = exp.get('score', 0.0)
            text = exp.get('text', '')
            lines.append(f"    {i}. {text} (相关度: {score:.3f})")
    
    # Warning 经验
    if warning_list:
        lines.append("  📕 Warning Experiences (失败教训 - 需要避免):")
        for i, exp in enumerate(warning_list, 1):
            score = exp.get('score', 0.0)
            text = exp.get('text', '')
            lines.append(f"    {i}. {text} (相关度: {score:.3f})")
    
    if not golden_list and not warning_list:
        lines.append("  暂无相关经验。")
    
    return "\n".join(lines)


def summary_agent(
    state: MedicalState, 
    llm: APIBackend, 
    exp_library: ExperienceLibrary,
    top_k: int = 3
) -> MedicalState:
    """
    汇总分析 Agent：综合各科室分析，得出最终答案
    支持经验检索增强
    
    Args:
        state: 当前状态，包含 question, options, 各科室 analysis
        llm: LLM 后端
        exp_library: 经验库（用于检索增强）
        top_k: 检索经验数量
    
    Returns:
        更新后的状态，包含 pred_answer 和 summary_analysis
    """
    logging.info(f"📊 Summary Agent")
    
    question = state['question']
    options = state['options']
    analysis = state['analysis']
    
    # 格式化各科室分析
    analysis_sections = []
    for dept, content in analysis.items():
        analysis_sections.append(f"【{dept}专家分析】\n{content}\n")
    all_analysis = "\n".join(analysis_sections)
    
    # 格式化选项
    options_str = "\n".join([f"{k}. {v}" for k, v in options.items()])
    
    # 构建检索查询
    query = f"{question}"
    
    # 从经验库检索相关经验（同时检索 golden 和 warning 分区）
    retrieved_principles = exp_library.retrieve_principles(query, k=top_k)
    retrieved_patterns = exp_library.retrieve_patterns(query, k=top_k)
    retrieved_cases = exp_library.retrieve_cases(query, k=top_k)
    
    # 格式化检索结果
    principles_str = format_retrieved_experiences_for_summary(retrieved_principles, "核心原则")
    patterns_str = format_retrieved_experiences_for_summary(retrieved_patterns, "推理模式")
    cases_str = format_retrieved_experiences_for_summary(retrieved_cases, "相关案例")
    
    logging.info(f"📚 [Summary] Retrieved: "
                 f"{len(retrieved_principles.get('golden', []))} golden + {len(retrieved_principles.get('warning', []))} warning principles, "
                 f"{len(retrieved_patterns.get('golden', []))} golden + {len(retrieved_patterns.get('warning', []))} warning patterns, "
                 f"{len(retrieved_cases.get('golden', []))} golden + {len(retrieved_cases.get('warning', []))} warning cases")
    
    # 构建 prompt
    prompt = f"""你是一名资深的医学综合诊断专家，擅长整合多学科意见并做出最终判断。
请基于以下各科室专家的分析意见，结合检索到的相关经验，对这道医学选择题进行综合判断。

════════════════════════════════════════════════════════════════

📋 【题目信息】

【问题】
{question}

【选项】
{options_str}

════════════════════════════════════════════════════════════════

🏥 【各科室专家分析意见】

{all_analysis}

════════════════════════════════════════════════════════════════

📖 【检索到的相关经验】

以下是从经验库中检索到的与当前问题相关的经验，包括成功经验(Golden)和失败教训(Warning)。
请在综合判断时参考这些经验：

{principles_str}

{patterns_str}

{cases_str}

⚠️ 注意：
- 成功经验(Golden)展示了正确的推理路径和验证策略
- 失败教训(Warning)提示了常见的错误模式和应避免的陷阱
- 在综合判断时，既要借鉴成功经验，也要规避已知的错误
- 特别关注 Warning 经验中提到的常见错误，避免重蹈覆辙

════════════════════════════════════════════════════════════════

🎯 【综合分析任务】

请完成以下步骤：

1️⃣ **意见梳理**
   - 总结各科室专家的主要观点
   - 找出各科室之间的共识和分歧点
   - 结合检索到的经验，评估各观点的可靠性

2️⃣ **关键证据分析**
   - 提取支持各选项的关键临床证据
   - 评估各证据的可靠性和重要性
   - 参考成功经验中的验证策略

3️⃣ **综合判断**
   - 权衡各科室意见，考虑其专业相关性
   - 识别可能的诊断陷阱或易错点（参考 Warning 经验）
   - 使用 Golden 经验中的正确推理模式
   - 给出你的最终判断

4️⃣ **最终答案**
   - 明确指出你认为正确的选项（必须是 {list(options.keys())} 中的一个）
   - 简要说明选择该选项的核心依据
   - 说明如何避免类似问题的常见错误

════════════════════════════════════════════════════════════════

📤 【输出格式】

请按以下格式输出：

【综合分析】
（在此进行详细的综合分析，包括意见梳理、证据分析和判断过程）

【最终答案】
（只输出选项字母，如：A）

════════════════════════════════════════════════════════════════
"""
    
    # 调用 LLM 生成汇总分析
    try:
        logging.info(f"📤 [Summary] LLM Input (Prompt):")
        logging.info("-" * 60)
        logging.info(prompt)
        logging.info("-" * 60)
        
        summary_analysis = llm.get_response(prompt)
        
        logging.info(f"📥 [Summary] LLM Output (Response):")
        logging.info("-" * 60)
        logging.info(summary_analysis)
        logging.info("-" * 60)
        logging.info("✅ Generated summary analysis")
    except Exception as e:
        logging.error(f"❌ LLM call failed in summary agent: {e}")
        summary_analysis = "综合分析失败，无法得出明确结论。"
    
    # 提取最终答案（从 【最终答案】 部分）
    pred_answer = extract_answer(summary_analysis, list(options.keys()))
    
    state['summary_analysis'] = summary_analysis
    state['pred_answer'] = pred_answer
    
    logging.info(f"🎯 Predicted Answer: {pred_answer}")
    
    return state


def extract_answer(summary_analysis: str, valid_options: list) -> str:
    """
    从汇总分析中提取最终答案
    
    Args:
        summary_analysis: LLM 生成的汇总分析文本
        valid_options: 有效的选项列表，如 ['A', 'B', 'C', 'D']
    
    Returns:
        提取的答案选项，如果提取失败则返回第一个选项作为默认
    """
    logging.info(f"🔍 [Summary-Parse] Extracting answer from summary analysis...")
    logging.info(f"🔍 [Summary-Parse] Valid options: {valid_options}")
    
    # 尝试匹配 【最终答案】 部分
    patterns = [
        (r'【最终答案】\s*[:：]?\s*([A-D])', "【最终答案】"),
        (r'最终答案[：:]\s*([A-D])', "最终答案"),
        (r'答案[：:]\s*([A-D])', "答案"),
        (r'\b([A-D])\b', "single letter"),  # 尝试找单独的字母
    ]
    
    for pattern, pname in patterns:
        match = re.search(pattern, summary_analysis, re.IGNORECASE)
        if match:
            answer = match.group(1).upper()
            if answer in valid_options:
                logging.info(f"✅ [Summary-Parse] Matched pattern '{pname}', extracted answer: {answer}")
                return answer
            else:
                logging.warning(f"⚠️ [Summary-Parse] Matched pattern '{pname}' but answer '{answer}' not in valid options")
    
    # 如果都没匹配到，返回第一个选项作为默认
    logging.warning(f"❌ [Summary-Parse] Could not extract answer from summary, defaulting to {valid_options[0]}")
    return valid_options[0]
