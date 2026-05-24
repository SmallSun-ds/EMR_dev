from MAE.agent_state import MedicalState
from MAE.api_backend import APIBackend
from MAE.experience import ExperienceLibrary
import logging
import re
from typing import Dict, List, Any


def format_retrieved_experiences_for_planner(experiences: Dict[str, List[Dict[str, Any]]], exp_type: str, level: str) -> str:
    """
    格式化检索到的经验为字符串（供 Planner 使用）
    
    Args:
        experiences: 检索结果列表
        exp_type: 经验类型 ("golden" 或 "warning")
        level: 经验层次 ("principle", "pattern", "case")
    
    Returns:
        格式化后的经验字符串
    """
    golden_list = experiences.get("golden", [])
    warning_list = experiences.get("warning", [])
    
    lines = []
    
    # Golden 经验
    if golden_list:
        lines.append(f"  【成功经验-{level}】")
        for i, exp in enumerate(golden_list, 1):
            score = exp.get('score', 0.0)
            text = exp.get('text', '')
            lines.append(f"    {i}. {text} (相关度: {score:.3f})")
    
    # Warning 经验
    if warning_list:
        lines.append(f"  【失败教训-{level}】")
        for i, exp in enumerate(warning_list, 1):
            score = exp.get('score', 0.0)
            text = exp.get('text', '')
            lines.append(f"    {i}. {text} (相关度: {score:.3f})")
    
    return "\n".join(lines) if lines else "  暂无相关经验。"


def get_question_domains_prompt_with_exp(question: str, num_domains: int, retrieved_exps: Dict) -> tuple:
    """
    生成获取问题领域的 prompt（带经验检索）
    
    Args:
        question: 医学问题文本
        num_domains: 需要分类的领域数量
        retrieved_exps: 检索到的经验
    
    Returns:
        system_prompt: 系统角色设定
        user_prompt: 用户任务提示
    """
    domain_format = "Medical Field: " + " | ".join([f"Field{i+1}" for i in range(num_domains)])
    
    # 格式化检索到的经验
    principles_str = format_retrieved_experiences_for_planner(retrieved_exps.get("principle", {}), "principle", "原则")
    patterns_str = format_retrieved_experiences_for_planner(retrieved_exps.get("pattern", {}), "pattern", "模式")
    cases_str = format_retrieved_experiences_for_planner(retrieved_exps.get("case", {}), "case", "案例")
    
    system_prompt = """You are a medical expert who specializes in categorizing medical scenarios into specific areas of medicine.
You can leverage accumulated reasoning patterns from past experiences to improve domain assignment and avoid previously observed errors."""
    
    user_prompt = f"""You need to complete the following steps:

1. Carefully read the medical scenario presented in the question:
'''{question}'''

═══════════════════════════════════════════════════════════════

📖 【Retrieved Relevant Experience】

The following experiences are retrieved from the experience library. Please consider them when assigning domains:

【Principles】
{principles_str}

【Patterns】
{patterns_str}

【Cases】
{cases_str}

⚠️ Note: If the above experiences are not relevant to the current question, please ignore them; 
if they are valuable, please incorporate them into your domain assignment.

═══════════════════════════════════════════════════════════════

2. Based on the medical scenario, classify the question into {num_domains} different subfields of medicine.

3. You should output in exactly the same format as:
'''{domain_format}'''

Output only the formatted result, no explanation needed."""

    return system_prompt, user_prompt


def get_options_domains_prompt_with_exp(question: str, options: dict, num_domains: int, retrieved_exps: Dict) -> tuple:
    """
    生成获取选项领域的 prompt（带经验检索）
    
    Args:
        question: 医学问题文本
        options: 选项字典
        num_domains: 每个选项需要分类的领域数量
        retrieved_exps: 检索到的经验
    
    Returns:
        system_prompt: 系统角色设定
        user_prompt: 用户任务提示
    """
    options_str = " | ".join([f"{k}: {v}" for k, v in options.items()])
    domain_format = "Option - Medical Field: " + " | ".join([f"Field{i+1}" for i in range(num_domains)])
    
    # 格式化检索到的经验
    principles_str = format_retrieved_experiences_for_planner(retrieved_exps.get("principle", {}), "principle", "原则")
    patterns_str = format_retrieved_experiences_for_planner(retrieved_exps.get("pattern", {}), "pattern", "模式")
    cases_str = format_retrieved_experiences_for_planner(retrieved_exps.get("case", {}), "case", "案例")
    
    system_prompt = """As a medical expert, you possess the ability to discern the most relevant fields of expertise needed to address a multiple-choice question encapsulating a specific medical context.
You can leverage accumulated reasoning patterns from past experiences to improve domain assignment and avoid previously observed errors."""
    
    user_prompt = f"""You need to complete the following steps:

1. Carefully read the medical scenario presented in the question:
'''{question}'''

═══════════════════════════════════════════════════════════════

📖 【Retrieved Relevant Experience】

The following experiences are retrieved from the experience library. Please consider them when assigning domains:

【Principles】
{principles_str}

【Patterns】
{patterns_str}

【Cases】
{cases_str}

⚠️ Note: If the above experiences are not relevant to the current question, please ignore them; 
if they are valuable, please incorporate them into your domain assignment.

═══════════════════════════════════════════════════════════════

2. The available options are: '''{options_str}'''. Strive to understand the fundamental connections between the question and the options.

3. For each option, categorize it into {num_domains} distinct subfield(s) of medicine that best match its content.

4. You should output in exactly the same format as:
'''{domain_format}'''

For example:
A - Cardiology
B - Neurology
C - Gastroenterology
D - Cardiology

Output only the formatted result, no explanation needed."""

    return system_prompt, user_prompt


def parse_question_domains(response: str, num_domains: int = 3) -> list:
    """
    解析 LLM 返回的问题领域
    
    Args:
        response: LLM 的原始返回
        num_domains: 期望的领域数量
    
    Returns:
        领域列表
    """
    logging.info(f"🔍 [Planner-Parse] Parsing question domains from response:")
    logging.info("-" * 60)
    logging.info(response)
    logging.info("-" * 60)
    
    # 尝试匹配 "Medical Field: xxx | yyy | zzz" 格式
    pattern = r"Medical Field:\s*(.+?)(?:\n|$)"
    match = re.search(pattern, response, re.IGNORECASE)
    
    if match:
        domains_str = match.group(1)
        domains = [d.strip() for d in domains_str.split("|") if d.strip()]
        logging.info(f"✅ [Planner-Parse] Matched 'Medical Field:' pattern, extracted: {domains}")
    else:
        # 尝试直接按 | 分割
        domains = [d.strip() for d in response.split("|") if d.strip()]
        logging.info(f"⚠️ [Planner-Parse] No 'Medical Field:' pattern found, split by '|': {domains}")
    
    # 清理并去重
    domains = [d for d in domains if d]
    
    # 如果数量不够，用默认值补充
    default_domains = ["Internal Medicine", "Surgery", "Pediatrics", "Obstetrics", "Gynecology", "Neurology", "Cardiology"]
    if len(domains) < num_domains:
        logging.info(f"⚠️ [Planner-Parse] Domain count {len(domains)} < required {num_domains}, padding with defaults")
        while len(domains) < num_domains:
            idx = len(domains) % len(default_domains)
            domains.append(default_domains[idx])
    
    # 如果数量太多，截断
    if len(domains) > num_domains:
        logging.info(f"⚠️ [Planner-Parse] Domain count {len(domains)} > required {num_domains}, truncating")
        domains = domains[:num_domains]
    
    logging.info(f"✅ [Planner-Parse] Final parsed domains: {domains}")
    return domains


def parse_options_domains(response: str, options_keys: list) -> dict:
    """
    解析 LLM 返回的选项领域
    
    Args:
        response: LLM 的原始返回
        options_keys: 选项键列表，如 ['A', 'B', 'C', 'D']
    
    Returns:
        选项到领域的字典，如 {'A': ['Cardiology'], 'B': ['Neurology'], ...}
    """
    logging.info(f"🔍 [Planner-Parse] Parsing options domains from response:")
    logging.info("-" * 60)
    logging.info(response)
    logging.info("-" * 60)
    
    result = {}
    
    for key in options_keys:
        # 尝试匹配 "A - xxx" 或 "A: xxx" 或 "A. xxx" 格式
        patterns = [
            (rf"{key}\s*-\s*(.+?)(?:\n|$)", "dash"),
            (rf"{key}\s*:\s*(.+?)(?:\n|$)", "colon"),
            (rf"{key}\s*\.\s*(.+?)(?:\n|$)", "dot"),
        ]
        
        domain = None
        matched_pattern = None
        for pattern, ptype in patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                domain = match.group(1).strip()
                matched_pattern = ptype
                break
        
        # 如果没匹配到，使用默认值
        if not domain:
            domain = "Internal Medicine"
            logging.info(f"⚠️ [Planner-Parse] Option {key}: no pattern matched, using default: {domain}")
        else:
            logging.info(f"✅ [Planner-Parse] Option {key}: matched '{matched_pattern}' pattern, extracted: {domain}")
        
        # 分割多个领域（如果有 | 分隔）
        domains = [d.strip() for d in domain.split("|") if d.strip()]
        if not domains:
            domains = [domain]
        
        result[key] = domains
    
    logging.info(f"✅ [Planner-Parse] Final parsed options domains: {result}")
    return result


def planner_agent(
    state: MedicalState, 
    llm: APIBackend, 
    exp_library: ExperienceLibrary,
    NUM_QD: int = 3, 
    NUM_OD: int = 1,
    top_k: int = 3
) -> MedicalState:
    """
    规划 Agent：分析问题涉及的医疗领域，并为后续科室分析做准备
    支持经验检索增强
    
    Args:
        state: 当前状态，包含 question 和 options
        llm: LLM 后端
        exp_library: 经验库（用于检索增强）
        NUM_QD: 问题需要分类的领域数量
        NUM_OD: 每个选项需要分类的领域数量
        top_k: 检索经验数量
    
    Returns:
        更新后的状态，包含 question_domains, options_domains, analysis
    """
    logging.info(f"📝 Planner Agent")
    
    question = state['question']
    options = state['options']
    
    # 构建检索查询
    query = f"{question}"
    
    # 从经验库检索相关经验（同时检索 golden 和 warning）
    retrieved_principles = exp_library.retrieve_principles(query, k=top_k)
    retrieved_patterns = exp_library.retrieve_patterns(query, k=top_k)
    retrieved_cases = exp_library.retrieve_cases(query, k=top_k)
    
    retrieved_exps = {
        "principle": retrieved_principles,
        "pattern": retrieved_patterns,
        "case": retrieved_cases
    }
    
    logging.info(f"📚 [Planner] Retrieved: {len(retrieved_principles.get('golden', []))} golden + {len(retrieved_principles.get('warning', []))} warning principles, "
                 f"{len(retrieved_patterns.get('golden', []))} golden + {len(retrieved_patterns.get('warning', []))} warning patterns, "
                 f"{len(retrieved_cases.get('golden', []))} golden + {len(retrieved_cases.get('warning', []))} warning cases")
    
    # Step 1: 获取问题领域（带经验）
    system_prompt_q, user_prompt_q = get_question_domains_prompt_with_exp(question, NUM_QD, retrieved_exps)
    
    try:
        logging.info(f"📤 [Planner-Question] LLM Input (Prompt):")
        logging.info("-" * 60)
        logging.info(user_prompt_q)
        logging.info("-" * 60)
        
        response_q = llm.get_response(user_prompt_q)
        
        logging.info(f"📥 [Planner-Question] LLM Output (Raw Response):")
        logging.info("-" * 60)
        logging.info(response_q)
        logging.info("-" * 60)
        
        question_domains = parse_question_domains(response_q, NUM_QD)
        logging.info(f"📋 [Planner-Question] Final domains: {question_domains}")
        
        # 记录 planner 的分析过程
        planner_analysis = f"Question Domain Assignment:\n{response_q}"
        
    except Exception as e:
        logging.warning(f"❌ [Planner-Question] Failed to get question domains: {e}, using defaults")
        question_domains = ['Internal Medicine', 'Surgery', 'Pediatrics'][:NUM_QD]
        planner_analysis = f"Question Domain Assignment failed, using defaults: {question_domains}"
    
    state['question_domains'] = question_domains
    
    # Step 2: 获取选项领域（带经验）
    system_prompt_o, user_prompt_o = get_options_domains_prompt_with_exp(question, options, NUM_OD, retrieved_exps)
    try:
        logging.info(f"📤 [Planner-Options] LLM Input (Prompt):")
        logging.info("-" * 60)
        logging.info(user_prompt_o)
        logging.info("-" * 60)
        
        response_o = llm.get_response(user_prompt_o)
        
        logging.info(f"📥 [Planner-Options] LLM Output (Raw Response):")
        logging.info("-" * 60)
        logging.info(response_o)
        logging.info("-" * 60)
        
        options_keys = list(options.keys())
        options_domains = parse_options_domains(response_o, options_keys)
        logging.info(f"📋 [Planner-Options] Final domains: {options_domains}")
        
        # 补充 planner 的分析过程
        planner_analysis += f"\n\nOptions Domain Assignment:\n{response_o}"
        
    except Exception as e:
        logging.warning(f"❌ [Planner-Options] Failed to get options domains: {e}, using defaults")
        options_domains = {k: ['Internal Medicine'] for k in options.keys()}
        planner_analysis += f"\n\nOptions Domain Assignment failed, using defaults."
    
    state['options_domains'] = options_domains
    state['planner_analysis'] = planner_analysis
    
    # Step 3: 汇总所有需要分析的科室
    all_domains = set(question_domains)
    for val in options_domains.values():
        if isinstance(val, str):
            all_domains.add(val)
        elif isinstance(val, list):
            all_domains.update(val)
    
    # 初始化分析结果
    state['analysis'] = {domain: "" for domain in all_domains}
    
    logging.info(f"state['analysis']: {state['analysis']}")
    
    return state
