from EMR.agent_state import MedicalState
from EMR.api_backend import APIBackend
from EMR.experience import ExperienceLibrary
import logging
import re
from typing import Dict, List, Any


def format_retrieved_experiences_for_planner(experiences: Dict[str, List[Dict[str, Any]]], exp_type: str, level: str) -> str:
    """
    Format retrieved experiences as a string (for Planner use)
    
    Args:
        experiences: Retrieval result list
        exp_type: Experience type ("golden" or "warning")
        level: Experience level ("principle", "pattern", "case")
    
    Returns:
        Formatted experience string
    """
    golden_list = experiences.get("golden", [])
    warning_list = experiences.get("warning", [])
    
    lines = []
    
    # Golden experiences
    if golden_list:
        lines.append(f"  [Golden Experience - {level}]")
        for i, exp in enumerate(golden_list, 1):
            score = exp.get('score', 0.0)
            text = exp.get('text', '')
            lines.append(f"    {i}. {text} (Relevance: {score:.3f})")
    
    # Warning experiences
    if warning_list:
        lines.append(f"  [Warning Experience - {level}]")
        for i, exp in enumerate(warning_list, 1):
            score = exp.get('score', 0.0)
            text = exp.get('text', '')
            lines.append(f"    {i}. {text} (Relevance: {score:.3f})")
    
    return "\n".join(lines) if lines else "  No relevant experience available."


def get_question_domains_prompt_with_exp(question: str, num_domains: int, retrieved_exps: Dict) -> tuple:
    """
    Generate prompt for obtaining question domains (with experience retrieval)
    
    Args:
        question: Medical question text
        num_domains: Number of domains to classify
        retrieved_exps: Retrieved experiences
    
    Returns:
        system_prompt: System role setting
        user_prompt: User task prompt
    """
    domain_format = "Medical Field: " + " | ".join([f"Field{i+1}" for i in range(num_domains)])
    
    # Format retrieved experiences
    principles_str = format_retrieved_experiences_for_planner(retrieved_exps.get("principle", {}), "principle", "Principle")
    patterns_str = format_retrieved_experiences_for_planner(retrieved_exps.get("pattern", {}), "pattern", "Pattern")
    cases_str = format_retrieved_experiences_for_planner(retrieved_exps.get("case", {}), "case", "Case")
    
    system_prompt = """You are a medical expert who specializes in categorizing medical scenarios into specific areas of medicine.
You can leverage accumulated reasoning patterns from past experiences to improve domain assignment and avoid previously observed errors."""
    
    user_prompt = f"""You need to complete the following steps:

1. Carefully read the medical scenario presented in the question:
'''{question}'''

═══════════════════════════════════════════════════════════════

📖 [Retrieved Relevant Experience]

The following experiences are retrieved from the experience library. Please consider them when assigning domains:

[Principles]
{principles_str}

[Patterns]
{patterns_str}

[Cases]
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
    Generate prompt for obtaining option domains (with experience retrieval)
    
    Args:
        question: Medical question text
        options: Options dictionary
        num_domains: Number of domains to classify for each option
        retrieved_exps: Retrieved experiences
    
    Returns:
        system_prompt: System role setting
        user_prompt: User task prompt
    """
    options_str = " | ".join([f"{k}: {v}" for k, v in options.items()])
    domain_format = "Option - Medical Field: " + " | ".join([f"Field{i+1}" for i in range(num_domains)])
    
    # Format retrieved experiences
    principles_str = format_retrieved_experiences_for_planner(retrieved_exps.get("principle", {}), "principle", "Principle")
    patterns_str = format_retrieved_experiences_for_planner(retrieved_exps.get("pattern", {}), "pattern", "Pattern")
    cases_str = format_retrieved_experiences_for_planner(retrieved_exps.get("case", {}), "case", "Case")
    
    system_prompt = """As a medical expert, you possess the ability to discern the most relevant fields of expertise needed to address a multiple-choice question encapsulating a specific medical context.
You can leverage accumulated reasoning patterns from past experiences to improve domain assignment and avoid previously observed errors."""
    
    user_prompt = f"""You need to complete the following steps:

1. Carefully read the medical scenario presented in the question:
'''{question}'''

═══════════════════════════════════════════════════════════════

📖 [Retrieved Relevant Experience]

The following experiences are retrieved from the experience library. Please consider them when assigning domains:

[Principles]
{principles_str}

[Patterns]
{patterns_str}

[Cases]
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
    Parse question domains from LLM response
    
    Args:
        response: Raw LLM response
        num_domains: Expected number of domains
    
    Returns:
        List of domains
    """
    logging.info(f"🔍 [Planner-Parse] Parsing question domains from response:")
    logging.info("-" * 60)
    logging.info(response)
    logging.info("-" * 60)
    
    # Try to match "Medical Field: xxx | yyy | zzz" format
    pattern = r"Medical Field:\s*(.+?)(?:\n|$)"
    match = re.search(pattern, response, re.IGNORECASE)
    
    if match:
        domains_str = match.group(1)
        domains = [d.strip() for d in domains_str.split("|") if d.strip()]
        logging.info(f"✅ [Planner-Parse] Matched 'Medical Field:' pattern, extracted: {domains}")
    else:
        # Try splitting directly by |
        domains = [d.strip() for d in response.split("|") if d.strip()]
        logging.info(f"⚠️ [Planner-Parse] No 'Medical Field:' pattern found, split by '|': {domains}")
    
    # Clean and deduplicate
    domains = [d for d in domains if d]
    
    # If insufficient, pad with defaults
    default_domains = ["Internal Medicine", "Surgery", "Pediatrics", "Obstetrics", "Gynecology", "Neurology", "Cardiology"]
    if len(domains) < num_domains:
        logging.info(f"⚠️ [Planner-Parse] Domain count {len(domains)} < required {num_domains}, padding with defaults")
        while len(domains) < num_domains:
            idx = len(domains) % len(default_domains)
            domains.append(default_domains[idx])
    
    # If too many, truncate
    if len(domains) > num_domains:
        logging.info(f"⚠️ [Planner-Parse] Domain count {len(domains)} > required {num_domains}, truncating")
        domains = domains[:num_domains]
    
    logging.info(f"✅ [Planner-Parse] Final parsed domains: {domains}")
    return domains


def parse_options_domains(response: str, options_keys: list) -> dict:
    """
    Parse option domains from LLM response
    
    Args:
        response: Raw LLM response
        options_keys: List of option keys, e.g., ['A', 'B', 'C', 'D']
    
    Returns:
        Dictionary mapping options to domains, e.g., {'A': ['Cardiology'], 'B': ['Neurology'], ...}
    """
    logging.info(f"🔍 [Planner-Parse] Parsing options domains from response:")
    logging.info("-" * 60)
    logging.info(response)
    logging.info("-" * 60)
    
    result = {}
    
    for key in options_keys:
        # Try to match "A - xxx" or "A: xxx" or "A. xxx" format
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
        
        # If no match, use default
        if not domain:
            domain = "Internal Medicine"
            logging.info(f"⚠️ [Planner-Parse] Option {key}: no pattern matched, using default: {domain}")
        else:
            logging.info(f"✅ [Planner-Parse] Option {key}: matched '{matched_pattern}' pattern, extracted: {domain}")
        
        # Split multiple domains (if separated by |)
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
    Planner Agent: Analyze medical domains involved in the problem and prepare for subsequent department analysis.
    Supports experience retrieval enhancement.
    
    Args:
        state: Current state, containing question and options
        llm: LLM backend
        exp_library: Experience library (for retrieval enhancement)
        NUM_QD: Number of domains to classify for the question
        NUM_OD: Number of domains to classify for each option
        top_k: Number of experiences to retrieve
    
    Returns:
        Updated state, containing question_domains, options_domains, analysis
    """
    logging.info(f"📝 Planner Agent")
    
    question = state['question']
    options = state['options']
    
    # Build retrieval query: combine agent role description with clinical data
    query = (
        f"As a medical triage expert responsible for assigning clinical domains, "
        f"analyze the following medical question and options to identify relevant domains: {question}"
    )
    
    # Retrieve relevant experiences from experience library (retrieve both golden and warning)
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
    
    # Step 1: Get question domains (with experience)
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
        
        # Record planner's analysis process
        planner_analysis = f"Question Domain Assignment:\n{response_q}"
        
    except Exception as e:
        logging.warning(f"❌ [Planner-Question] Failed to get question domains: {e}, using defaults")
        question_domains = ['Internal Medicine', 'Surgery', 'Pediatrics'][:NUM_QD]
        planner_analysis = f"Question Domain Assignment failed, using defaults: {question_domains}"
    
    state['question_domains'] = question_domains
    
    # Step 2: Get option domains (with experience)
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
        
        # Supplement planner's analysis process
        planner_analysis += f"\n\nOptions Domain Assignment:\n{response_o}"
        
    except Exception as e:
        logging.warning(f"❌ [Planner-Options] Failed to get options domains: {e}, using defaults")
        options_domains = {k: ['Internal Medicine'] for k in options.keys()}
        planner_analysis += f"\n\nOptions Domain Assignment failed, using defaults."
    
    state['options_domains'] = options_domains
    state['planner_analysis'] = planner_analysis
    
    # Step 3: Aggregate all departments to be analyzed
    all_domains = set(question_domains)
    for val in options_domains.values():
        if isinstance(val, str):
            all_domains.add(val)
        elif isinstance(val, list):
            all_domains.update(val)
    
    # Initialize analysis results
    state['analysis'] = {domain: "" for domain in all_domains}
    
    logging.info(f"state['analysis']: {state['analysis']}")
    
    return state
