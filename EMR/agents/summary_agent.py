from EMR.agent_state import MedicalState
from EMR.api_backend import APIBackend
from EMR.experience import Experience, ExperienceLibrary
from typing import Dict, List, Any
import logging
import re


def format_retrieved_experiences_for_summary(experiences: Dict[str, List[Dict[str, Any]]], level: str) -> str:
    """
    Format retrieved experiences as a string (for Summary Agent use)
    
    Args:
        experiences: Retrieval results, containing golden and warning
        level: Experience level name
    
    Returns:
        Formatted experience string
    """
    golden_list = experiences.get("golden", [])
    warning_list = experiences.get("warning", [])
    
    lines = [f"[{level}]"]
    
    # Golden experiences
    if golden_list:
        lines.append("  📗 Golden Experiences (successful experiences - worth learning from):")
        for i, exp in enumerate(golden_list, 1):
            score = exp.get('score', 0.0)
            text = exp.get('text', '')
            lines.append(f"    {i}. {text} (relevance: {score:.3f})")
    
    # Warning experiences
    if warning_list:
        lines.append("  📕 Warning Experiences (failure lessons - need to avoid):")
        for i, exp in enumerate(warning_list, 1):
            score = exp.get('score', 0.0)
            text = exp.get('text', '')
            lines.append(f"    {i}. {text} (relevance: {score:.3f})")
    
    if not golden_list and not warning_list:
        lines.append("  No relevant experiences yet.")
    
    return "\n".join(lines)


def summary_agent(
    state: MedicalState, 
    llm: APIBackend, 
    exp_library: ExperienceLibrary,
    top_k: int = 3
) -> MedicalState:
    """
    Summary Analysis Agent: Synthesize department analyses to reach the final answer
    Supports experience retrieval augmentation
    
    Args:
        state: Current state, containing question, options, department analyses
        llm: LLM backend
        exp_library: Experience library (for retrieval augmentation)
        top_k: Number of experiences to retrieve
    
    Returns:
        Updated state, containing pred_answer and summary_analysis
    """
    logging.info(f"📊 Summary Agent")
    
    question = state['question']
    options = state['options']
    analysis = state['analysis']
    
    # Format department analyses
    analysis_sections = []
    for dept, content in analysis.items():
        analysis_sections.append(f"[{dept} Expert Analysis]\n{content}\n")
    all_analysis = "\n".join(analysis_sections)
    
    # Format options
    options_str = "\n".join([f"{k}. {v}" for k, v in options.items()])
    
    # Build retrieval query: combine agent role description with clinical data
    query = (
        f"As a senior medical comprehensive diagnosis expert synthesizing multi-department opinions, "
        f"make a final judgment on the following medical question: {question}"
    )
    
    # Retrieve relevant experiences from experience library (retrieve both golden and warning partitions simultaneously)
    retrieved_principles = exp_library.retrieve_principles(query, k=top_k)
    retrieved_patterns = exp_library.retrieve_patterns(query, k=top_k)
    retrieved_cases = exp_library.retrieve_cases(query, k=top_k)
    
    # Format retrieval results
    principles_str = format_retrieved_experiences_for_summary(retrieved_principles, "Core Principles")
    patterns_str = format_retrieved_experiences_for_summary(retrieved_patterns, "Reasoning Patterns")
    cases_str = format_retrieved_experiences_for_summary(retrieved_cases, "Related Cases")
    
    logging.info(f"📚 [Summary] Retrieved: "
                 f"{len(retrieved_principles.get('golden', []))} golden + {len(retrieved_principles.get('warning', []))} warning principles, "
                 f"{len(retrieved_patterns.get('golden', []))} golden + {len(retrieved_patterns.get('warning', []))} warning patterns, "
                 f"{len(retrieved_cases.get('golden', []))} golden + {len(retrieved_cases.get('warning', []))} warning cases")
    
    # Build prompt
    prompt = f"""You are a senior medical comprehensive diagnosis expert, skilled at integrating multidisciplinary opinions and making final judgments.
Please make a comprehensive judgment on this medical multiple-choice question based on the following department expert analysis opinions, combined with the retrieved relevant experiences.

════════════════════════════════════════════════════════════════

📋 [Question Information]

[Question]
{question}

[Options]
{options_str}

════════════════════════════════════════════════════════════════

🏥 [Department Expert Analysis Opinions]

{all_analysis}

════════════════════════════════════════════════════════════════

📖 [Retrieved Relevant Experiences]

The following are experiences retrieved from the experience library related to the current problem, including Golden Experiences and Warning Experiences.
Please refer to these experiences when making a comprehensive judgment:

{principles_str}

{patterns_str}

{cases_str}

⚠️ Note:
- Golden Experiences demonstrate correct reasoning paths and verification strategies
- Warning Experiences indicate common error patterns and pitfalls to avoid
- When making a comprehensive judgment, both learn from successful experiences and avoid known errors
- Pay special attention to common errors mentioned in Warning Experiences to avoid repeating mistakes

════════════════════════════════════════════════════════════════

🎯 [Comprehensive Analysis Task]

Please complete the following steps:

1️⃣ **Opinion Review**
   - Summarize the main points of each department expert
   - Identify consensus and disagreement points among departments
   - Evaluate the reliability of each viewpoint based on retrieved experiences

2️⃣ **Key Evidence Analysis**
   - Extract key clinical evidence supporting each option
   - Evaluate the reliability and importance of each evidence
   - Refer to verification strategies in successful experiences

3️⃣ **Comprehensive Judgment**
   - Weigh department opinions, considering their professional relevance
   - Identify possible diagnostic traps or error-prone points (refer to Warning Experiences)
   - Use correct reasoning patterns from Golden Experiences
   - Provide your final judgment

4️⃣ **Final Answer**
   - Clearly state the option you believe is correct (must be one of {list(options.keys())})
   - Briefly explain the core basis for choosing that option
   - Explain how to avoid common errors in similar problems

════════════════════════════════════════════════════════════════

📤 [Output Format]

Please output in the following format:

[Comprehensive Analysis]
(Perform detailed comprehensive analysis here, including opinion review, evidence analysis, and judgment process)

[Final Answer]
(Only output the option letter, e.g.: A)

════════════════════════════════════════════════════════════════
"""
    
    # Call LLM to generate summary analysis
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
        summary_analysis = "Summary analysis failed, unable to draw a definite conclusion."
    
    # Extract final answer (from [Final Answer] section)
    pred_answer = extract_answer(summary_analysis, list(options.keys()))
    
    state['summary_analysis'] = summary_analysis
    state['pred_answer'] = pred_answer
    
    logging.info(f"🎯 Predicted Answer: {pred_answer}")
    
    return state


def extract_answer(summary_analysis: str, valid_options: list) -> str:
    """
    Extract final answer from summary analysis
    
    Args:
        summary_analysis: LLM-generated summary analysis text
        valid_options: Valid option list, e.g. ['A', 'B', 'C', 'D']
    
    Returns:
        Extracted answer option, if extraction fails return the first option as default
    """
    logging.info(f"🔍 [Summary-Parse] Extracting answer from summary analysis...")
    logging.info(f"🔍 [Summary-Parse] Valid options: {valid_options}")
    
    # Try to match [Final Answer] section
    patterns = [
        (r'\[Final Answer\]\s*[:：]?\s*([A-D])', "[Final Answer]"),
        (r'Final Answer[：:]\s*([A-D])', "Final Answer"),
        (r'Answer[：:]\s*([A-D])', "Answer"),
        (r'\b([A-D])\b', "single letter"),  # Try to find standalone letter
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
    
    # If no match found, return the first option as default
    logging.warning(f"❌ [Summary-Parse] Could not extract answer from summary, defaulting to {valid_options[0]}")
    return valid_options[0]
