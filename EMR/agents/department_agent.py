from EMR.agent_state import MedicalState
from EMR.api_backend import APIBackend
from EMR.experience import Experience, ExperienceLibrary
from typing import Dict, List, Any
import logging


def format_retrieved_experiences_for_department(experiences: Dict[str, List[Dict[str, Any]]], level: str) -> str:
    """
    Format retrieved experiences as a string (for Department Agent use)
    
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
        lines.append("  📗 Golden Experiences:")
        for i, exp in enumerate(golden_list, 1):
            score = exp.get('score', 0.0)
            text = exp.get('text', '')
            lines.append(f"    {i}. {text} (Relevance: {score:.3f})")
    
    # Warning experiences
    if warning_list:
        lines.append("  📕 Warning Experiences:")
        for i, exp in enumerate(warning_list, 1):
            score = exp.get('score', 0.0)
            text = exp.get('text', '')
            lines.append(f"    {i}. {text} (Relevance: {score:.3f})")
    
    if not golden_list and not warning_list:
        lines.append("  No relevant experience available.")
    
    return "\n".join(lines)


# Single department analysis agent
def department_agent_single(
    state: MedicalState, 
    llm: APIBackend, 
    department: str, 
    exp_library: ExperienceLibrary,
    top_k: int = 3
) -> MedicalState:
    """
    Single department analysis Agent, combined with experience library for retrieval enhancement.
    Retrieves experiences from both Golden and Warning partitions.
    
    Args:
        state: Current state
        llm: LLM backend
        department: Department name
        exp_library: Experience library
        top_k: Number of experiences to retrieve
    """
    logging.info(f"🩺 Department Agent: {department}")

    question = state['question']
    options = state['options']
    
    # Build retrieval query: combine agent role description with clinical data
    query = (
        f"As a senior {department} specialist conducting domain-specific clinical analysis, "
        f"evaluate the following medical case: {question}"
    )
    
    # Retrieve relevant experiences from experience library (retrieve both golden and warning partitions)
    retrieved_principles = exp_library.retrieve_principles(query, k=top_k)
    retrieved_patterns = exp_library.retrieve_patterns(query, k=top_k)
    retrieved_cases = exp_library.retrieve_cases(query, k=top_k)
    
    # Format retrieval results
    principles_str = format_retrieved_experiences_for_department(retrieved_principles, "Core Principles")
    patterns_str = format_retrieved_experiences_for_department(retrieved_patterns, "Reasoning Patterns")
    cases_str = format_retrieved_experiences_for_department(retrieved_cases, "Related Cases")
    
    logging.info(f"📚 Retrieved for {department}: "
                 f"{len(retrieved_principles.get('golden', []))} golden + {len(retrieved_principles.get('warning', []))} warning principles, "
                 f"{len(retrieved_patterns.get('golden', []))} golden + {len(retrieved_patterns.get('warning', []))} warning patterns, "
                 f"{len(retrieved_cases.get('golden', []))} golden + {len(retrieved_cases.get('warning', []))} warning cases")

    # Carefully designed prompt
    prompt = f"""You are a senior {department} expert with extensive clinical experience and profound medical knowledge. Based on your professional background, combined with the retrieved relevant experiences below, conduct an in-depth analysis of this multiple-choice medical question.

═══════════════════════════════════════════════════════════════

📋 [Question Information]

[Question]
{question}

[Options]
{options}

═══════════════════════════════════════════════════════════════

📖 [Retrieved Relevant Experience]

The following are experiences retrieved from the experience library related to the current question, including Golden (success) experiences and Warning (failure) experiences.
Please carefully refer to and incorporate them into your analysis:

{principles_str}

{patterns_str}

{cases_str}

⚠️ Note:
- Golden experiences demonstrate correct reasoning paths and validation strategies
- Warning experiences indicate common error patterns and pitfalls to avoid
- Please combine both: learn from successful experiences while avoiding known errors

═══════════════════════════════════════════════════════════════

🎯 [Analysis Requirements]

Please analyze according to the following steps:

1️⃣ **Question Understanding**:
   - Extract key clinical information from the stem (symptoms, signs, examination results, etc.)
   - Clarify the core requirement of the question

2️⃣ **Option Analysis** (Focus):
   - For each option, assess its medical validity
   - Analyze the degree of match between the option and the stem information
   - Identify possible pathological mechanisms or clinical scenarios involved
   - Refer to retrieved experiences to identify possible traps or key differential points

3️⃣ **Differential Diagnosis / Key Differential Points**:
   - Analyze key differences among the options
   - Explain how to differentiate these possibilities in clinical practice
   - Pay special attention to common errors mentioned in Warning experiences

4️⃣ **Final Judgment**:
   - Give the answer you believe is most likely (A/B/C/D)
   - Summarize the basis for your judgment
   - Explain how to avoid common errors in similar questions

═══════════════════════════════════════════════════════════════

Please use professional and rigorous medical language for the analysis, demonstrating both your professional knowledge and clinical thinking process.
"""

    # Call LLM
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
        analysis_text = f"As an expert in {department}, the analysis suggests that this problem requires a systematic evaluation combined with clinical manifestations."

    # Write back corresponding department analysis
    state['analysis'][department] = analysis_text

    return state


# Multi-department scheduling agent
def department_agent(
    state: MedicalState, 
    llm: APIBackend, 
    exp_library: ExperienceLibrary,
    top_k: int = 3
) -> MedicalState:
    """
    Multi-department scheduling Agent
    
    Args:
        state: Current state
        llm: LLM backend
        exp_library: Experience library (for retrieval enhancement)
        top_k: Number of experiences to retrieve
    """
    # Generate analysis for each department
    for department in state['analysis'].keys():
        state = department_agent_single(
            state=state,
            llm=llm,
            department=department,
            exp_library=exp_library,
            top_k=top_k
        )

    return state
