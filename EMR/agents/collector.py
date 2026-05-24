from typing import Dict, Any
import json
import re
import logging
from EMR.api_backend import APIBackend


def extract_json_from_text(text: str) -> Dict[str, Any]:
    """
    Extract JSON object from text
    Supports markdown code blocks and plain JSON format
    """
    logging.info(f"🔍 [Collector-Parse] Extracting JSON from text...")
    logging.info("-" * 60)
    logging.info(f"Raw text (first 500 chars): {text[:500]}...")
    logging.info("-" * 60)
    
    # Try to match JSON in markdown code blocks
    patterns = [
        (r'```json\s*(\{.*?\})\s*```', "markdown json"),
        (r'```\s*(\{.*?\})\s*```', "markdown"),
        (r'(\{[\s\S]*?\})', "plain json")
    ]
    
    for pattern, pname in patterns:
        matches = re.findall(pattern, text, re.DOTALL)
        for match in matches:
            try:
                result = json.loads(match)
                logging.info(f"✅ [Collector-Parse] Successfully extracted JSON using pattern: {pname}")
                return result
            except json.JSONDecodeError:
                logging.debug(f"⚠️ [Collector-Parse] Pattern '{pname}' matched but JSON decode failed")
                continue
    
    # If no match found, try to parse entire text directly
    try:
        result = json.loads(text)
        logging.info(f"✅ [Collector-Parse] Successfully parsed entire text as JSON")
        return result
    except json.JSONDecodeError:
        logging.warning(f"❌ [Collector-Parse] Failed to extract JSON from text")
        return None


def validate_multi_experience_result(result: Dict[str, Any]) -> bool:
    """
    Verify whether the multi-experience extraction result format is correct
    
    Expected format:
    {
        "is_correct": bool,
        "principle": "High-level principle",
        "pattern": "Mid-level reasoning pattern", 
        "case": "Low-level specific case"
    }
    """
    logging.info(f"🔍 [Collector-Validate] Validating result: {result}")
    
    if not isinstance(result, dict):
        logging.error(f"❌ [Collector-Validate] Result is not a dict: {type(result)}")
        return False
    
    required_keys = ["is_correct", "principle", "pattern", "case"]
    for key in required_keys:
        if key not in result:
            logging.error(f"❌ [Collector-Validate] Missing required key: {key}")
            return False
    
    if not isinstance(result["is_correct"], bool):
        logging.error(f"❌ [Collector-Validate] is_correct should be bool, got: {type(result['is_correct'])}")
        return False
    
    for key in ["principle", "pattern", "case"]:
        if not isinstance(result[key], str) or len(result[key].strip()) == 0:
            logging.error(f"❌ [Collector-Validate] Invalid {key}: {result.get(key)}")
            return False
    
    logging.info(f"✅ [Collector-Validate] Validation passed")
    return True


def format_trajectory(state: Dict[str, Any]) -> str:
    """
    Format complete multi-agent reasoning trajectory
    
    Args:
        state: State containing complete reasoning trajectory
    
    Returns:
        Formatted trajectory text
    """
    trajectory_lines = []
    
    # 1. Question information
    trajectory_lines.append("=" * 70)
    trajectory_lines.append("📋 [Question Information]")
    trajectory_lines.append("=" * 70)
    trajectory_lines.append(f"Question: {state['question']}")
    trajectory_lines.append(f"Options: {state['options']}")
    trajectory_lines.append(f"Correct Answer: {state['answer_idx']} ({state['answer']})")
    trajectory_lines.append("")
    
    # 2. Planner Agent analysis
    trajectory_lines.append("-" * 70)
    trajectory_lines.append("📝 [Planner Agent Analysis]")
    trajectory_lines.append("-" * 70)
    trajectory_lines.append(f"Question-level domains: {state.get('question_domains', [])}")
    trajectory_lines.append(f"Option-level domains: {state.get('options_domains', {})}")
    if 'planner_analysis' in state and state['planner_analysis']:
        trajectory_lines.append(f"\nPlanner reasoning process:\n{state['planner_analysis']}")
    trajectory_lines.append("")
    
    # 3. Department Agents analysis
    trajectory_lines.append("-" * 70)
    trajectory_lines.append("🩺 [Department Agents Analysis]")
    trajectory_lines.append("-" * 70)
    analysis = state.get('analysis', {})
    for dept, content in analysis.items():
        trajectory_lines.append(f"\n[{dept} Analysis]")
        trajectory_lines.append(content)
    trajectory_lines.append("")
    
    # 4. Summary Agent analysis
    trajectory_lines.append("-" * 70)
    trajectory_lines.append("📊 [Summary Agent Analysis]")
    trajectory_lines.append("-" * 70)
    trajectory_lines.append(state.get('summary_analysis', 'N/A'))
    trajectory_lines.append("")
    
    # 5. Final prediction
    trajectory_lines.append("=" * 70)
    trajectory_lines.append("🎯 [Final Prediction]")
    trajectory_lines.append("=" * 70)
    trajectory_lines.append(f"Predicted Answer: {state.get('pred_answer', 'N/A')}")
    trajectory_lines.append(f"Is Correct: {state.get('pred_answer', '').upper() == state.get('answer_idx', '').upper()}")
    
    return "\n".join(trajectory_lines)


def collect_experience_from_trajectory(
    llm: APIBackend,
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Collect experience from complete multi-agent reasoning trajectory
    
    According to paper Section 3.2 "Experience Mining from Reasoning Trajectories":
    1. Generate complete reasoning trajectory τ = (q, O, D_q, D_o, A, a_sum, ŷ)
    2. Compare final prediction ŷ with ground truth y to determine whether trajectory is successful
    3. Extract Golden Experience (successful experience) or Warning Experience (failure lesson)
    4. Classify experiences into principle, pattern, and case three levels
    
    Args:
        llm: LLM backend
        state: State containing complete reasoning trajectory
    
    Returns:
        Dict containing:
            - is_correct: bool, whether final prediction is correct
            - principle: str, high-level principle experience
            - pattern: str, mid-level pattern experience
            - case: str, low-level case experience
    """
    
    question = state['question']
    options = state['options']
    golden_answer = state['answer']
    golden_answer_idx = state['answer_idx']
    pred_answer = state.get('pred_answer', '')
    
    # Determine whether trajectory is successful
    is_success = pred_answer.upper() == golden_answer_idx.upper()
    
    # Format complete trajectory
    trajectory_text = format_trajectory(state)
    
    # Build experience extraction prompt
    exp_type_str = "Golden Experience (successful experience)" if is_success else "Warning Experience (failure lesson)"
    exp_desc_str = (
        "Extract effective reasoning strategies, diagnostic principles, and validated decision patterns from successful trajectories"
        if is_success else
        "Extract failure causes, misleading clues, and repetitive error patterns to avoid in the future from failed trajectories"
    )
    
    prompt = f"""You are a senior medical education expert, skilled at mining reusable medical experience from multi-agent clinical reasoning trajectories.

════════════════════════════════════════════════════════════════

📋 [Task Description]

Given a complete multi-agent medical reasoning trajectory, you need to:
1. Determine whether the final prediction is correct
2. Analyze the reasoning behavior throughout the multi-agent collaboration process
3. Extract structured, reusable medical experience

════════════════════════════════════════════════════════════════

🎯 [Reasoning Trajectory]

{trajectory_text}

════════════════════════════════════════════════════════════════

📊 [Judgment Criteria]

- Ground Truth: {golden_answer_idx} ({golden_answer})
- Model Prediction: {pred_answer}
- Trajectory Status: {"✅ Success (Successful)" if is_success else "❌ Failure (Failed)"}

════════════════════════════════════════════════════════════════

🔍 [Experience Extraction Requirements]

Please extract the following {exp_type_str} based on the above trajectory:

{exp_desc_str}

Experiences are divided into three abstraction levels:

1️⃣ **Principle (Principle Level)** - High-level diagnostic rules and clinical guidelines
   - Stable, abstract universal rules
   - Not dependent on specific cases, applicable to broad clinical scenarios
   - Reflect core points of medical knowledge
   - Keep within 30-50 words

2️⃣ **Pattern (Pattern Level)** - Reusable reasoning templates and decision structures
   - Describe "how to think" and "how to analyze"
   - Applicable to diagnostic reasoning processes for similar problems
   - Reusable thinking methods or analysis workflows
   - Keep within 30-50 words

3️⃣ **Case (Case Level)** - Specific clinical scenario examples
   - Based on descriptions of specific clinical scenarios
   - {"Describe key elements and correct practices of successful diagnosis" if is_success else "Describe error scenarios to avoid and lessons learned"}
   - Keep within 40-60 words

════════════════════════════════════════════════════════════════

⚠️ [Important Notes]

- Please analyze the complete reasoning trajectory, including the collaboration process of Planner, Department Agents, and Summary Agent
- Focus on consensus and disagreement handling in multi-agent collaboration
- {"Summarize successful collaboration patterns and correct reasoning paths" if is_success else "Identify error links and systemic problems that led to failure"}
- Experiences should be abstract and reusable, do not repeat specific problem content

════════════════════════════════════════════════════════════════

📤 [Output Format]

Please strictly output in the following JSON format (do not add any explanatory text):

```json
{{
  "is_correct": {str(is_success).lower()},
  "principle": "High-level principle experience, 30-50 words",
  "pattern": "Mid-level pattern experience, 30-50 words",
  "case": "Low-level case experience, 40-60 words"
}}
```

════════════════════════════════════════════════════════════════
"""
    
    try:
        logging.info(f"📤 [Collector] LLM Input (Prompt):")
        logging.info("-" * 60)
        logging.info(prompt)
        logging.info("-" * 60)
        
        raw_output = llm.get_response(prompt)
        
        logging.info(f"📥 [Collector] LLM Output (Raw Response):")
        logging.info("-" * 60)
        logging.info(raw_output)
        logging.info("-" * 60)
        
        # Try to extract JSON
        result = extract_json_from_text(raw_output)
        
        if result is None:
            raise ValueError("Unable to extract valid JSON from LLM output")
        
        # Verify result format
        if not validate_multi_experience_result(result):
            raise ValueError(f"Result format validation failed: {result}")
        
        # Clean experience text
        result["principle"] = result["principle"].strip()
        result["pattern"] = result["pattern"].strip()
        result["case"] = result["case"].strip()
        
        logging.info(f"✅ [Collector] Successfully collected experience:")
        logging.info(f"   • is_correct: {result['is_correct']}")
        logging.info(f"   • principle: {result['principle'][:50]}...")
        logging.info(f"   • pattern: {result['pattern'][:50]}...")
        logging.info(f"   • case: {result['case'][:50]}...")
        
        return result
        
    except Exception as e:
        logging.error(f"❌ [Collector] Error during experience collection: {e}")
        logging.info(f"⚠️ [Collector] Falling back to default logic")
        
        # Fallback logic: generate generic experience
        if is_success:
            principle = "Systematic differential diagnosis combined with multidisciplinary expert opinions can improve diagnostic accuracy"
            pattern = "First decompose the problem into different specialty domains, then synthesize specialty opinions to reach a final conclusion"
            case = "Through multi-department collaborative analysis, successfully identified the correct answer after comprehensively considering specialty opinions"
        else:
            principle = "Clinical decisions need to fully consider the correlation of symptoms and signs, avoiding subjective assumptions"
            pattern = "When integrating multi-department opinions, attention should be paid to identifying and resolving disagreements, avoiding over-reliance on a single viewpoint"
            case = "Failed to correctly integrate multi-department opinions, overlooked key differential points leading to judgment error"
        
        logging.info(f"✅ [Collector] Fallback result: is_correct={is_success}")
        return {
            "is_correct": is_success,
            "principle": principle,
            "pattern": pattern,
            "case": case
        }


def collect_experience(
    llm: APIBackend,
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compatible legacy interface experience collection function
    Actually calls collect_experience_from_trajectory
    """
    return collect_experience_from_trajectory(llm, state)
