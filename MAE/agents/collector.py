from typing import Dict, Any
import json
import re
import logging
from MAE.api_backend import APIBackend


def extract_json_from_text(text: str) -> Dict[str, Any]:
    """
    从文本中提取 JSON 对象
    支持 markdown 代码块和普通 JSON 格式
    """
    logging.info(f"🔍 [Collector-Parse] Extracting JSON from text...")
    logging.info("-" * 60)
    logging.info(f"Raw text (first 500 chars): {text[:500]}...")
    logging.info("-" * 60)
    
    # 尝试匹配 markdown 代码块中的 JSON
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
    
    # 如果都没匹配到，尝试直接解析整个文本
    try:
        result = json.loads(text)
        logging.info(f"✅ [Collector-Parse] Successfully parsed entire text as JSON")
        return result
    except json.JSONDecodeError:
        logging.warning(f"❌ [Collector-Parse] Failed to extract JSON from text")
        return None


def validate_multi_experience_result(result: Dict[str, Any]) -> bool:
    """
    验证多经验提取结果格式是否正确
    
    期望格式：
    {
        "is_correct": bool,
        "principle": "高层次原则",
        "pattern": "中层推理模式", 
        "case": "底层具体案例"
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
    格式化完整的多智能体推理轨迹
    
    Args:
        state: 包含完整推理轨迹的状态
    
    Returns:
        格式化后的轨迹文本
    """
    trajectory_lines = []
    
    # 1. 题目信息
    trajectory_lines.append("=" * 70)
    trajectory_lines.append("📋 【题目信息】")
    trajectory_lines.append("=" * 70)
    trajectory_lines.append(f"问题: {state['question']}")
    trajectory_lines.append(f"选项: {state['options']}")
    trajectory_lines.append(f"正确答案: {state['answer_idx']} ({state['answer']})")
    trajectory_lines.append("")
    
    # 2. Planner Agent 分析
    trajectory_lines.append("-" * 70)
    trajectory_lines.append("📝 【Planner Agent 分析】")
    trajectory_lines.append("-" * 70)
    trajectory_lines.append(f"问题级领域: {state.get('question_domains', [])}")
    trajectory_lines.append(f"选项级领域: {state.get('options_domains', {})}")
    if 'planner_analysis' in state and state['planner_analysis']:
        trajectory_lines.append(f"\nPlanner 推理过程:\n{state['planner_analysis']}")
    trajectory_lines.append("")
    
    # 3. Department Agents 分析
    trajectory_lines.append("-" * 70)
    trajectory_lines.append("🩺 【Department Agents 分析】")
    trajectory_lines.append("-" * 70)
    analysis = state.get('analysis', {})
    for dept, content in analysis.items():
        trajectory_lines.append(f"\n【{dept}分析】")
        trajectory_lines.append(content)
    trajectory_lines.append("")
    
    # 4. Summary Agent 分析
    trajectory_lines.append("-" * 70)
    trajectory_lines.append("📊 【Summary Agent 分析】")
    trajectory_lines.append("-" * 70)
    trajectory_lines.append(state.get('summary_analysis', 'N/A'))
    trajectory_lines.append("")
    
    # 5. 最终预测
    trajectory_lines.append("=" * 70)
    trajectory_lines.append("🎯 【最终预测】")
    trajectory_lines.append("=" * 70)
    trajectory_lines.append(f"预测答案: {state.get('pred_answer', 'N/A')}")
    trajectory_lines.append(f"是否正确: {state.get('pred_answer', '').upper() == state.get('answer_idx', '').upper()}")
    
    return "\n".join(trajectory_lines)


def collect_experience_from_trajectory(
    llm: APIBackend,
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """
    从完整的多智能体推理轨迹中收集经验
    
    根据论文 Section 3.2 "Experience Mining from Reasoning Trajectories":
    1. 生成完整的推理轨迹 τ = (q, O, D_q, D_o, A, a_sum, ŷ)
    2. 对比最终预测 ŷ 与真实标签 y，判断轨迹是否成功
    3. 提取 Golden Experience（成功经验）或 Warning Experience（失败教训）
    4. 将经验分类为 principle、pattern、case 三个层次
    
    Args:
        llm: LLM 后端
        state: 包含完整推理轨迹的状态
    
    Returns:
        Dict 包含:
            - is_correct: bool, 最终预测是否正确
            - principle: str, 高层次原则经验
            - pattern: str, 中层模式经验
            - case: str, 底层案例经验
    """
    
    question = state['question']
    options = state['options']
    golden_answer = state['answer']
    golden_answer_idx = state['answer_idx']
    pred_answer = state.get('pred_answer', '')
    
    # 判断轨迹是否成功
    is_success = pred_answer.upper() == golden_answer_idx.upper()
    
    # 格式化完整轨迹
    trajectory_text = format_trajectory(state)
    
    # 构建经验提取 prompt
    exp_type_str = "Golden Experience (成功经验)" if is_success else "Warning Experience (失败教训)"
    exp_desc_str = (
        "从成功的轨迹中提取有效的推理策略、诊断原则和经过验证的决策模式"
        if is_success else
        "从失败的轨迹中提取失败原因、误导性线索以及未来应避免的重复性错误模式"
    )
    
    prompt = f"""你是一名资深的医学教育专家，擅长从多智能体临床推理轨迹中挖掘可复用的医学经验。

════════════════════════════════════════════════════════════════

📋 【任务描述】

给定一个完整的多智能体医学推理轨迹，你需要：
1. 判断最终预测是否正确
2. 分析整个多智能体协作过程中的推理行为
3. 提取结构化的、可复用的医学经验

════════════════════════════════════════════════════════════════

🎯 【推理轨迹】

{trajectory_text}

════════════════════════════════════════════════════════════════

📊 【判断标准】

- 真实答案: {golden_answer_idx} ({golden_answer})
- 模型预测: {pred_answer}
- 轨迹状态: {"✅ 成功 (Successful)" if is_success else "❌ 失败 (Failed)"}

════════════════════════════════════════════════════════════════

🔍 【经验提取要求】

请基于上述轨迹提取以下 {exp_type_str}：

{exp_desc_str}

经验分为三个抽象层次：

1️⃣ **Principle (原则层)** - 高层次诊断规则和临床指南
   - 稳定、抽象的通用规则
   - 不依赖于具体病例，适用于广泛的临床场景
   - 体现医学知识的核心要点
   - 控制在 30-50 字以内

2️⃣ **Pattern (模式层)** - 可复用的推理模板和决策结构
   - 描述"如何思考"和"如何分析"
   - 适用于同类型问题的诊断推理过程
   - 可复用的思维方法或分析流程
   - 控制在 30-50 字以内

3️⃣ **Case (案例层)** - 具体的临床情境示例
   - 基于具体临床场景的描述
   - {"说明成功诊断的关键要素和正确做法" if is_success else "描述需要避免的错误场景和教训"}
   - 控制在 40-60 字以内

════════════════════════════════════════════════════════════════

⚠️ 【重要提示】

- 请分析完整的推理轨迹，包括 Planner、Department Agents 和 Summary Agent 的协作过程
- 关注多智能体协作中的共识和分歧处理
- {"总结成功的协作模式和正确的推理路径" if is_success else "识别导致失败的错误环节和系统性问题"}
- 经验应该是抽象且可复用的，不要复述具体题目内容

════════════════════════════════════════════════════════════════

📤 【输出格式】

请严格按以下 JSON 格式输出（不要添加任何解释文字）：

```json
{{
  "is_correct": {str(is_success).lower()},
  "principle": "高层次原则经验，30-50字",
  "pattern": "中层模式经验，30-50字",
  "case": "底层案例经验，40-60字"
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
        
        # 尝试提取 JSON
        result = extract_json_from_text(raw_output)
        
        if result is None:
            raise ValueError("无法从 LLM 输出中提取有效 JSON")
        
        # 验证结果格式
        if not validate_multi_experience_result(result):
            raise ValueError(f"结果格式验证失败: {result}")
        
        # 清理经验文本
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
        
        # 兜底逻辑：生成通用经验
        if is_success:
            principle = "系统性鉴别诊断结合多学科专家意见可提高诊断准确性"
            pattern = "先分解问题至不同专科领域，再综合各专科意见得出最终结论"
            case = "通过多科室协作分析，综合考虑各专科意见后成功识别正确答案"
        else:
            principle = "临床决策需全面考虑症状体征关联性，避免主观臆断"
            pattern = "多科室意见整合时应注意识别和解决分歧，避免片面依赖单一观点"
            case = "未能正确整合多科室意见，忽视了关键鉴别点导致判断失误"
        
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
    兼容旧接口的经验收集函数
    实际上调用 collect_experience_from_trajectory
    """
    return collect_experience_from_trajectory(llm, state)
