from MAE.experience import Experience, ExperienceLibrary
from MAE.api_backend import APIBackend
import logging


def update_exp_library(
    exp: Experience, 
    exp_library: ExperienceLibrary,
    llm: APIBackend
) -> ExperienceLibrary:
    """
    更新经验库：将 Experience 对象中的 golden 和 warning 经验
    分类添加到经验库的对应分区和层次
    
    根据论文 Section 3.3.1 "Hierarchical Experience Library Update":
    - 经验库分为 Golden 和 Warning 两个分区
    - 每个分区包含 principle、pattern、case 三个层次
    - 使用语义去重（cosine similarity > 0.98）避免冗余
    
    Args:
        exp: 经验对象，包含 golden 和 warning 列表（每个元素是 dict，包含 principle/pattern/case）
        exp_library: 经验库
        llm: LLM 后端（保留参数以兼容旧接口，但实际可能不需要）
    
    Returns:
        更新后的经验库
    """
    logging.info(f"🔄 Updater: Processing {len(exp.golden)} golden and {len(exp.warning)} warning experiences")
    logging.info("=" * 70)
    
    # 处理成功经验 (golden)
    for i, golden_exp in enumerate(exp.golden, 1):
        logging.info(f"\n📗 Processing Golden Experience [{i}/{len(exp.golden)}]")
        logging.info("-" * 70)
        
        # 检查新的经验格式（包含 principle/pattern/case）
        if isinstance(golden_exp, dict):
            principle = golden_exp.get('principle', '')
            pattern = golden_exp.get('pattern', '')
            case = golden_exp.get('case', '')
            
            if principle:
                added = exp_library.add_golden_principle(principle)
                logging.info(f"{'✅' if added else '⏭️'} Golden Principle: {principle[:50]}...")
            
            if pattern:
                added = exp_library.add_golden_pattern(pattern)
                logging.info(f"{'✅' if added else '⏭️'} Golden Pattern: {pattern[:50]}...")
            
            if case:
                added = exp_library.add_golden_case(case)
                logging.info(f"{'✅' if added else '⏭️'} Golden Case: {case[:50]}...")
        else:
            # 兼容旧格式（字符串经验）
            added = exp_library.add_golden_case(str(golden_exp))
            logging.info(f"{'✅' if added else '⏭️'} Golden Experience (legacy): {str(golden_exp)[:50]}...")
    
    # 处理失败经验 (warning)
    for i, warning_exp in enumerate(exp.warning, 1):
        logging.info(f"\n📕 Processing Warning Experience [{i}/{len(exp.warning)}]")
        logging.info("-" * 70)
        
        # 检查新的经验格式（包含 principle/pattern/case）
        if isinstance(warning_exp, dict):
            principle = warning_exp.get('principle', '')
            pattern = warning_exp.get('pattern', '')
            case = warning_exp.get('case', '')
            
            if principle:
                added = exp_library.add_warning_principle(principle)
                logging.info(f"{'✅' if added else '⏭️'} Warning Principle: {principle[:50]}...")
            
            if pattern:
                added = exp_library.add_warning_pattern(pattern)
                logging.info(f"{'✅' if added else '⏭️'} Warning Pattern: {pattern[:50]}...")
            
            if case:
                added = exp_library.add_warning_case(case)
                logging.info(f"{'✅' if added else '⏭️'} Warning Case: {case[:50]}...")
        else:
            # 兼容旧格式（字符串经验）
            added = exp_library.add_warning_case(str(warning_exp))
            logging.info(f"{'✅' if added else '⏭️'} Warning Experience (legacy): {str(warning_exp)[:50]}...")
    
    logging.info("\n" + "=" * 70)
    logging.info(f"📊 Updater Complete Summary:")
    logging.info(f"   • Golden Principles: {len(exp_library.golden_principle)}")
    logging.info(f"   • Golden Patterns:   {len(exp_library.golden_pattern)}")
    logging.info(f"   • Golden Cases:      {len(exp_library.golden_case)}")
    logging.info(f"   • Warning Principles:{len(exp_library.warning_principle)}")
    logging.info(f"   • Warning Patterns:  {len(exp_library.warning_pattern)}")
    logging.info(f"   • Warning Cases:     {len(exp_library.warning_case)}")
    logging.info("=" * 70)
    
    return exp_library
