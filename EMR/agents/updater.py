from EMR.experience import Experience, ExperienceLibrary
from EMR.api_backend import APIBackend
import logging


def update_exp_library(
    exp: Experience, 
    exp_library: ExperienceLibrary,
    llm: APIBackend
) -> ExperienceLibrary:
    """
    Update experience library: classify and add golden and warning experiences
    from Experience object to corresponding partitions and levels in the library
    
    According to paper Section 3.3.1 "Hierarchical Experience Library Update":
    - Experience library is divided into Golden and Warning two partitions
    - Each partition contains principle, pattern, and case three levels
    - Use semantic deduplication (cosine similarity > 0.98) to avoid redundancy
    
    Args:
        exp: Experience object, containing golden and warning lists (each element is a dict, containing principle/pattern/case)
        exp_library: Experience library
        llm: LLM backend (retained parameter for legacy interface compatibility, but may not actually be needed)
    
    Returns:
        Updated experience library
    """
    logging.info(f"🔄 Updater: Processing {len(exp.golden)} golden and {len(exp.warning)} warning experiences")
    logging.info("=" * 70)
    
    # Process golden experiences
    for i, golden_exp in enumerate(exp.golden, 1):
        logging.info(f"\n📗 Processing Golden Experience [{i}/{len(exp.golden)}]")
        logging.info("-" * 70)
        
        # Check new experience format (contains principle/pattern/case)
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
            # Compatible with legacy format (string experience)
            added = exp_library.add_golden_case(str(golden_exp))
            logging.info(f"{'✅' if added else '⏭️'} Golden Experience (legacy): {str(golden_exp)[:50]}...")
    
    # Process warning experiences
    for i, warning_exp in enumerate(exp.warning, 1):
        logging.info(f"\n📕 Processing Warning Experience [{i}/{len(exp.warning)}]")
        logging.info("-" * 70)
        
        # Check new experience format (contains principle/pattern/case)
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
            # Compatible with legacy format (string experience)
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
