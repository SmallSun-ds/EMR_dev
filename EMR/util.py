"""
General utility function module

Provides auxiliary functions such as evaluation result saving and log formatting.
"""

import os
import json
import logging


def save_eval_results(eval_results: list, eval_path: str, accuracy: float) -> None:
    """
    Save evaluation results to JSON file

    Args:
        eval_results: evaluation result list for each sample
        eval_path: evaluation result save path
        accuracy: average accuracy
    """
    try:
        correct_count = sum(1 for r in eval_results if r["is_correct"])
        output = {
            "metadata": {
                "total_samples": len(eval_results),
                "correct_count": correct_count,
                "accuracy": round(accuracy, 4),
                "accuracy_percentage": f"{accuracy * 100:.2f}%",
            },
            "results": eval_results,
        }

        # Ensure directory exists
        os.makedirs(
            os.path.dirname(eval_path) if os.path.dirname(eval_path) else ".",
            exist_ok=True,
        )

        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

        logging.info(f"📊 Evaluation results saved to: {eval_path}")
        logging.info(
            f"📈 Accuracy: {accuracy * 100:.2f}% ({correct_count}/{len(eval_results)})"
        )
    except Exception as e:
        logging.error(f"❌ Failed to save evaluation results: {e}")
