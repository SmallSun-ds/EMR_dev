"""
通用工具函数模块

提供评估结果保存、日志格式化等辅助功能。
"""

import os
import json
import logging


def save_eval_results(eval_results: list, eval_path: str, accuracy: float) -> None:
    """
    保存评估结果到 JSON 文件

    Args:
        eval_results: 每个样本的评估结果列表
        eval_path: 评估结果保存路径
        accuracy: 平均准确率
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

        # 确保目录存在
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
