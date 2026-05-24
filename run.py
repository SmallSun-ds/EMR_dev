"""
MAE (Medical Multi-Agent system with Experience)
基于多智能体协作和经验学习的医学问答系统

主要流程：
1. Planner Agent: 分配医学领域
2. Department Agents: 多科室并行分析（带经验检索）
3. Summary Agent: 综合分析并得出最终答案（带经验检索）
4. Collector: 从完整轨迹中收集经验（train模式）
5. Updater: 更新经验库（train模式）
"""

import logging
import argparse

from MAE import (
    APIBackend,
    MedicalState,
    load_datasets,
    ExperienceLibrary,
    Experience,
    planner_agent,
    department_agent,
    summary_agent,
    update_exp_library,
)
from MAE.util import save_eval_results
from MAE.agents.collector import collect_experience_from_trajectory

from langgraph.graph import StateGraph, START, END
from FlagEmbedding import FlagModel
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def get_app(
    llm: APIBackend,
    args: argparse.Namespace,
    exp_library: ExperienceLibrary,
) -> StateGraph:
    """
    构建 LangGraph 工作流

    流程：START → planner → department → summary → END

    每个 Agent 都支持经验检索：
    - planner: 检索相关经验以改进领域分配
    - department: 检索 Golden 和 Warning 经验进行分析
    - summary: 检索经验以辅助综合判断
    """
    graph = StateGraph(state_schema=MedicalState)

    # Planner Agent: 分配领域，检索经验辅助决策
    graph.add_node(
        "planner",
        lambda state: planner_agent(
            state,
            llm=llm,
            exp_library=exp_library,
            NUM_QD=args.NUM_QD,
            NUM_OD=args.NUM_OD,
            top_k=3,
        ),
    )

    # Department Agents: 多科室分析，检索经验辅助推理
    graph.add_node(
        "department",
        lambda state: department_agent(
            state,
            llm=llm,
            exp_library=exp_library,
            top_k=3,
        ),
    )

    # Summary Agent: 综合分析，检索经验辅助决策
    graph.add_node(
        "summary",
        lambda state: summary_agent(
            state,
            llm=llm,
            exp_library=exp_library,
            top_k=3,
        ),
    )

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "department")
    graph.add_edge("department", "summary")
    graph.add_edge("summary", END)

    app = graph.compile()
    return app


def run_train_mode(
    app,
    data: list,
    llm: APIBackend,
    exp_library: ExperienceLibrary,
    args: argparse.Namespace,
) -> ExperienceLibrary:
    """
    训练模式：运行推理并收集经验更新经验库

    根据论文 Section 3.2 和 3.3：
    1. 生成完整的推理轨迹
    2. 从轨迹中挖掘经验（Golden/Warning）
    3. 分层更新经验库（Principle/Pattern/Case）
    """
    logging.info("=" * 70)
    logging.info("🚀 Running in TRAIN mode")
    logging.info("   - Will collect experiences from multi-agent trajectories")
    logging.info("   - Will update experience library")
    logging.info("=" * 70)

    for idx, item in enumerate(data):
        logging.info(f"\n{'=' * 70}")
        logging.info(f"📋 Processing Sample [{idx + 1}/{len(data)}]")
        logging.info(f"{'=' * 70}")

        # 初始化 Experience 对象
        item["experience"] = Experience()
        item["trajectory"] = {}

        # 运行多智能体推理流程
        state = app.invoke(item)

        logging.info(f"\n📊 Sample {idx + 1} Result:")
        logging.info(f"   Question: {state['question'][:50]}...")
        logging.info(f"   Ground Truth: {state['answer_idx']}")
        logging.info(f"   Prediction: {state['pred_answer']}")
        logging.info(
            f"   Correct: {state['pred_answer'].upper() == state['answer_idx'].upper()}"
        )

        # 从完整轨迹中收集经验
        logging.info(f"\n🔍 Collecting experience from trajectory...")
        exp_result = collect_experience_from_trajectory(llm, state)

        # 将经验添加到 state['experience']
        if exp_result["is_correct"]:
            state["experience"].golden.append(
                {
                    "principle": exp_result["principle"],
                    "pattern": exp_result["pattern"],
                    "case": exp_result["case"],
                }
            )
            logging.info("✅ Added to Golden Experiences")
        else:
            state["experience"].warning.append(
                {
                    "principle": exp_result["principle"],
                    "pattern": exp_result["pattern"],
                    "case": exp_result["case"],
                }
            )
            logging.info("⚠️ Added to Warning Experiences")

        # 更新经验库
        exp_library = update_exp_library(state["experience"], exp_library, llm)

        logging.info(f"\n{'=' * 70}")

    # 保存经验库
    logging.info(f"\n💾 Saving experience library to: {args.exp_path}")
    exp_library.save(args.exp_path)

    # 同时导出 JSON 版本（便于查看）
    json_path = args.exp_path.replace(".pkl", ".json")
    if not json_path.endswith(".json"):
        json_path += ".json"
    exp_library.export_json(json_path)

    logging.info("\n" + "=" * 70)
    logging.info("🎉 Train mode completed!")
    logging.info(f"   Experience library saved to: {args.exp_path}")
    logging.info(f"   JSON export: {json_path}")
    logging.info("=" * 70)

    return exp_library


def run_test_mode(
    app,
    data: list,
    llm: APIBackend,
    exp_library: ExperienceLibrary,
    args: argparse.Namespace,
) -> list:
    """
    测试模式：运行推理并评估结果

    加载已有经验库，使用经验检索辅助推理，但不更新经验库
    """
    logging.info("=" * 70)
    logging.info("🚀 Running in TEST mode")
    logging.info("   - Will use experience retrieval for inference")
    logging.info("   - Will NOT update experience library (read-only)")
    logging.info("=" * 70)

    eval_results = []

    for idx, item in enumerate(data):
        logging.info(f"\n{'=' * 70}")
        logging.info(f"📋 Processing Sample [{idx + 1}/{len(data)}]")
        logging.info(f"{'=' * 70}")

        # 运行多智能体推理流程
        state = app.invoke(item)

        # 判断是否正确
        is_correct = state["pred_answer"].upper() == state["answer_idx"].upper()

        # 收集评估结果
        eval_result = {
            "sample_id": idx + 1,
            "question": state["question"],
            "options": state["options"],
            "ground_truth": state["answer_idx"],
            "model_raw_output": state["summary_analysis"],
            "parsed_answer": state["pred_answer"],
            "is_correct": is_correct,
            "question_domains": state.get("question_domains", []),
            "options_domains": state.get("options_domains", {}),
            "analysis_departments": list(state.get("analysis", {}).keys()),
        }
        eval_results.append(eval_result)

        logging.info(f"\n📊 Sample {idx + 1} Result:")
        logging.info(f"   Question: {state['question'][:50]}...")
        logging.info(f"   Ground Truth: {state['answer_idx']}")
        logging.info(f"   Prediction: {state['pred_answer']}")
        logging.info(f"   Correct: {is_correct}")

        logging.info(f"\n{'=' * 70}")

    # 计算并保存评估结果
    correct_count = sum(1 for r in eval_results if r["is_correct"])
    accuracy = correct_count / len(eval_results) if eval_results else 0.0

    save_eval_results(eval_results, args.eval_path, accuracy)

    logging.info("\n" + "=" * 70)
    logging.info("🎉 Test mode completed!")
    logging.info(f"   Total samples: {len(eval_results)}")
    logging.info(f"   Correct: {correct_count}")
    logging.info(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    logging.info(f"   Results saved to: {args.eval_path}")
    logging.info("=" * 70)

    return eval_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MAE: Medical Multi-Agent system with Experience"
    )

    # 模型配置
    parser.add_argument(
        "--model_name", default="deepseek-chat", help="LLM model name"
    )
    parser.add_argument(
        "--api_key", required=True, help="API key for LLM service"
    )

    # 数据集配置
    parser.add_argument(
        "--dataset_name",
        required=True,
        help="Dataset name: MedQA, MedMCQA, or PubMedQA",
    )
    parser.add_argument(
        "--dataset_path", required=True, help="Path to dataset file"
    )

    # 测试配置
    parser.add_argument(
        "--test", type=bool, default=True, help="Run in test mode (subset)"
    )
    parser.add_argument(
        "--test_len",
        type=int,
        default=3,
        help="Number of samples to process in test mode",
    )

    # 领域分配配置
    parser.add_argument(
        "--NUM_QD",
        type=int,
        default=3,
        help="Number of domains to assign per question",
    )
    parser.add_argument(
        "--NUM_OD",
        type=int,
        default=1,
        help="Number of domains to assign per option",
    )

    # 运行模式
    parser.add_argument(
        "--mode",
        type=str,
        default="test",
        choices=["train", "test"],
        help="Mode: train (collects experience) or test (evaluation only)",
    )

    # 嵌入模型配置
    parser.add_argument(
        "--embedding_model",
        type=str,
        required=True,
        help="Path to BGE embedding model",
    )

    # 经验库配置
    parser.add_argument(
        "--exp_path",
        type=str,
        default="./exp_library.pkl",
        help="Experience library save/load path",
    )

    # 评估结果保存路径（test 模式必需）
    parser.add_argument(
        "--eval_path",
        type=str,
        default=None,
        help="Evaluation results save path (test mode only)",
    )

    args = parser.parse_args()

    # test 模式下必须提供 eval_path
    if args.mode == "test" and args.eval_path is None:
        parser.error("--eval_path is required when mode is 'test'")

    # 初始化 LLM
    llm = APIBackend(model_name=args.model_name, api_key=args.api_key)

    # 加载数据集
    data = load_datasets(args.dataset_name, args.dataset_path)
    if args.test:
        data = data[: args.test_len]
        logging.info(f"🧪 Test mode enabled: processing first {args.test_len} samples")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"🔋 Using device: {device}")

    # 加载 BGE 嵌入模型
    logging.info(f"📚 Loading embedding model from: {args.embedding_model}")
    bge_model = FlagModel(
        args.embedding_model,
        query_instruction_for_retrieval="为这个句子生成表示以用于检索相关文章：",
        use_fp16=True,
        device=device,
        multi_process=False,
    )

    # 加载或创建经验库
    logging.info(f"📚 Loading/Creating experience library from: {args.exp_path}")
    exp_library = ExperienceLibrary.from_file(args.exp_path, flag_model=bge_model)

    # 构建工作流
    app = get_app(llm, args, exp_library)

    # 根据模式运行
    if args.mode == "train":
        exp_library = run_train_mode(app, data, llm, exp_library, args)
    else:  # test mode
        eval_results = run_test_mode(app, data, llm, exp_library, args)
