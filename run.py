"""
EMR (Medical Multi-Agent system with Experience)
Medical QA system based on multi-agent collaboration and experience learning

Main workflow:
1. Planner Agent: Assign medical domains
2. Department Agents: Multi-department parallel analysis (with experience retrieval)
3. Summary Agent: Comprehensive analysis and final answer derivation (with experience retrieval)
4. Collector: Collect experiences from complete trajectories (train mode)
5. Updater: Update experience library (train mode)
"""

import logging
import argparse

from EMR import (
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
from EMR.util import save_eval_results
from EMR.agents.collector import collect_experience_from_trajectory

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
    Build LangGraph workflow

    Workflow: START → planner → department → summary → END

    Each Agent supports experience retrieval:
    - planner: Retrieve relevant experiences to improve domain assignment
    - department: Retrieve Golden and Warning experiences for analysis
    - summary: Retrieve experiences to assist comprehensive judgment
    """
    graph = StateGraph(state_schema=MedicalState)

    # Planner Agent: Assign domains, retrieve experiences to assist decision-making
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

    # Department Agents: Multi-department analysis, retrieve experiences to assist reasoning
    graph.add_node(
        "department",
        lambda state: department_agent(
            state,
            llm=llm,
            exp_library=exp_library,
            top_k=3,
        ),
    )

    # Summary Agent: Comprehensive analysis, retrieve experiences to assist decision-making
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
    Train mode: Run inference and collect experiences to update the experience library

    According to paper Section 3.2 and 3.3:
    1. Generate complete reasoning trajectories
    2. Mine experiences from trajectories (Golden/Warning)
    3. Hierarchically update experience library (Principle/Pattern/Case)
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

        # Initialize Experience object
        item["experience"] = Experience()
        item["trajectory"] = {}

        # Run multi-agent reasoning workflow
        state = app.invoke(item)

        logging.info(f"\n📊 Sample {idx + 1} Result:")
        logging.info(f"   Question: {state['question'][:50]}...")
        logging.info(f"   Ground Truth: {state['answer_idx']}")
        logging.info(f"   Prediction: {state['pred_answer']}")
        logging.info(
            f"   Correct: {state['pred_answer'].upper() == state['answer_idx'].upper()}"
        )

        # Collect experiences from complete trajectory
        logging.info(f"\n🔍 Collecting experience from trajectory...")
        exp_result = collect_experience_from_trajectory(llm, state)

        # Add experiences to state['experience']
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

        # Update experience library
        exp_library = update_exp_library(state["experience"], exp_library, llm)

        logging.info(f"\n{'=' * 70}")

    # Save experience library
    logging.info(f"\n💾 Saving experience library to: {args.exp_path}")
    exp_library.save(args.exp_path)

    # Also export JSON version (for easy viewing)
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
    Test mode: Run inference and evaluate results

    Load existing experience library, use experience retrieval to assist reasoning, but do not update the experience library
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

        # Run multi-agent reasoning workflow
        state = app.invoke(item)

        # Determine correctness
        is_correct = state["pred_answer"].upper() == state["answer_idx"].upper()

        # Collect evaluation results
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

    # Calculate and save evaluation results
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
        description="EMR: Medical Multi-Agent system with Experience"
    )

    # Model configuration
    parser.add_argument(
        "--model_name", default="deepseek-chat", help="LLM model name"
    )
    parser.add_argument(
        "--api_key", required=True, help="API key for LLM service"
    )

    # Dataset configuration
    parser.add_argument(
        "--dataset_name",
        required=True,
        help="Dataset name: MedQA, MedMCQA, or PubMedQA",
    )
    parser.add_argument(
        "--dataset_path", required=True, help="Path to dataset file"
    )

    # Test configuration
    parser.add_argument(
        "--test", type=bool, default=True, help="Run in test mode (subset)"
    )
    parser.add_argument(
        "--test_len",
        type=int,
        default=3,
        help="Number of samples to process in test mode",
    )

    # Domain assignment configuration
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

    # Run mode
    parser.add_argument(
        "--mode",
        type=str,
        default="test",
        choices=["train", "test"],
        help="Mode: train (collects experience) or test (evaluation only)",
    )

    # Embedding model configuration
    parser.add_argument(
        "--embedding_model",
        type=str,
        required=True,
        help="Path to BGE embedding model",
    )

    # Experience library configuration
    parser.add_argument(
        "--exp_path",
        type=str,
        default="./exp_library.pkl",
        help="Experience library save/load path",
    )

    # Evaluation results save path (required for test mode)
    parser.add_argument(
        "--eval_path",
        type=str,
        default=None,
        help="Evaluation results save path (test mode only)",
    )

    args = parser.parse_args()

    # eval_path must be provided in test mode
    if args.mode == "test" and args.eval_path is None:
        parser.error("--eval_path is required when mode is 'test'")

    # Initialize LLM
    llm = APIBackend(model_name=args.model_name, api_key=args.api_key)

    # Load dataset
    data = load_datasets(args.dataset_name, args.dataset_path)
    if args.test:
        data = data[: args.test_len]
        logging.info(f"🧪 Test mode enabled: processing first {args.test_len} samples")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"🔋 Using device: {device}")

    # Load BGE embedding model
    logging.info(f"📚 Loading embedding model from: {args.embedding_model}")
    bge_model = FlagModel(
        args.embedding_model,
        query_instruction_for_retrieval="Generate representation for this sentence to retrieve relevant articles:",
        use_fp16=True,
        device=device,
        multi_process=False,
    )

    # Load or create experience library
    logging.info(f"📚 Loading/Creating experience library from: {args.exp_path}")
    exp_library = ExperienceLibrary.from_file(
        load_path=args.exp_path, 
        flag_model=bge_model, 
        api_backend=llm,  
    )

    # Build workflow
    app = get_app(llm, args, exp_library)

    # Run according to mode
    if args.mode == "train":
        exp_library = run_train_mode(app, data, llm, exp_library, args)
    else:  # test mode
        eval_results = run_test_mode(app, data, llm, exp_library, args)
