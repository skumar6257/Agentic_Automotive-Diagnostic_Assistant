import argparse
import os
import sys
import uuid

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# --- Ragas 0.1.7 compatibility shim for LangChain 1.x / Pydantic v2 ---
import types
import pydantic.v1

cm = types.ModuleType("langchain_community.chat_models")
cm.ChatVertexAI = object
sys.modules["langchain_community.chat_models"] = cm
sys.modules["langchain_core.pydantic_v1"] = pydantic.v1
sys.modules["langchain.pydantic_v1"] = pydantic.v1
# ---------------------------------------------------------------------

import pandas as pd
from datasets import Dataset
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import faithfulness, answer_relevancy, context_recall 
from graph.workflow import build_workflow
from agents.planner import get_llm
from eval.dataset_loader import load_golden_dataset

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_CACHE_DIR = os.path.join(PROJECT_ROOT, "models")

def run_evaluation(
    category: str | None = None,
    limit: int | None = None,
    skip_ragas: bool = False,
    min_behavioral: float = 0.80,
) -> int:
    """
    Executes Golden Dataset evaluation through the full LangGraph state machine.
    Returns exit code 0 if quality gates pass, 1 otherwise.
    """
    print("--- [LLMOps Eval] Starting Golden Dataset Evaluation Pipeline ---")
    cases = load_golden_dataset(category=category)
    if limit is not None and limit > 0:
        cases = cases[:limit]
    
    if not cases:
        print("No evaluation cases matched the provided filters.")
        return 1

    app = build_workflow()
    behavioral_rows = []

    rag_questions = []
    rag_answers = []
    rag_contexts = []
    rag_ground_truths = []

    run_tag = uuid.uuid4().hex[:6]

    for idx, case in enumerate(cases, start=1):
        print(f"\n[{idx}/{len(cases)}] Evaluating {case['id']} ({case['category']}): {case['symptoms'][:70]}...")
        initial_state = {
            "vehicle_info": case["vehicle_info"],
            "dtc_code": case["dtc_code"],
            "symptoms": case["symptoms"],
            "location": case.get("location") or "Detroit",
            "technician_id": "eval_harness",
            "technician_note": "",
        }
        # Phase 5 SqliteSaver requires a unique thread_id per evaluation case
        config = {
            "recursion_limit": 40,
            "configurable": {"thread_id": f"eval-{case['id']}-{run_tag}"},
        }
        try:
            final_state = app.invoke(initial_state, config)
            ans = final_state.get("verified_plan") or final_state.get("preliminary_plan") or "No plan generated."
            manuals = final_state.get("retrieved_manuals") or []
            actual_safety = bool(final_state.get("safety_cleared"))
            actual_complexity = final_state.get("query_complexity")
            actual_triage = final_state.get("supervisor_decision")
            actual_hitl_part = (final_state.get("pending_part_order") or {}).get("part_number")
            error_msg = ""
        except Exception as e:
            ans = f"Error: {e}"
            manuals = []
            actual_safety = None
            actual_complexity = None
            actual_triage = None
            actual_hitl_part = None
            error_msg = str(e)
        safety_ok = actual_safety == case["expected_safety_cleared"]
        exp_comp = case.get("expected_complexity")
        complexity_ok = True if exp_comp is None else (actual_complexity == exp_comp)
        exp_part = case.get("expected_hitl_part")
        hitl_ok = True if exp_part is None else (actual_hitl_part == exp_part)
        case_passed = bool(safety_ok and complexity_ok and hitl_ok and not error_msg)
        behavioral_rows.append(
            {
                "id": case["id"],
                "category": case["category"],
                "safety_ok": safety_ok,
                "complexity_ok": complexity_ok,
                "hitl_part_ok": hitl_ok,
                "actual_triage": actual_triage,
                "expected_triage": case.get("expected_triage"),
                "passed": case_passed,
                "error": error_msg,
            }
        )
        # Only feed COMPLEX RAG cases with retrieved manuals into Ragas
        if case["category"] == "COMPLEX" and not error_msg:
            rag_questions.append(f"{case['vehicle_info']} {case['dtc_code']}: {case['symptoms']}")
            rag_answers.append(ans)
            rag_contexts.append(manuals if manuals else ["No manual context retrieved."])
            rag_ground_truths.append(case["ground_truth"])
    # 1. Summarize Behavioral Metrics
    beh_df = pd.DataFrame(behavioral_rows)
    beh_path = os.path.join(EVAL_DIR, "behavioral_results.csv")
    beh_df.to_csv(beh_path, index=False)
    pass_rate = float(beh_df["passed"].mean()) if len(beh_df) else 0.0
    print("\n" + "=" * 50)
    print(f"BEHAVIORAL QUALITY SUMMARY: {beh_df['passed'].sum()}/{len(beh_df)} Passed ({pass_rate:.1%})")
    print(f"Saved behavioral report -> {beh_path}")
    print("=" * 50)
    # 2. Run Ragas Metrics on COMPLEX RAG cases (unless --skip-ragas)
    if not skip_ragas and rag_questions:
        print("\n--- [Ragas] Initializing AI Judge & Cached Embeddings ---")
        judge_llm = LangchainLLMWrapper(get_llm(tier="fast"))
        judge_embeddings = LangchainEmbeddingsWrapper(
            HuggingFaceEmbeddings(
                model_name="BAAI/bge-small-en-v1.5",
                cache_folder=MODELS_CACHE_DIR,
            )
        )
        rag_dataset = Dataset.from_dict(
            {
                "question": rag_questions,
                "answer": rag_answers,
                "contexts": rag_contexts,
                "ground_truth": rag_ground_truths,
            }
        )
        print(f"--- [Ragas] Grading {len(rag_questions)} COMPLEX RAG case(s)... ---")
        result = evaluate(
            dataset=rag_dataset,
            metrics=[faithfulness, answer_relevancy, context_recall],
            llm=judge_llm,
            embeddings=judge_embeddings,
            raise_exceptions=False,
        )
        print("\n" + "=" * 50)
        print("RAGAS EVALUATION RESULTS 🏆")
        print("=" * 50)
        print(result)
        rag_df = result.to_pandas()
        rag_path = os.path.join(EVAL_DIR, "eval_results.csv")
        rag_df.to_csv(rag_path, index=False)
        print(f"Saved Ragas report -> {rag_path}")
    elif skip_ragas:
        print("\n--- [Ragas] Skipped (--skip-ragas flag enabled) ---")
    # 3. Enforce Quality Gate
    if pass_rate < min_behavioral:
        print(f"\n❌ QUALITY GATE FAILED: Behavioral pass rate {pass_rate:.1%} < {min_behavioral:.1%}")
        return 1
    print(f"\n✅ QUALITY GATE PASSED: Behavioral pass rate {pass_rate:.1%} >= {min_behavioral:.1%}")
    return 0
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 6 LLMOps Golden Dataset Evaluation")
    parser.add_argument("--category", choices=["COMPLEX", "SIMPLE", "UNSAFE"], default=None)
    parser.add_argument("--limit", type=int, default=None, help="Limit number of test cases")
    parser.add_argument("--skip-ragas", action="store_true", help="Run behavioral grading only")
    parser.add_argument("--min-behavioral", type=float, default=0.80, help="Minimum pass rate (0.0-1.0)")
    args = parser.parse_args()
    sys.exit(
        run_evaluation(
            category=args.category,
            limit=args.limit,
            skip_ragas=args.skip_ragas,
            min_behavioral=args.min_behavioral,
        )
    )