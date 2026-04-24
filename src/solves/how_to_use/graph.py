from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    # graph.py is at repo_root/src/solves/how_to_use/ — need repo root on path for `import src`
    project_root = Path(__file__).resolve().parents[3]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

import pandas as pd
from typing import Any, Dict, List, TypedDict
from langgraph.graph import END, StateGraph
from rich.console import Console
from sklearn.model_selection import train_test_split

from src.utils.code_exec_manager import CodeExecutor
from src.utils.data_manager import DataProfiler
from src.utils.evaluate_manager import EvaluateManager
from src.utils.gigachat_manager import GigaChatManager
from src.utils.promt_manager import PromtManager


ROOT_DIR = Path(__file__).resolve().parents[3]
PROMPTS_DIR = Path(__file__).resolve().parent / "promts"
DATA_DIR = ROOT_DIR / "data"



# Initialize managers
console = Console()
promt_manager = PromtManager(prompts_dir=PROMPTS_DIR)
gigachat = GigaChatManager()
data_profiler = DataProfiler(data_dir=DATA_DIR, head_rows=5)
executor = CodeExecutor()
evaluate_manager = EvaluateManager()

# Define agent state
class AgentState(TypedDict):
    data_frames: Dict[str, pd.DataFrame]
    data_summary: str
    preprocess_notes: str
    generated_code: str
    execute_result: Dict[str, Any]
    metrics: Dict[str, Any]
    iteration: int
    pool: List[Dict[str, Any]]
    last_error: str
    messages: List[str]
    eval_feedback: str
    final_top5_features: List[str]
    final_selection_reason: str
    top5_data_frames: Dict[str, pd.DataFrame]
    save_feedback: str


# Utils, but I don't like them
def _append_message(state: AgentState, text: str) -> None:
    state["messages"].append(text)
def _build_llm_input(base_prompt: str, context: str, state: AgentState) -> str:
    history_tail = "\n".join(state["messages"][-3:]) if state["messages"] else "(пока пусто)"
    return (
        f"{base_prompt}\n\n"
        f"=== Контекст данных ===\n{context}\n\n"
        f"=== Короткая история предыдущих шагов ===\n{history_tail}\n"
    )


def analyze_node(state: AgentState) -> AgentState:
    """
    Analyze the data and generate a plan for the next steps.
    """
    console.print("[STEP] Analyzing Data")

    if not state["data_frames"]:
        state["data_frames"] = data_profiler.load_all_csv()

    context_text = data_profiler.build_context_text(
        include_readme=True,
        include_info=True,
        include_head=False,
        include_missing=False,
    )
    state["data_summary"] = context_text

    prompt = promt_manager.get_promt("analyze.md")
    analysis = gigachat.ask(prompt + f"\nCONTEXT: {context_text}")
    
    return state


def preprocess_node(state: AgentState) -> AgentState:
    """
    Preprocess the data and generate a plan for the next steps.
    """
    console.print("[STEP] Preprocessing")

    # Minimal deterministic baseline preprocessing.
    for table_name, df in state["data_frames"].items():
        prepared = df.copy()
        object_cols = prepared.select_dtypes(include=["object"]).columns
        for col in object_cols:
            prepared[col] = prepared[col].fillna("__MISSING__")
        state["data_frames"][table_name] = prepared

    prompt = promt_manager.get_promt("preprocess.md")
    preprocess_notes = gigachat.ask(prompt + f"\nCONTEXT: {state['data_summary']}")
    state["preprocess_notes"] = preprocess_notes
    return state


def generate_features_node(state: AgentState) -> AgentState:
    """
    Generate feature code and generate a plan for the next steps.
    """
    console.print("[STEP] Generating Feature Code")

    prompt = promt_manager.get_promt("generate.md")
    generation_input = prompt + f"\nCONTEXT: {state['data_summary']}"
    generated_code = gigachat.ask(generation_input)
    state["generated_code"] = generated_code
    return state


def execute_node(state: AgentState) -> AgentState:
    """
    Execute the generated code and generate a plan for the next steps.
    """
    console.print("[STEP] Executing Generated Code")
    exec_result = executor.execute(state["generated_code"], state["data_frames"])
    try_steps = 0
    while try_steps < 3 and not exec_result["success"]:

        repair_prompt = promt_manager.get_promt("execute.md")
        repair_input = (
            f"{repair_prompt}\n\n"
            f"Исправь код с учетом ошибки исполнения.\n"
            f"ОШИБКА:\n{state['last_error']}\n\n"
            f"ТЕКУЩИЙ КОД:\n{state['generated_code']}\n\n"
            f"КОНТЕКСТ:\n{state['data_summary']}\n"
        )
        repaired_code = gigachat.ask(repair_input, use_history=False)
        state["generated_code"] = repaired_code
        exec_result = executor.execute(repaired_code, state["data_frames"])

    if not exec_result["success"]:
        state["last_error"] = str(exec_result.get("error", "Unknown execution error"))
        return state

    state["data_frames"] = exec_result["dfs"]
    return state


def evaluate_node(state: AgentState) -> AgentState:
    """
    Evaluate the baseline and generate a plan for the next steps.
    """
    console.print("[STEP] Evaluating Baseline")

    train_df = state["data_frames"].get("train")
    if train_df is None or "target" not in train_df.columns:
        state["metrics"] = {"status": "skipped", "reason": "train/target missing"}
        return state

    feature_cols = [c for c in train_df.columns if c not in {"target", "id"}]
    if not feature_cols:
        state["metrics"] = {"status": "skipped", "reason": "no usable features"}
        return state

    y = train_df["target"]

    try:
        train_part, val_part = train_test_split(
            train_df,
            test_size=0.2,
            random_state=42,
            stratify=y if y.nunique() > 1 else None,
        )
        result = evaluate_manager.evaluate(train_part, val_part)
        auc = float(result.roc_auc)
        top_all = list(result.details["top_features"].items())
        top_features = top_all[:10]

        state["metrics"] = {
            "status": "ok",
            "model": "CatBoostClassifier",
            "auc": auc,
            "validation": "holdout_20pct",
            "feature_count": result.details["n_features"],
            "top_features": top_features,
            # "cv_mean_auc": result.details["cv_mean_auc"],
            # "cv_std_auc": result.details["cv_std_auc"],
        }
        state["pool"].append(
            {
                "iteration": state["iteration"],
                "auc": auc,
                "feature_count": result.details["n_features"],
                "features": [name for name, _ in top_features[:5]],
            }
        )
    except Exception as exc:
        state["metrics"] = {"status": "failed", "error": str(exc)}
        state["last_error"] = str(exc)

    prompt = promt_manager.get_promt("evaluate.md")
    state["eval_feedback"] = gigachat.ask(prompt + f"\nMETRICS: {state['metrics']}")
    return state


def exttract_final_node(state: AgentState) -> AgentState:
    """
    Extract top-5 final features using experiment history and reflections.
    """
    console.print("[STEP] Extracting Final Top-5 Features")

    prompt = promt_manager.get_promt("extract_final.md")
    llm_input = (
        f"{prompt}\n\n"
        f"POOL: {state['pool']}\n"
        f"METRICS: {state['metrics']}\n"
        f"EVAL_FEEDBACK: {state['eval_feedback']}\n"
        f"MESSAGES: {state['messages'][-5:]}\n"
    )
    response = gigachat.ask(llm_input, use_history=False)

    top_features: list[str] = []
    try:
        parsed = json.loads(response)
        if isinstance(parsed, dict):
            raw = parsed.get("top_features", [])
            if isinstance(raw, list):
                top_features = [str(item) for item in raw]
        elif isinstance(parsed, list):
            top_features = [str(item) for item in parsed]
    except Exception:
        # Fallback: use evaluated top feature names.
        metrics_top = state["metrics"].get("top_features", [])
        if isinstance(metrics_top, list):
            top_features = [str(name) for name, _ in metrics_top]
        elif isinstance(metrics_top, dict):
            top_features = [str(name) for name in metrics_top.keys()]

    if not top_features:
        train_df = state["data_frames"].get("train")
        if train_df is not None:
            top_features = [c for c in train_df.columns if c not in {"id", "target"}]

    state["final_top5_features"] = top_features[:5]
    state["final_selection_reason"] = response
    return state


def calc_top5_features_node(state: AgentState) -> AgentState:
    """
    Build dataframes limited to top-5 selected features.
    """
    console.print("[STEP] Calculating Top-5 Feature DataFrames")

    train_df = state["data_frames"].get("train")
    test_df = state["data_frames"].get("test")
    if train_df is None or test_df is None:
        state["last_error"] = "train/test missing for calc_top5_features_node"
        return state

    prompt = promt_manager.get_promt("calc_top5_features.md")
    gigachat.ask(
        prompt
        + f"\nSELECTED_TOP5: {state['final_top5_features']}\n"
        + f"AVAILABLE_TRAIN_COLUMNS: {list(train_df.columns)}",
        use_history=False,
    )

    selected = state["final_top5_features"]
    usable = [c for c in selected if c in train_df.columns and c in test_df.columns]
    if not usable:
        state["last_error"] = "No selected top-5 features exist in both train/test."
        return state

    train_cols: list[str] = []
    test_cols: list[str] = []
    if "id" in train_df.columns:
        train_cols.append("id")
    train_cols.extend(usable)
    if "target" in train_df.columns:
        train_cols.append("target")

    if "id" in test_df.columns:
        test_cols.append("id")
    test_cols.extend(usable)

    state["top5_data_frames"] = {
        "train": train_df[train_cols].copy(),
        "test": test_df[test_cols].copy(),
    }
    return state


def save_dfs_node(state: AgentState) -> AgentState:
    """
    Save processed train/test dataframes to output/ directory.
    """
    console.print("[STEP] Saving Processed DataFrames")

    prompt = promt_manager.get_promt("save_dfs.md")
    state["save_feedback"] = gigachat.ask(
        prompt + f"\nTOP5_FEATURES: {state['final_top5_features']}",
        use_history=False,
    )

    output_dir = ROOT_DIR / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = state["top5_data_frames"] if state["top5_data_frames"] else state["data_frames"]
    train_df = frames.get("train")
    test_df = frames.get("test")
    if train_df is not None:
        train_df.to_csv(output_dir / "train.csv", index=False)
    if test_df is not None:
        test_df.to_csv(output_dir / "test.csv", index=False)

    return state



workflow = StateGraph(AgentState)
workflow.add_node("analyze", analyze_node)
workflow.add_node("preprocess", preprocess_node)
workflow.add_node("generate", generate_features_node)
workflow.add_node("execute", execute_node)
workflow.add_node("evaluate", evaluate_node)
workflow.add_node("exttract_final", exttract_final_node)
workflow.add_node("calc_top5_features", calc_top5_features_node)
workflow.add_node("save_dfs", save_dfs_node)
workflow.set_entry_point("analyze")
workflow.add_edge("analyze", "preprocess")
workflow.add_edge("preprocess", "generate")
workflow.add_edge("generate", "execute")
workflow.add_edge("execute", "evaluate")
workflow.add_edge("evaluate", "exttract_final")
workflow.add_edge("exttract_final", "calc_top5_features")
workflow.add_edge("calc_top5_features", "save_dfs")
workflow.add_edge("save_dfs", END)
app = workflow.compile()


if __name__ == "__main__":
    console.print("[bold magenta]Starting minimal baseline graph...[/bold magenta]")
    start_state: AgentState = {
        "data_frames": {},
        "data_summary": "",
        "preprocess_notes": "",
        "generated_code": "",
        "execute_result": {},
        "metrics": {},
        "iteration": 1,
        "pool": [],
        "last_error": "",
        "messages": [],
        "eval_feedback": "",
        "final_top5_features": [],
        "final_selection_reason": "",
        "top5_data_frames": {},
        "save_feedback": "",
    }
    final_state = app.invoke(start_state)
    console.print(f"[bold green]Done. Metrics:[/bold green] {final_state.get('metrics', {})}")
