from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, TypedDict

import pandas as pd
from catboost import CatBoostClassifier
from langgraph.graph import END, StateGraph
from rich.console import Console
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# Allow running as `python src/utils/graph.py` and `python -m src.utils.graph`.
if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from src.utils.code_exec_manager import CodeExecutor
from src.utils.data_manager import DataProfiler
from src.utils.gigachat_manager import GigaChatManager
from src.utils.promt_manager import PromtManager


console = Console()
ROOT_DIR = Path(__file__).resolve().parents[2]
PROMPTS_DIR = Path(__file__).resolve().parent / "promts"
DATA_DIR = ROOT_DIR / "data"

promt_manager = PromtManager(prompts_dir=PROMPTS_DIR)
gigachat = GigaChatManager()
data_profiler = DataProfiler(data_dir=DATA_DIR, head_rows=5)
executor = CodeExecutor()

CATBOOST_PARAMS = {
    "iterations": 300,
    "learning_rate": 0.05,
    "depth": 6,
    "l2_leaf_reg": 3,
    "random_seed": 42,
    "verbose": 0,
    "thread_count": 1,
    "eval_metric": "AUC",
    "auto_class_weights": "Balanced",
}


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
    analysis = gigachat.ask(_build_llm_input(prompt, context_text, state), use_history=False)
    _append_message(state, f"[ANALYZE]\n{analysis}")
    return state


def preprocess_node(state: AgentState) -> AgentState:
    console.print("[STEP] Preprocessing")

    # Minimal deterministic baseline preprocessing.
    for table_name, df in state["data_frames"].items():
        prepared = df.copy()
        object_cols = prepared.select_dtypes(include=["object"]).columns
        for col in object_cols:
            prepared[col] = prepared[col].fillna("__MISSING__")
        state["data_frames"][table_name] = prepared

    prompt = promt_manager.get_promt("preprocess.md")
    preprocess_notes = gigachat.ask(
        _build_llm_input(prompt, state["data_summary"], state),
        use_history=False,
    )
    state["preprocess_notes"] = preprocess_notes
    _append_message(state, f"[PREPROCESS]\n{preprocess_notes}")
    return state


def generate_features_node(state: AgentState) -> AgentState:
    console.print("[STEP] Generating Feature Code")

    prompt = promt_manager.get_promt("generate.md")
    generation_input = _build_llm_input(prompt, state["data_summary"], state)
    generated_code = gigachat.ask(generation_input, use_history=False)
    state["generated_code"] = generated_code
    _append_message(state, f"[GENERATE_CODE]\n{generated_code[:2000]}")
    return state


def execute_node(state: AgentState) -> AgentState:
    console.print("[STEP] Executing Generated Code")
    exec_result = executor.execute(state["generated_code"], state["data_frames"])
    if not exec_result["success"]:
        state["last_error"] = str(exec_result.get("error", "Unknown execution error"))
        _append_message(state, f"[EXECUTE] first try failed: {state['last_error']}")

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

    state["execute_result"] = exec_result
    if exec_result["success"]:
        state["data_frames"] = exec_result["dfs"]
        state["last_error"] = ""
        _append_message(state, "[EXECUTE] success")
    else:
        state["last_error"] = str(exec_result.get("error", "Unknown execution error"))
        _append_message(state, f"[EXECUTE] failed after retry: {state['last_error']}")
    return state


def evaluate_node(state: AgentState) -> AgentState:
    console.print("[STEP] Evaluating Baseline")

    train_df = state["data_frames"].get("train")
    if train_df is None or "target" not in train_df.columns:
        state["metrics"] = {"status": "skipped", "reason": "train/target missing"}
        _append_message(state, "[EVALUATE] skipped: train/target missing")
        return state

    feature_cols = [c for c in train_df.columns if c not in {"target", "id"}]
    if not feature_cols:
        state["metrics"] = {"status": "skipped", "reason": "no usable features"}
        _append_message(state, "[EVALUATE] skipped: no usable features")
        return state

    X = train_df[feature_cols].copy()
    y = train_df["target"].copy()

    try:
        cat_feature_names: list[str] = []
        for col in X.columns:
            if str(X[col].dtype) in {"object", "category"}:
                X[col] = X[col].astype(str).fillna("__MISSING__")
                cat_feature_names.append(col)
            else:
                X[col] = X[col].fillna(-999)

        X_train, X_valid, y_train, y_valid = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y if y.nunique() > 1 else None,
        )

        model = CatBoostClassifier(
            **CATBOOST_PARAMS,
            cat_features=cat_feature_names or None,
        )
        model.fit(X_train, y_train)
        valid_pred = model.predict_proba(X_valid)[:, 1]
        auc = float(roc_auc_score(y_valid, valid_pred))

        # Refit on full train to get feature importances for reporting.
        model.fit(X, y)
        feature_importance = model.get_feature_importance().tolist()
        top_features = sorted(
            zip(feature_cols, feature_importance),
            key=lambda x: x[1],
            reverse=True,
        )[:10]

        state["metrics"] = {
            "status": "ok",
            "model": "CatBoostClassifier",
            "auc": auc,
            "validation": "holdout_20pct",
            "feature_count": len(feature_cols),
            "top_features": top_features,
        }
        state["pool"].append(
            {
                "iteration": state["iteration"],
                "auc": auc,
                "feature_count": len(feature_cols),
                "features": [name for name, _ in top_features[:5]],
            }
        )
        _append_message(
            state,
            f"[EVALUATE] holdout_auc={auc:.5f}, "
            f"features={len(feature_cols)}",
        )
    except Exception as exc:
        state["metrics"] = {"status": "failed", "error": str(exc)}
        state["last_error"] = str(exc)
        _append_message(state, f"[EVALUATE] failed: {exc}")

    prompt = promt_manager.get_promt("evaluate.md")
    eval_feedback = gigachat.ask(
        _build_llm_input(prompt, f"METRICS: {state['metrics']}", state),
        use_history=False,
    )
    _append_message(state, f"[EVALUATE_LLM]\n{eval_feedback}")
    return state


workflow = StateGraph(AgentState)
workflow.add_node("analyze", analyze_node)
workflow.add_node("preprocess", preprocess_node)
workflow.add_node("generate", generate_features_node)
workflow.add_node("execute", execute_node)
workflow.add_node("evaluate", evaluate_node)
workflow.set_entry_point("analyze")
workflow.add_edge("analyze", "preprocess")
workflow.add_edge("preprocess", "generate")
workflow.add_edge("generate", "execute")
workflow.add_edge("execute", "evaluate")
workflow.add_edge("evaluate", END)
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
    }
    final_state = app.invoke(start_state)
    console.print(f"[bold green]Done. Metrics:[/bold green] {final_state.get('metrics', {})}")
