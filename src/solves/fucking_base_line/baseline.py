from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, TypedDict

import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from rich.console import Console
from sklearn.model_selection import train_test_split

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from src.utils.code_exec_manager import CodeExecutor
from src.utils.data_manager import DataProfiler
from src.utils.evaluate_manager import EvaluateManager
from src.utils.gigachat_manager import GigaChatManager
from src.utils.promt_manager import PromtManager


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "output"
PROMPTS_DIR = ROOT_DIR / "src" / "utils" / "baseline_promts"
MAX_ITERATIONS = 3
MAX_FINAL_FEATURES = 5
LLM_MAX_RETRIES = 3
LLM_RETRY_SLEEP_SEC = 2.0

console = Console()
prompt_manager = PromtManager(prompts_dir=PROMPTS_DIR)
gigachat = GigaChatManager(
    system_prompt=(
        "You are an elite tabular feature engineering agent. "
        "You reason carefully, avoid leakage, and produce practical outputs "
        "for CatBoost-based binary classification."
    )
)
data_profiler = DataProfiler(data_dir=DATA_DIR, head_rows=3)
executor = CodeExecutor()


class AgentState(TypedDict):
    data_frames: Dict[str, pd.DataFrame]
    source_frames: Dict[str, pd.DataFrame]
    feature_store: Dict[str, pd.DataFrame]
    original_columns: Dict[str, List[str]]
    data_summary: str
    relation_summary: str
    analysis_notes: str
    preprocess_notes: str
    iteration: int
    max_iterations: int
    candidate_plan: Dict[str, Any]
    candidate_code: str
    current_iteration_features: List[str]
    execution_result: Dict[str, Any]
    metrics: Dict[str, Any]
    pool: List[Dict[str, Any]]
    messages: List[str]
    reflection: str
    selected_top5: List[str]
    selection_reason: str
    final_code: str
    final_output_frames: Dict[str, pd.DataFrame]
    final_metrics: Dict[str, Any]
    save_feedback: str
    last_error: str
    start_time: float


def _append_message(state: AgentState, text: str) -> None:
    state["messages"].append(text)
    state["messages"] = state["messages"][-12:]


def _shorten(text: str, limit: int = 140) -> str:
    compact = " ".join(str(text).split())
    if len(compact) <= limit:
        return compact
    return f"{compact[: limit - 3]}..."


def _log_info(text: str) -> None:
    console.print(f"[cyan]{text}[/cyan]")


def _log_success(text: str) -> None:
    console.print(f"[green]{text}[/green]")


def _log_warn(text: str) -> None:
    console.print(f"[bold red]{text}[/bold red]")


def _clean_llm_text(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
    return cleaned.strip()


def _extract_json_payload(text: str) -> Any:
    cleaned = _clean_llm_text(text)
    if not cleaned:
        raise ValueError("Empty JSON payload")

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    start = min((idx for idx in [cleaned.find("{"), cleaned.find("[")] if idx != -1), default=-1)
    if start == -1:
        raise ValueError("No JSON object found in text")

    for end in range(len(cleaned), start, -1):
        chunk = cleaned[start:end].strip()
        try:
            return json.loads(chunk)
        except json.JSONDecodeError:
            continue

    raise ValueError("Could not parse JSON payload")


def _safe_llm(prompt_name: str, suffix: str, fallback: str = "", use_history: bool = False) -> str:
    prompt = prompt_manager.get_promt(prompt_name)
    full_prompt = f"{prompt}\n\n{suffix}".strip()
    _log_info(
        f"LLM `{prompt_name}` started: history={use_history}, prompt_chars={len(full_prompt)}."
    )
    last_issue = ""
    for attempt in range(1, LLM_MAX_RETRIES + 1):
        try:
            user_message = HumanMessage(content=full_prompt)
            if use_history:
                messages_to_send = gigachat.history + [user_message]
            else:
                messages_to_send = [SystemMessage(content=gigachat.system_prompt), user_message]
            response = gigachat.llm.invoke(messages_to_send)
            answer = str(response.content).strip()
            if not answer:
                last_issue = "empty response"
                _log_warn(
                    f"LLM `{prompt_name}` attempt {attempt}/{LLM_MAX_RETRIES} returned empty response."
                )
            elif answer.startswith("Error:"):
                last_issue = answer
                _log_warn(
                    f"LLM `{prompt_name}` attempt {attempt}/{LLM_MAX_RETRIES} returned error text "
                    f"`{_shorten(answer, 180)}`."
                )
            else:
                if use_history:
                    gigachat.history.append(user_message)
                    gigachat.history.append(AIMessage(content=answer))
                _log_success(
                    f"LLM `{prompt_name}` succeeded on attempt {attempt}/{LLM_MAX_RETRIES}: "
                    f"answer_chars={len(answer)}, preview=`{_shorten(answer, 120)}`."
                )
                return answer
        except Exception as exc:
            last_issue = str(exc)
            _log_warn(
                f"LLM `{prompt_name}` attempt {attempt}/{LLM_MAX_RETRIES} failed with "
                f"`{_shorten(last_issue, 220)}`."
            )
        if attempt < LLM_MAX_RETRIES:
            time.sleep(LLM_RETRY_SLEEP_SEC)

    if fallback:
        _log_warn(
            f"Fallback triggered in `{prompt_name}` after {LLM_MAX_RETRIES} attempts: "
            f"`{_shorten(last_issue, 220)}`."
        )
        return fallback

    _log_warn(
        f"LLM `{prompt_name}` failed without inline fallback after {LLM_MAX_RETRIES} attempts: "
        f"`{_shorten(last_issue, 220)}`."
    )
    return ""


def _fallback_candidate_plan(state: AgentState, reason: str) -> dict[str, Any]:
    _log_warn(
        f"Fallback candidate plan activated on iteration {state['iteration']}: {reason}"
    )
    iteration = state["iteration"]
    primary_id = _infer_primary_id(state)
    support_table, support_df = _find_support_table(state, primary_id)
    feature_specs: list[dict[str, Any]] = []

    if support_df is not None and {"pdays", "previous", "campaign", "poutcome", "age", "job", "education", "month", "day_of_week", "contact", "housing", "loan", "default", "euribor3m", "emp.var.rate"}.intersection(set(support_df.columns)):
        if iteration == 1:
            feature_specs = [
                {
                    "name": "ft_i1_has_prior_contact",
                    "type": "numeric",
                    "logic": "1 если ранее был контакт; иначе 0",
                },
                {
                    "name": "ft_i1_contact_pressure",
                    "type": "numeric",
                    "logic": "campaign / (previous + 1)",
                },
                {
                    "name": "ft_i1_prev_success_flag",
                    "type": "numeric",
                    "logic": "1 если poutcome == success; иначе 0",
                },
                {
                    "name": "ft_i1_contact_month",
                    "type": "categorical",
                    "logic": "категориальная комбинация contact и month",
                },
            ]
        elif iteration == 2:
            feature_specs = [
                {
                    "name": "ft_i2_credit_load_count",
                    "type": "numeric",
                    "logic": "число признаков из {default,housing,loan}, равных yes",
                },
                {
                    "name": "ft_i2_age_bucket",
                    "type": "categorical",
                    "logic": "возрастной бининг по десятилетиям",
                },
                {
                    "name": "ft_i2_job_education",
                    "type": "categorical",
                    "logic": "склейка job и education",
                },
                {
                    "name": "ft_i2_campaign_age_ratio",
                    "type": "numeric",
                    "logic": "campaign / max(age, 1)",
                },
            ]
        else:
            feature_specs = [
                {
                    "name": "ft_i3_macro_pressure",
                    "type": "numeric",
                    "logic": "euribor3m * emp.var.rate",
                },
                {
                    "name": "ft_i3_consumer_gap",
                    "type": "numeric",
                    "logic": "cons.price.idx - abs(cons.conf.idx)",
                },
                {
                    "name": "ft_i3_month_week_combo",
                    "type": "categorical",
                    "logic": "склейка month и day_of_week",
                },
                {
                    "name": "ft_i3_previous_campaign_volume",
                    "type": "numeric",
                    "logic": "previous * campaign",
                },
            ]
    else:
        train_df = state["data_frames"]["train"]
        numeric_cols = [
            col
            for col in train_df.columns
            if col not in state["original_columns"].get("train", []) and pd.api.types.is_numeric_dtype(train_df[col])
        ]
        object_cols = [
            col
            for col in train_df.columns
            if col not in state["original_columns"].get("train", []) and not pd.api.types.is_numeric_dtype(train_df[col])
        ]
        if not numeric_cols and support_df is not None:
            numeric_cols = [
                col for col in support_df.columns if col != primary_id and pd.api.types.is_numeric_dtype(support_df[col])
            ]
        if not object_cols and support_df is not None:
            object_cols = [
                col for col in support_df.columns if col != primary_id and not pd.api.types.is_numeric_dtype(support_df[col])
            ]
        first_num = numeric_cols[0] if numeric_cols else None
        second_num = numeric_cols[1] if len(numeric_cols) > 1 else first_num
        first_cat = object_cols[0] if object_cols else None
        second_cat = object_cols[1] if len(object_cols) > 1 else first_cat
        if first_num:
            feature_specs.append({"name": f"ft_i{iteration}_{first_num}_value", "type": "numeric", "logic": f"безопасно взять {first_num}"})
            feature_specs.append({"name": f"ft_i{iteration}_{first_num}_log1p", "type": "numeric", "logic": f"log1p(abs({first_num}))"})
        if first_num and second_num:
            feature_specs.append(
                {
                    "name": f"ft_i{iteration}_{first_num}_{second_num}_ratio",
                    "type": "numeric",
                    "logic": f"{first_num} / (abs({second_num}) + 1)",
                }
            )
        if first_cat:
            feature_specs.append({"name": f"ft_i{iteration}_{first_cat}_value", "type": "categorical", "logic": f"безопасно взять {first_cat} как категорию"})
        if first_cat and second_cat:
            feature_specs.append({"name": f"ft_i{iteration}_{first_cat}_{second_cat}_combo", "type": "categorical", "logic": f"склеить {first_cat} и {second_cat}"})

    return {
        "strategy_name": f"fallback_iteration_{iteration}",
        "goal": "Сформировать устойчивый набор признаков для CatBoost без утечки таргета.",
        "primary_table": "train/test",
        "support_tables": [support_table] if support_table else [],
        "candidate_features": feature_specs[:5],
        "notes": "Fallback-план используется, если LLM не вернул корректный JSON.",
    }


def _fallback_feature_code(state: AgentState, reason: str) -> str:
    _log_warn(
        f"Fallback feature code activated on iteration {state['iteration']}: {reason}"
    )
    iteration = state["iteration"]
    primary_id = _infer_primary_id(state)
    support_table, support_df = _find_support_table(state, primary_id)
    if support_df is None:
        feature_lines = [
            f'for _df_name in ["train", "test"]:',
            f'    _base = dfs[_df_name].copy()',
            f'    _numeric_cols = [col for col in _base.columns if col not in {state["original_columns"].get("train", [])!r} and pd.api.types.is_numeric_dtype(_base[col])]',
            f'    _object_cols = [col for col in _base.columns if col not in {state["original_columns"].get("train", [])!r} and not pd.api.types.is_numeric_dtype(_base[col])]',
            f'    if _numeric_cols:',
            f'        _num = _numeric_cols[0]',
            f'        _base["ft_i{iteration}_primary_num"] = _base[_num].fillna(0)',
            f'        _base["ft_i{iteration}_primary_num_log1p"] = np.log1p(_base[_num].abs().fillna(0))',
            f'    if len(_numeric_cols) > 1:',
            f'        _base["ft_i{iteration}_num_ratio"] = _base[_numeric_cols[0]].fillna(0) / (_base[_numeric_cols[1]].abs().fillna(0) + 1)',
            f'    if _object_cols:',
            f'        _base["ft_i{iteration}_primary_cat"] = _base[_object_cols[0]].fillna("__MISSING__").astype(str)',
            f'    dfs[_df_name] = _base',
        ]
        return "\n".join(feature_lines)

    available_cols = set(support_df.columns)
    feature_lines = [
        f'_primary_id = "{primary_id}"',
        f'_support_name = "{support_table}"',
        f'_source = dfs[_support_name].copy()',
        f'_feature_cols = []',
        'for _reserved in ["", None]:',
        '    pass',
    ]

    def add_feature(name: str, expression: str) -> None:
        feature_lines.append(f'_source["{name}"] = {expression}')
        feature_lines.append(f'_feature_cols.append("{name}")')

    if iteration == 1:
        if "pdays" in available_cols or "previous" in available_cols:
            add_feature(
                "ft_i1_has_prior_contact",
                '(((_source["pdays"].fillna(999) != 999) if "pdays" in _source.columns else False) | ((_source["previous"].fillna(0) > 0) if "previous" in _source.columns else False)).astype(int)',
            )
        if {"campaign", "previous"}.issubset(available_cols):
            add_feature("ft_i1_contact_pressure", '_source["campaign"].fillna(0) / (_source["previous"].fillna(0) + 1.0)')
        if "poutcome" in available_cols:
            add_feature("ft_i1_prev_success_flag", '(_source["poutcome"].fillna("__MISSING__").astype(str) == "success").astype(int)')
        if {"contact", "month"}.issubset(available_cols):
            add_feature("ft_i1_contact_month", '_source["contact"].fillna("__MISSING__").astype(str) + "__" + _source["month"].fillna("__MISSING__").astype(str)')
    elif iteration == 2:
        if {"default", "housing", "loan"}.intersection(available_cols):
            add_feature(
                "ft_i2_credit_load_count",
                '(((_source["default"].fillna("no").astype(str) == "yes").astype(int) if "default" in _source.columns else 0) + ((_source["housing"].fillna("no").astype(str) == "yes").astype(int) if "housing" in _source.columns else 0) + ((_source["loan"].fillna("no").astype(str) == "yes").astype(int) if "loan" in _source.columns else 0))',
            )
        if "age" in available_cols:
            add_feature("ft_i2_age_bucket", '((_source["age"].fillna(-1) // 10) * 10).astype(int).astype(str)')
        if {"job", "education"}.issubset(available_cols):
            add_feature("ft_i2_job_education", '_source["job"].fillna("__MISSING__").astype(str) + "__" + _source["education"].fillna("__MISSING__").astype(str)')
        if {"campaign", "age"}.issubset(available_cols):
            add_feature("ft_i2_campaign_age_ratio", '_source["campaign"].fillna(0) / _source["age"].fillna(1).clip(lower=1)')
    else:
        if {"euribor3m", "emp.var.rate"}.issubset(available_cols):
            add_feature("ft_i3_macro_pressure", '_source["euribor3m"].fillna(0) * _source["emp.var.rate"].fillna(0)')
        if {"cons.price.idx", "cons.conf.idx"}.issubset(available_cols):
            add_feature("ft_i3_consumer_gap", '_source["cons.price.idx"].fillna(0) - _source["cons.conf.idx"].fillna(0).abs()')
        if {"month", "day_of_week"}.issubset(available_cols):
            add_feature("ft_i3_month_week_combo", '_source["month"].fillna("__MISSING__").astype(str) + "__" + _source["day_of_week"].fillna("__MISSING__").astype(str)')
        if {"previous", "campaign"}.issubset(available_cols):
            add_feature("ft_i3_previous_campaign_volume", '_source["previous"].fillna(0) * _source["campaign"].fillna(0)')

    feature_lines.extend(
        [
            '_feature_cols = [col for col in _feature_cols if col in _source.columns]',
            '_features = _source[[_primary_id] + _feature_cols].copy()',
            'for _df_name in ["train", "test"]:',
            '    _base = dfs[_df_name].copy()',
            '    _drop_cols = [col for col in _feature_cols if col in _base.columns]',
            '    if _drop_cols:',
            '        _base = _base.drop(columns=_drop_cols)',
            '    dfs[_df_name] = _base.merge(_features, on=_primary_id, how="left", sort=False)',
        ]
    )
    return "\n".join(feature_lines)


def _fallback_final_selection(state: AgentState, reason: str) -> list[str]:
    _log_warn(f"Fallback final selection activated: {reason}")
    feature_scores: dict[str, float] = {}
    for item in state["pool"]:
        auc = float(item.get("auc", 0.0) or 0.0)
        importance_map = item.get("importance_map", {})
        for feature_name, importance in importance_map.items():
            score = float(importance) * max(auc, 0.01)
            feature_scores[feature_name] = max(feature_scores.get(feature_name, 0.0), score)

    available = _feature_columns(state)
    ranked = [name for name, _ in sorted(feature_scores.items(), key=lambda x: x[1], reverse=True) if name in available]
    if ranked:
        return ranked[:MAX_FINAL_FEATURES]
    return available[:MAX_FINAL_FEATURES]


def _fallback_final_code(state: AgentState, reason: str) -> str:
    _log_warn(f"Fallback final dataset code activated: {reason}")
    train_columns = state["original_columns"].get("train", []) + state["selected_top5"]
    test_columns = state["original_columns"].get("test", []) + state["selected_top5"]
    return "\n".join(
        [
            f'_train_cols = {train_columns!r}',
            f'_test_cols = {test_columns!r}',
            'dfs["train_output"] = dfs["train"][_train_cols].copy()',
            'dfs["test_output"] = dfs["test"][_test_cols].copy()',
        ]
    )

def _series_values_preview(series: pd.Series, limit: int = 5) -> list[str]:
    unique_values = series.dropna().astype(str).unique().tolist()
    return unique_values[:limit]


def _table_context(table_name: str, df: pd.DataFrame) -> str:
    numeric_cols = [str(col) for col in df.select_dtypes(include=["number", "bool"]).columns]
    object_cols = [str(col) for col in df.select_dtypes(exclude=["number", "bool"]).columns]
    lines = [
        f"Таблица `{table_name}`: shape={df.shape}",
        f"- columns: {list(map(str, df.columns))}",
        f"- numeric_columns: {numeric_cols[:20]}",
        f"- categorical_like_columns: {object_cols[:20]}",
        f"- head_markdown:\n{df.head(3).to_markdown(index=False)}",
    ]
    for col in list(df.columns)[: min(6, len(df.columns))]:
        preview = _series_values_preview(df[col])
        lines.append(f"- sample_values[{col}]={preview}")
    return "\n".join(lines)


def _build_relation_summary(dfs: dict[str, pd.DataFrame]) -> str:
    table_names = list(dfs.keys())
    lines: list[str] = []
    for left_idx, left_name in enumerate(table_names):
        left_df = dfs[left_name]
        for right_name in table_names[left_idx + 1 :]:
            right_df = dfs[right_name]
            common = [col for col in left_df.columns if col in right_df.columns]
            if not common:
                continue
            for col in common:
                left_unique = bool(left_df[col].isna().sum() == 0 and left_df[col].is_unique)
                right_unique = bool(right_df[col].isna().sum() == 0 and right_df[col].is_unique)
                lines.append(
                    f"- {left_name}.{col} <-> {right_name}.{col} | "
                    f"left_unique={left_unique}, right_unique={right_unique}"
                )
    return "\n".join(lines) if lines else "Явные общие ключи между таблицами не найдены."


def _build_data_summary(dfs: dict[str, pd.DataFrame]) -> str:
    readme_text = data_profiler.load_readme()
    parts = [
        "### README",
        readme_text if readme_text else "(readme.txt не найден)",
        "\n### Table Summary",
    ]
    for table_name, df in dfs.items():
        parts.append(_table_context(table_name, df))

    if "train" in dfs and "target" in dfs["train"].columns:
        target_rate = float(dfs["train"]["target"].mean())
        parts.append(f"\n### Train target mean\n- target_mean={target_rate:.6f}")

    parts.append("\n### Inferred Relations")
    parts.append(_build_relation_summary(dfs))
    return "\n".join(parts).strip()


def _infer_primary_id(state: AgentState) -> str:
    train_cols = set(state["original_columns"].get("train", []))
    test_cols = set(state["original_columns"].get("test", []))
    common = list(train_cols & test_cols)
    preferred = ["client_id", "id", "user_id", "customer_id", "account_id"]
    for candidate in preferred:
        if candidate in common:
            return candidate
    for candidate in common:
        if candidate != "target":
            return candidate
    return "id"


def _feature_columns(state: AgentState) -> list[str]:
    train_df = state["data_frames"].get("train")
    test_df = state["data_frames"].get("test")
    if train_df is None or test_df is None:
        return []
    reserved = set(state["original_columns"].get("train", [])) | set(state["original_columns"].get("test", []))
    return [
        col
        for col in train_df.columns
        if col in test_df.columns and col not in reserved
    ]


def _pool_summary(state: AgentState) -> str:
    if not state["pool"]:
        return "История кандидатов пока пуста."
    summary_lines: list[str] = []
    for item in state["pool"]:
        summary_lines.append(
            json.dumps(
                {
                    "iteration": item.get("iteration"),
                    "features": item.get("features", []),
                    "auc": item.get("auc"),
                    "status": item.get("status"),
                    "strategy_name": item.get("strategy_name"),
                },
                ensure_ascii=False,
            )
        )
    return "\n".join(summary_lines)


def _normalize_category_columns(dfs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    normalized: dict[str, pd.DataFrame] = {}
    for table_name, df in dfs.items():
        prepared = df.copy()
        for col in prepared.columns:
            if isinstance(prepared[col].dtype, pd.CategoricalDtype):
                prepared[col] = prepared[col].astype(str).replace("nan", "__MISSING__")
        normalized[table_name] = prepared
    return normalized


def _find_support_table(state: AgentState, primary_id: str) -> tuple[str | None, pd.DataFrame | None]:
    for table_name, df in state["data_frames"].items():
        if table_name in {"train", "test"}:
            continue
        if primary_id in df.columns:
            return table_name, df
    return None, None


def _get_evaluate_manager(state: AgentState) -> EvaluateManager:
    return EvaluateManager(
        target_column="target",
        id_column=_infer_primary_id(state),
    )


def _initialize_feature_store(state: AgentState) -> Dict[str, pd.DataFrame]:
    primary_id = _infer_primary_id(state)
    source_frames = state["source_frames"]
    store: Dict[str, pd.DataFrame] = {}
    for split_name in ["train", "test"]:
        split_df = source_frames.get(split_name)
        if split_df is None:
            store[split_name] = pd.DataFrame()
            continue
        if primary_id in split_df.columns:
            store[split_name] = split_df[[primary_id]].copy()
        else:
            store[split_name] = pd.DataFrame(index=split_df.index)
    return store


def _refresh_data_frames_from_store(state: AgentState) -> None:
    primary_id = _infer_primary_id(state)
    refreshed: Dict[str, pd.DataFrame] = {}
    for table_name, source_df in state["source_frames"].items():
        base = source_df.copy()
        if table_name in {"train", "test"}:
            store_df = state["feature_store"].get(table_name)
            if (
                store_df is not None
                and not store_df.empty
                and primary_id in base.columns
                and primary_id in store_df.columns
            ):
                feature_cols = [
                    col for col in store_df.columns if col != primary_id and col not in base.columns
                ]
                if feature_cols:
                    base = base.merge(
                        store_df[[primary_id] + feature_cols],
                        on=primary_id,
                        how="left",
                        sort=False,
                    )
        refreshed[table_name] = base
    state["data_frames"] = refreshed


def _update_feature_store(
    state: AgentState,
    result_dfs: dict[str, pd.DataFrame],
    created_features: list[str],
) -> None:
    primary_id = _infer_primary_id(state)
    for split_name in ["train", "test"]:
        result_df = result_dfs.get(split_name)
        if result_df is None or primary_id not in result_df.columns:
            continue
        feature_cols = [col for col in created_features if col in result_df.columns]
        if not feature_cols:
            continue
        new_feature_block = result_df[[primary_id] + feature_cols].copy()
        current_store = state["feature_store"].get(split_name)
        if current_store is None or current_store.empty:
            state["feature_store"][split_name] = new_feature_block
            continue
        keep_cols = [col for col in current_store.columns if col not in feature_cols]
        state["feature_store"][split_name] = current_store[keep_cols].merge(
            new_feature_block,
            on=primary_id,
            how="left",
            sort=False,
        )


def _build_execution_context_code(state: AgentState) -> str:
    context_payload = {
        "PRIMARY_ID": _infer_primary_id(state),
        "CURRENT_ITERATION": state["iteration"],
        "CURRENT_FEATURES": _feature_columns(state),
        "SELECTED_TOP5": state.get("selected_top5", []),
        "ORIGINAL_TRAIN_COLUMNS": state["original_columns"].get("train", []),
        "ORIGINAL_TEST_COLUMNS": state["original_columns"].get("test", []),
    }
    lines: list[str] = []
    for key, value in context_payload.items():
        lines.append(f"{key} = {value!r}")
    return "\n".join(lines)


def _execute_generated_code(state: AgentState, code: str) -> dict[str, Any]:
    wrapped_code = f"{_build_execution_context_code(state)}\n\n{code}".strip()
    return executor.execute(wrapped_code, state["data_frames"])


def _evaluate_train_frame(state: AgentState, train_df: pd.DataFrame) -> dict[str, Any]:
    feature_cols = [
        col for col in train_df.columns if col not in {_infer_primary_id(state), "target"}
    ]
    if not feature_cols or "target" not in train_df.columns:
        return {"status": "failed", "reason": "no usable features or missing target"}
    y = train_df["target"]
    train_part, val_part = train_test_split(
        train_df,
        test_size=0.2,
        random_state=42,
        stratify=y if y.nunique() > 1 else None,
    )
    result = _get_evaluate_manager(state).evaluate(train_part, val_part)
    importance_map = dict(result.details.get("top_features", {}))
    return {
        "status": "ok",
        "auc": float(result.roc_auc),
        "gini": float(result.gini),
        "primary_score": float(result.primary_score),
        "feature_count": int(result.details.get("n_features", len(feature_cols))),
        "train_rows": int(result.details.get("train_rows", len(train_part))),
        "val_rows": int(result.details.get("test_rows", len(val_part))),
        "top_features": list(importance_map.items())[:20],
        "importance_map": importance_map,
    }


def _auto_materialize_support_features(
    state: AgentState,
    result_dfs: dict[str, pd.DataFrame],
    before_columns: dict[str, set[str]],
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    primary_id = _infer_primary_id(state)
    if primary_id not in result_dfs.get("train", pd.DataFrame()).columns:
        return result_dfs, []
    if primary_id not in result_dfs.get("test", pd.DataFrame()).columns:
        return result_dfs, []

    materialized_features: list[str] = []
    updated_dfs = {name: df.copy() for name, df in result_dfs.items()}
    for table_name, df in updated_dfs.items():
        if table_name in {"train", "test"} or primary_id not in df.columns:
            continue
        new_cols = [
            col
            for col in df.columns
            if col not in before_columns.get(table_name, set()) and col != primary_id
        ]
        if not new_cols:
            continue
        lookup = df[[primary_id] + new_cols].copy()
        for split_name in ["train", "test"]:
            base = updated_dfs[split_name].copy()
            drop_cols = [col for col in new_cols if col in base.columns]
            if drop_cols:
                base = base.drop(columns=drop_cols)
            updated_dfs[split_name] = base.merge(
                lookup,
                on=primary_id,
                how="left",
                sort=False,
            )
        materialized_features.extend(new_cols)

    return updated_dfs, sorted(set(materialized_features))




def load_context_node(state: AgentState) -> AgentState:
    console.print("[bold magenta][1/11] Loading context[/bold magenta]")
    dfs = data_profiler.load_all_csv()
    state["data_frames"] = dfs
    state["source_frames"] = {
        table_name: df.copy() for table_name, df in dfs.items()
    }
    table_shapes = {name: df.shape for name, df in dfs.items()}
    state["original_columns"] = {
        "train": list(dfs.get("train", pd.DataFrame()).columns),
        "test": list(dfs.get("test", pd.DataFrame()).columns),
    }
    state["relation_summary"] = _build_relation_summary(dfs)
    state["data_summary"] = _build_data_summary(dfs)
    _log_info(f"Loaded tables: {list(dfs.keys())}")
    _log_info(f"Table shapes: {table_shapes}")
    _log_info(f"Inferred primary id candidate: `{_infer_primary_id(state)}`")
    _append_message(state, "Загружены таблицы и построен базовый контекст данных.")
    return state


def analyze_data_node(state: AgentState) -> AgentState:
    console.print("[bold magenta][2/11] Analyzing data[/bold magenta]")
    fallback = (
        "Данные представляют задачу бинарной классификации с train/test и дополнительными таблицами. "
        "Нужно искать общие ключи, безопасные join/agg, категориальные комбинации, числовые ratio и признаки прошлых контактов."
    )
    response = _safe_llm(
        "analyze.md",
        f"DATA_CONTEXT:\n{state['data_summary']}\n\nRELATIONS:\n{state['relation_summary']}",
        fallback=fallback,
    )
    state["analysis_notes"] = response or fallback
    _log_success(f"Analysis summary: {_shorten(state['analysis_notes'], 220)}")
    _append_message(state, f"Анализ данных завершён. Ключевая идея: {state['analysis_notes'][:180]}")
    return state


def preprocess_data_node(state: AgentState) -> AgentState:
    console.print("[bold magenta][3/11] Preprocessing data[/bold magenta]")
    cleaned_dfs: dict[str, pd.DataFrame] = {}
    dropped_columns: dict[str, list[str]] = {}
    for table_name, df in state["data_frames"].items():
        prepared = df.copy()
        if table_name not in {"train", "test"}:
            drop_cols = [
                col
                for col in prepared.columns
                if not str(col).strip() or str(col).lower().startswith("unnamed:")
            ]
            if drop_cols:
                prepared = prepared.drop(columns=drop_cols)
                dropped_columns[table_name] = list(map(str, drop_cols))
        object_cols = prepared.select_dtypes(include=["object"]).columns
        for col in object_cols:
            prepared[col] = prepared[col].fillna("__MISSING__").astype(str)
        numeric_cols = prepared.select_dtypes(include=["number", "bool"]).columns
        for col in numeric_cols:
            prepared[col] = prepared[col].replace([float("inf"), float("-inf")], pd.NA)
        cleaned_dfs[table_name] = prepared

    state["data_frames"] = cleaned_dfs
    state["source_frames"] = {
        table_name: df.copy() for table_name, df in cleaned_dfs.items()
    }
    state["feature_store"] = _initialize_feature_store(state)
    _refresh_data_frames_from_store(state)
    state["relation_summary"] = _build_relation_summary(state["source_frames"])
    state["data_summary"] = _build_data_summary(state["source_frames"])
    if dropped_columns:
        _log_info(f"Dropped technical columns during preprocessing: {dropped_columns}")
    else:
        _log_info("No technical columns were dropped during preprocessing.")
    fallback = (
        "Выполнена безопасная предобработка: пропуски в категориальных колонках заполнены, "
        "служебные unnamed-колонки в вспомогательных таблицах удалены, числовые бесконечности заменены на NA."
    )
    response = _safe_llm(
        "preprocess.md",
        f"DATA_CONTEXT:\n{state['data_summary']}\n\nANALYSIS_NOTES:\n{state['analysis_notes']}",
        fallback=fallback,
    )
    state["preprocess_notes"] = response or fallback
    _log_success(f"Preprocess notes: {_shorten(state['preprocess_notes'], 220)}")
    _append_message(state, f"Предобработка выполнена. {state['preprocess_notes'][:180]}")
    return state


def propose_features_node(state: AgentState) -> AgentState:
    console.print(
        f"[bold magenta][4/11] Proposing features for iteration {state['iteration']}[/bold magenta]"
    )
    response = _safe_llm(
        "propose_features.md",
        (
            f"ITERATION: {state['iteration']}\n"
            f"MAX_ITERATIONS: {state['max_iterations']}\n\n"
            f"DATA_CONTEXT:\n{state['data_summary']}\n\n"
            f"ANALYSIS_NOTES:\n{state['analysis_notes']}\n\n"
            f"PREPROCESS_NOTES:\n{state['preprocess_notes']}\n\n"
            f"POOL_HISTORY:\n{_pool_summary(state)}\n\n"
            f"RECENT_MESSAGES:\n{state['messages'][-6:]}"
        ),
    )
    try:
        if not response:
            raise ValueError("Empty response from propose_features LLM call")
        parsed = _extract_json_payload(response)
        if not isinstance(parsed, dict):
            raise ValueError("Candidate plan must be a JSON object")
        state["candidate_plan"] = parsed
    except Exception as exc:
        state["candidate_plan"] = _fallback_candidate_plan(
            state,
            reason=f"propose_features parse/use failure: {_shorten(str(exc), 220)}",
        )
    _log_success(
        f"Iteration {state['iteration']} strategy: `{state['candidate_plan'].get('strategy_name', 'unknown')}`, "
        f"candidate_count={len(state['candidate_plan'].get('candidate_features', []))}."
    )
    _append_message(
        state,
        f"Итерация {state['iteration']}: выбрана стратегия {state['candidate_plan'].get('strategy_name', 'unknown')}.",
    )
    return state


def generate_feature_code_node(state: AgentState) -> AgentState:
    console.print(
        f"[bold magenta][5/11] Generating feature code for iteration {state['iteration']}[/bold magenta]"
    )
    response = _safe_llm(
        "generate_feature_code.md",
        (
            f"ITERATION: {state['iteration']}\n"
            f"PRIMARY_ID: {_infer_primary_id(state)}\n"
            "EXECUTION_CONTEXT_VARS: PRIMARY_ID, CURRENT_ITERATION, CURRENT_FEATURES, "
            "ORIGINAL_TRAIN_COLUMNS, ORIGINAL_TEST_COLUMNS\n"
            f"DATA_CONTEXT:\n{state['data_summary']}\n\n"
            f"RELATIONS:\n{state['relation_summary']}\n\n"
            f"CANDIDATE_PLAN_JSON:\n{json.dumps(state['candidate_plan'], ensure_ascii=False, indent=2)}\n\n"
            f"CURRENT_FEATURES:\n{_feature_columns(state)}"
        ),
    )
    cleaned = _clean_llm_text(response)
    if cleaned:
        state["candidate_code"] = cleaned
    else:
        state["candidate_code"] = _fallback_feature_code(
            state,
            reason="generate_feature_code returned empty or unusable code",
        )
    _log_info(
        f"Iteration {state['iteration']} generated code chars={len(state['candidate_code'])}, "
        f"preview=`{_shorten(state['candidate_code'], 160)}`."
    )
    return state


def _attempt_execution_with_repairs(state: AgentState) -> tuple[dict[str, Any], list[str], str]:
    code = state["candidate_code"]
    error_text = ""
    for attempt in range(3):
        _log_info(
            f"Iteration {state['iteration']} execution attempt {attempt + 1}/3 started."
        )
        before_columns = {
            table_name: set(df.columns) for table_name, df in state["data_frames"].items()
        }
        before_train = set(state["data_frames"]["train"].columns)
        before_test = set(state["data_frames"]["test"].columns)
        exec_result = _execute_generated_code(state, code)
        if exec_result["success"]:
            result_dfs = exec_result["dfs"]
            added_train = set(result_dfs["train"].columns) - before_train
            added_test = set(result_dfs["test"].columns) - before_test
            common_new = sorted(added_train & added_test)
            if common_new:
                _log_success(
                    f"Iteration {state['iteration']} execution succeeded on attempt {attempt + 1}: "
                    f"new_features={common_new}"
                )
                return exec_result, common_new, code
            auto_result_dfs, auto_features = _auto_materialize_support_features(
                state,
                result_dfs,
                before_columns,
            )
            if auto_features:
                _log_success(
                    f"Iteration {state['iteration']} auto-materialized support-table features: "
                    f"{auto_features}"
                )
                return {
                    "success": True,
                    "dfs": auto_result_dfs,
                    "error": None,
                }, auto_features, code
            error_text = "Код выполнился, но не создал общих новых признаков в train/test."
        else:
            error_text = str(exec_result.get("error", "Unknown execution error"))
        _log_warn(
            f"Iteration {state['iteration']} execution attempt {attempt + 1} failed: "
            f"{_shorten(error_text, 220)}"
        )

        repaired_code = _safe_llm(
            "repair_feature_code.md",
            (
                f"ITERATION: {state['iteration']}\n"
                "EXECUTION_CONTEXT_VARS: PRIMARY_ID, CURRENT_ITERATION, CURRENT_FEATURES, "
                "ORIGINAL_TRAIN_COLUMNS, ORIGINAL_TEST_COLUMNS\n"
                f"DATA_CONTEXT:\n{state['data_summary']}\n\n"
                f"CANDIDATE_PLAN_JSON:\n{json.dumps(state['candidate_plan'], ensure_ascii=False, indent=2)}\n\n"
                f"BROKEN_CODE:\n{code}\n\n"
                f"EXECUTION_ERROR:\n{error_text}\n\n"
                f"CURRENT_FEATURES:\n{_feature_columns(state)}"
            ),
        )
        cleaned_repair = _clean_llm_text(repaired_code)
        if cleaned_repair:
            code = cleaned_repair
            _log_info(
                f"Iteration {state['iteration']} received repaired code, chars={len(code)}."
            )
        else:
            code = _fallback_feature_code(
                state,
                reason=f"repair_feature_code returned empty after execution error `{_shorten(error_text, 180)}`",
            )

    failed_result = {
        "success": False,
        "dfs": state["data_frames"],
        "error": error_text or "Execution failed after retries.",
    }
    return failed_result, [], code


def execute_feature_code_node(state: AgentState) -> AgentState:
    console.print(
        f"[bold magenta][6/11] Executing feature code for iteration {state['iteration']}[/bold magenta]"
    )
    exec_result, created_features, resolved_code = _attempt_execution_with_repairs(state)
    state["candidate_code"] = resolved_code
    state["execution_result"] = exec_result
    state["current_iteration_features"] = created_features
    if exec_result["success"]:
        normalized_dfs = _normalize_category_columns(exec_result["dfs"])
        _update_feature_store(state, normalized_dfs, created_features)
        _refresh_data_frames_from_store(state)
        state["last_error"] = ""
        _log_success(
            f"Iteration {state['iteration']} committed features: {created_features}; "
            f"total_available_features={len(_feature_columns(state))}"
        )
        _append_message(
            state,
            f"Итерация {state['iteration']}: успешно добавлены признаки {created_features}.",
        )
    else:
        state["last_error"] = str(exec_result.get("error", "Execution failed"))
        _log_warn(
            f"Iteration {state['iteration']} execution failed after retries: "
            f"{_shorten(state['last_error'], 220)}"
        )
        _append_message(
            state,
            f"Итерация {state['iteration']}: ошибка исполнения {state['last_error']}.",
        )
    return state


def evaluate_candidate_node(state: AgentState) -> AgentState:
    console.print(
        f"[bold magenta][7/11] Evaluating iteration {state['iteration']}[/bold magenta]"
    )
    train_df = state["data_frames"].get("train")
    if train_df is None or "target" not in train_df.columns:
        state["metrics"] = {"status": "failed", "reason": "train or target missing"}
        _log_warn("Evaluation skipped: train dataframe or target column is missing.")
        return state

    feature_cols = _feature_columns(state)
    _log_info(
        f"Iteration {state['iteration']} evaluation input: feature_count={len(feature_cols)}, "
        f"train_rows={len(train_df)}."
    )
    if not state["execution_result"].get("success"):
        state["metrics"] = {
            "status": "failed",
            "reason": state["last_error"] or "execution failed",
            "feature_count": len(feature_cols),
        }
    elif not feature_cols:
        state["metrics"] = {"status": "failed", "reason": "no generated features"}
    else:
        y = train_df["target"]
        state["metrics"] = _evaluate_train_frame(state, train_df)
        importance_map = dict(state["metrics"].get("importance_map", {}))
        _log_success(
            f"Iteration {state['iteration']} metrics: auc={state['metrics']['auc']:.6f}, "
            f"gini={state['metrics']['gini']:.6f}, top_features={list(importance_map)[:5]}"
        )
    if state["metrics"].get("status") != "ok":
        _log_warn(
            f"Iteration {state['iteration']} evaluation result is non-ok: "
            f"{_shorten(json.dumps(state['metrics'], ensure_ascii=False, default=str), 220)}"
        )

    pool_item = {
        "iteration": state["iteration"],
        "strategy_name": state["candidate_plan"].get("strategy_name", f"iteration_{state['iteration']}"),
        "features": state["current_iteration_features"],
        "status": state["metrics"].get("status", "unknown"),
        "auc": state["metrics"].get("auc"),
        "metrics": state["metrics"],
        "importance_map": state["metrics"].get("importance_map", {}),
        "candidate_plan": state["candidate_plan"],
        "candidate_code": state["candidate_code"],
    }
    state["pool"].append(pool_item)
    _append_message(
        state,
        f"Итерация {state['iteration']}: метрики {json.dumps(state['metrics'], ensure_ascii=False, default=str)[:220]}",
    )
    return state


def reflect_and_route_node(state: AgentState) -> AgentState:
    console.print(
        f"[bold magenta][8/11] Reflecting on iteration {state['iteration']}[/bold magenta]"
    )
    fallback = (
        "Сохраняй удачные признаки, избегай дубликатов, в следующей итерации ищи другой тип сигнала: "
        "если сейчас были поведенческие признаки, переключись на демографические, макроэкономические или interaction-признаки."
    )
    response = _safe_llm(
        "reflect_iteration.md",
        (
            f"ITERATION: {state['iteration']}\n"
            f"MAX_ITERATIONS: {state['max_iterations']}\n\n"
            f"CANDIDATE_PLAN_JSON:\n{json.dumps(state['candidate_plan'], ensure_ascii=False, indent=2)}\n\n"
            f"CREATED_FEATURES:\n{state['current_iteration_features']}\n\n"
            f"METRICS_JSON:\n{json.dumps(state['metrics'], ensure_ascii=False, indent=2, default=str)}\n\n"
            f"POOL_HISTORY:\n{_pool_summary(state)}"
        ),
        fallback=fallback,
    )
    state["reflection"] = response or fallback
    _log_info(f"Iteration {state['iteration']} reflection: {_shorten(state['reflection'], 220)}")
    _append_message(
        state,
        f"Итерация {state['iteration']}: рефлексия завершена. {state['reflection'][:180]}",
    )
    if state["iteration"] < state["max_iterations"]:
        state["iteration"] += 1
    return state


def route_after_reflection(state: AgentState) -> str:
    if state["iteration"] <= state["max_iterations"] and len(state["pool"]) < state["max_iterations"]:
        _log_info(
            f"Routing after reflection: next node is `propose_features` "
            f"(iteration={state['iteration']}, pool_size={len(state['pool'])})."
        )
        return "propose_features"
    _log_info(
        f"Routing after reflection: next node is `select_top5` "
        f"(iteration={state['iteration']}, pool_size={len(state['pool'])})."
    )
    return "select_top5"


def select_top5_node(state: AgentState) -> AgentState:
    console.print("[bold magenta][9/11] Selecting final top-5 features[/bold magenta]")
    _log_info(
        f"Selecting top-5 from {len(_feature_columns(state))} available generated features."
    )
    response = _safe_llm(
        "select_top5.md",
        (
            f"AVAILABLE_FEATURES:\n{_feature_columns(state)}\n\n"
            f"POOL_HISTORY:\n{json.dumps(state['pool'], ensure_ascii=False, indent=2, default=str)}\n\n"
            f"MESSAGES:\n{state['messages'][-8:]}\n\n"
            f"MAX_FINAL_FEATURES: {MAX_FINAL_FEATURES}"
        ),
    )
    try:
        if not response:
            raise ValueError("Empty response from select_top5 LLM call")
        parsed = _extract_json_payload(response)
        selected = parsed.get("selected_top5", [])
        reason = parsed.get("selection_reason", "")
        if not isinstance(selected, list):
            raise ValueError("selected_top5 must be a list")
        available = set(_feature_columns(state))
        filtered = [str(name) for name in selected if str(name) in available]
        if not filtered:
            raise ValueError("No selected features available in data")
        state["selected_top5"] = filtered[:MAX_FINAL_FEATURES]
        state["selection_reason"] = str(reason)
    except Exception as exc:
        state["selected_top5"] = _fallback_final_selection(
            state,
            reason=f"select_top5 parse/use failure: {_shorten(str(exc), 220)}",
        )[:MAX_FINAL_FEATURES]
        state["selection_reason"] = "Fallback feature selection used."
    _log_success(
        f"Selected final features: {state['selected_top5']}; reason=`{_shorten(state['selection_reason'], 180)}`"
    )

    _append_message(state, f"Финально выбраны признаки: {state['selected_top5']}")
    return state


def generate_final_dataset_code_node(state: AgentState) -> AgentState:
    console.print("[bold magenta][10/11] Generating final dataset code[/bold magenta]")
    response = _safe_llm(
        "generate_final_dataset_code.md",
        (
            f"ORIGINAL_TRAIN_COLUMNS: {state['original_columns'].get('train', [])}\n"
            f"ORIGINAL_TEST_COLUMNS: {state['original_columns'].get('test', [])}\n"
            f"SELECTED_TOP5: {state['selected_top5']}\n"
            "EXECUTION_CONTEXT_VARS: SELECTED_TOP5, ORIGINAL_TRAIN_COLUMNS, ORIGINAL_TEST_COLUMNS, PRIMARY_ID\n"
            f"SELECTION_REASON: {state['selection_reason']}\n"
            f"AVAILABLE_FEATURES: {_feature_columns(state)}"
        ),
    )
    cleaned = _clean_llm_text(response)
    if cleaned:
        state["final_code"] = cleaned
    else:
        state["final_code"] = _fallback_final_code(
            state,
            reason="generate_final_dataset_code returned empty or unusable code",
        )
    _log_info(
        f"Final dataset code prepared: chars={len(state['final_code'])}, "
        f"selected_top5={state['selected_top5']}."
    )
    return state


def execute_final_dataset_code_node(state: AgentState) -> AgentState:
    console.print("[bold magenta][11/11] Executing final dataset code[/bold magenta]")
    result = _execute_generated_code(state, state["final_code"])
    if not result["success"]:
        state["last_error"] = str(result.get("error", "Final dataset build failed"))
        _log_warn(
            f"Final dataset code execution failed: {_shorten(state['last_error'], 220)}"
        )
        fallback_code = _fallback_final_code(
            state,
            reason=f"final dataset execution failure `{_shorten(state['last_error'], 180)}`",
        )
        result = _execute_generated_code(state, fallback_code)
        state["final_code"] = fallback_code

    if not result["success"]:
        raise RuntimeError(f"Final dataset build failed: {result.get('error')}")

    state["data_frames"] = result["dfs"]
    train_output = state["data_frames"].get("train_output")
    test_output = state["data_frames"].get("test_output")
    if train_output is None or test_output is None:
        raise RuntimeError("Final code did not create train_output/test_output")

    state["final_output_frames"] = {
        "train": train_output.copy(),
        "test": test_output.copy(),
    }
    _log_success(
        f"Final output frames ready: train_shape={train_output.shape}, test_shape={test_output.shape}."
    )
    return state


def evaluate_final_selection_node(state: AgentState) -> AgentState:
    console.print("[bold magenta]Evaluating final selected feature set[/bold magenta]")
    train_output = state["final_output_frames"].get("train")
    if train_output is None:
        state["final_metrics"] = {"status": "failed", "reason": "train_output missing"}
        _log_warn("Final evaluation skipped: train_output missing.")
        return state
    state["final_metrics"] = _evaluate_train_frame(state, train_output)
    if state["final_metrics"].get("status") == "ok":
        _log_success(
            f"Final selected-set ROC-AUC={state['final_metrics']['auc']:.6f}, "
            f"Gini={state['final_metrics']['gini']:.6f}, "
            f"feature_count={state['final_metrics']['feature_count']}."
        )
    else:
        _log_warn(
            f"Final evaluation failed: {_shorten(json.dumps(state['final_metrics'], ensure_ascii=False, default=str), 220)}"
        )
    return state


def save_outputs_node(state: AgentState) -> AgentState:
    console.print("[bold magenta]Saving outputs[/bold magenta]")
    fallback = "Проверить наличие output/train.csv и output/test.csv и совпадение списка top-5 фич между train/test."
    response = _safe_llm(
        "save_outputs.md",
        (
            f"SELECTED_TOP5: {state['selected_top5']}\n"
            f"TRAIN_OUTPUT_COLUMNS: {list(state['final_output_frames']['train'].columns)}\n"
            f"TEST_OUTPUT_COLUMNS: {list(state['final_output_frames']['test'].columns)}"
        ),
        fallback=fallback,
    )
    state["save_feedback"] = response or fallback
    _log_info(f"Save feedback: {_shorten(state['save_feedback'], 220)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    state["final_output_frames"]["train"].to_csv(OUTPUT_DIR / "train.csv", index=False)
    state["final_output_frames"]["test"].to_csv(OUTPUT_DIR / "test.csv", index=False)
    _log_success(
        f"Saved outputs to `{OUTPUT_DIR / 'train.csv'}` and `{OUTPUT_DIR / 'test.csv'}`."
    )
    _append_message(state, "Итоговые train.csv и test.csv сохранены в output/.")
    return state


workflow = StateGraph(AgentState)
workflow.add_node("load_context", load_context_node)
workflow.add_node("analyze_data", analyze_data_node)
workflow.add_node("preprocess_data", preprocess_data_node)
workflow.add_node("propose_features", propose_features_node)
workflow.add_node("generate_feature_code", generate_feature_code_node)
workflow.add_node("execute_feature_code", execute_feature_code_node)
workflow.add_node("evaluate_candidate", evaluate_candidate_node)
workflow.add_node("reflect_and_route", reflect_and_route_node)
workflow.add_node("select_top5", select_top5_node)
workflow.add_node("generate_final_dataset_code", generate_final_dataset_code_node)
workflow.add_node("execute_final_dataset_code", execute_final_dataset_code_node)
workflow.add_node("evaluate_final_selection", evaluate_final_selection_node)
workflow.add_node("save_outputs", save_outputs_node)
workflow.set_entry_point("load_context")
workflow.add_edge("load_context", "analyze_data")
workflow.add_edge("analyze_data", "preprocess_data")
workflow.add_edge("preprocess_data", "propose_features")
workflow.add_edge("propose_features", "generate_feature_code")
workflow.add_edge("generate_feature_code", "execute_feature_code")
workflow.add_edge("execute_feature_code", "evaluate_candidate")
workflow.add_edge("evaluate_candidate", "reflect_and_route")
workflow.add_conditional_edges(
    "reflect_and_route",
    route_after_reflection,
    {
        "propose_features": "propose_features",
        "select_top5": "select_top5",
    },
)
workflow.add_edge("select_top5", "generate_final_dataset_code")
workflow.add_edge("generate_final_dataset_code", "execute_final_dataset_code")
workflow.add_edge("execute_final_dataset_code", "evaluate_final_selection")
workflow.add_edge("evaluate_final_selection", "save_outputs")
workflow.add_edge("save_outputs", END)
app = workflow.compile()


def main() -> AgentState:
    console.print("[bold green]Starting baseline LangGraph pipeline...[/bold green]")
    _log_info(
        f"Config: data_dir=`{DATA_DIR}`, output_dir=`{OUTPUT_DIR}`, max_iterations={MAX_ITERATIONS}, "
        f"max_final_features={MAX_FINAL_FEATURES}."
    )
    start_state: AgentState = {
        "data_frames": {},
        "source_frames": {},
        "feature_store": {},
        "original_columns": {},
        "data_summary": "",
        "relation_summary": "",
        "analysis_notes": "",
        "preprocess_notes": "",
        "iteration": 1,
        "max_iterations": MAX_ITERATIONS,
        "candidate_plan": {},
        "candidate_code": "",
        "current_iteration_features": [],
        "execution_result": {},
        "metrics": {},
        "pool": [],
        "messages": [],
        "reflection": "",
        "selected_top5": [],
        "selection_reason": "",
        "final_code": "",
        "final_output_frames": {},
        "final_metrics": {},
        "save_feedback": "",
        "last_error": "",
        "start_time": time.perf_counter(),
    }
    final_state = app.invoke(start_state)
    elapsed = time.perf_counter() - final_state["start_time"]
    final_auc = final_state.get("final_metrics", {}).get("auc")
    console.print(
        f"[bold green]Done in {elapsed:.2f}s.[/bold green] "
        f"Selected features: {final_state.get('selected_top5', [])} | "
        f"Final ROC-AUC: {final_auc if final_auc is not None else 'n/a'}"
    )
    return final_state


if __name__ == "__main__":
    main()
