from pathlib import Path
from typing import TypedDict
from rich.console import Console
import pandas as pd


class AgentState(TypedDict):
    console: Console
    context: str
    data_summary: str
    preprocess_notes: str
    generated_code: str
    execute_result: str
    metrics: str
    iteration: int
    pool: list
    last_error: str
    messages: list
    eval_feedback: str
    prompt_to_code_agent: str
    analyse_results: str
    goto: str
    text: str
    error: str
    traceback: str
    code_exec: str
    dfs: list[dict[str, pd.DataFrame]]
    summary: str
    new_features: str
    issues: str
    next_action: str

def get_start_state() -> AgentState:
    return {
        "console": Console(),
        "context": "test context",
        "data_summary": "test data summary",
        "preprocess_notes": "test preprocess notes",
        "generated_code": "test generated code",
        "execute_result": "test execute result",
        "metrics": "test metrics",
        "iteration": 1,
        "pool": [],
        "last_error": "test last error",
        "messages": [],
        "eval_feedback": "test eval feedback",
        "prompt_to_code_agent": "test prompt to code agent",
        "analyse_results": "test analyse results",
        "goto": "test goto",
        "text": "test text",
        "error": "test error",
        "traceback": "test traceback",
        "code_exec": "test code exec",
        "dfs": [],
        "summary": "test summary",
        "new_features": "test new features",
        "issues": "test issues",
        "next_action": "test next action",
    }
