from pathlib import Path
from typing import TypedDict
from rich.console import Console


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
    }
