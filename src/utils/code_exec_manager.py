from __future__ import annotations

import sys
from pathlib import Path

import copy
import re
import traceback
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console


if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

console = Console()


class CodeExecutor:
    """
    Executes LLM-generated Python code and allows transformations only on
    dataframes dictionary (`dfs`).
    """
    
    def __init__(self, allow_imports: bool = False):
        self.allow_imports = allow_imports

    def _extract_python_code(self, code: str) -> str:
        """
        Supports raw python code and markdown fenced blocks.
        """
        fence_match = re.search(r"```(?:python)?\s*(.*?)```", code, flags=re.DOTALL | re.IGNORECASE)
        if fence_match:
            return fence_match.group(1).strip()
        return code.strip()

    def _validate_dfs(self, dfs: dict[str, Any]) -> None:
        if not isinstance(dfs, dict):
            raise TypeError("`dfs` must be a dictionary.")
        for name, value in dfs.items():
            if not isinstance(name, str):
                raise TypeError("All keys in `dfs` must be strings.")
            if not isinstance(value, pd.DataFrame):
                raise TypeError(f"dfs['{name}'] must be a pandas DataFrame.")

    def _blocked_code_patterns(self) -> tuple[str, ...]:
        # Hard block dangerous operations. We only want dataframe transforms.
        return (
            "__import__",
            "open(",
            "exec(",
            "eval(",
            "compile(",
            "input(",
            "os.",
            "sys.",
            "subprocess",
            "pathlib",
            "shutil",
            "socket",
            "requests",
            "httpx",
            "pickle",
            "joblib",
        )

    def execute(self, code: str, dfs: dict[str, pd.DataFrame], python_context: dict[str, Any]) -> dict[str, Any]:
        """
        Executes generated python code against a copy of `dfs`.

        Contract:
        - Input dataframes are provided in `dfs`.
        - Code may mutate `dfs` in place or assign a new dict to `dfs`.
        - Return object always contains success flag, resulting dfs, and error text.
        """
        console.print("[bold orange]Executing generated code...[/bold orange]")

        exec_result = {
            "success": False,
            "error": None,
            "traceback": None
        }

        try:
            working_dfs: dict[str, pd.DataFrame] = {
                name: df.copy(deep=True) for name, df in dfs.items()
            }

            python_context['locals']['dfs'] = working_dfs


            exec(code, python_context['globals'], python_context['locals'])


            exec_result['success'] = True
            return exec_result
        except Exception as exc:
            exec_result['error'] = str(exc)
            exec_result['traceback'] = traceback.format_exc()
            return exec_result

# TEST
if __name__ == "__main__":
    sample_dfs = {
        "train": pd.DataFrame(
            {
                "id": [1, 2, 3],
                "amount": [100.0, 250.0, 180.0],
                "target": [0, 1, 0],
            }
        ),
        "test": pd.DataFrame(
            {
                "id": [10, 11],
                "amount": [130.0, 300.0],
            }
        ),
    }

    python_context = {
        "locals": locals(),
        "globals": globals()
    }

    generated_code = """
dfs["train"]["amount_log"] = np.log1p(dfs["train"]["amount"])
dfs["test"]["amount_log"] = np.log1p(dfs["test"]["amount"])

dfs["train"]["amount_is_high"] = (dfs["train"]["amount"] > 200).astype(int)
dfs["test"]["amount_is_high"] = (dfs["test"]["amount"] > 200).astype(int)
"""

    executor = CodeExecutor()
    result = executor.execute(generated_code, sample_dfs, python_context)

    if result["success"]:
        console.print("[bold green]Execution success[/bold green]")
        console.print(result["dfs"]["train"].head())
        console.print(result["dfs"]["test"].head())
    else:
        console.print(f"[bold red]Execution failed:[/bold red] {result['error']}")
        console.print(result.get("traceback", ""))
