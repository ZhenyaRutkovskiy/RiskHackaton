from pathlib import Path
from typing import TypedDict
from rich.console import Console

from src.utils.gigachat_manager import GigaChatManager
from src.utils.promt_manager import PromtManager
from src.utils.data_manager import DataProfiler
from src.utils.code_exec_manager import CodeExecutor

ROOT_DIR = Path(__file__).resolve().parents[3]
PROMPTS_DIR = ROOT_DIR / "src" / "solves" / "sasha_colve_072" / "prompts"  # TODO: promts -> prompts
DATA_DIR = ROOT_DIR / "data"

class SessionState:
    def __init__(self):
        self.main_agent = GigaChatManager()
        self.code_agent = GigaChatManager()

        self.console = Console()

        self.prompt_manager = PromtManager(prompts_dir=PROMPTS_DIR)
        self.data_profiler = DataProfiler(data_dir=DATA_DIR, head_rows=5)

        self.executor = CodeExecutor()
    
    def hui(self):
        print('HHHHHHUUUUUUUUUIIIIIIIIi')

session = SessionState()
