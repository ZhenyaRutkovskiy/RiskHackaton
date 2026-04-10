import os
import pandas as pd
from typing import Annotated, TypedDict, Dict, List
from langgraph.graph import StateGraph, END
from rich.console import Console
from src.utils.gigachat_manager import GigaChatManager
from src.utils.code_exec_manager import CodeExecutor
from src.utils.promt_manager import PromtManager
from src.utils.data_manager import DataProfiler

promt_manager = PromtManager()
gigachat = GigaChatManager()
console = Console()
data_profiler = DataProfiler(data_dir="../../data/")
executor = CodeExecutor()

class AgentState(TypedDict):
    data_frames: Dict[str, pd.DataFrame]
    data_summary: str
    iteration: int
    pool: List[Dict]
    last_error: str
    messages: List[str]
    
    gigachat: GigaChatManager
    executor: CodeExecutor
    data_profiler: DataProfiler
    promt_manager: PromtManager


def analyze_node(state: AgentState):
    console.print("🟢 [STEP] Analyzing Data")
    state['gigachat'].ask(promt_manager.get_promt("analyze.md"))

    return state

def preprocess_node(state: AgentState):
    console.print("🟢 [STEP] Preprocessing")
    # Logic: GigaChat decides how to fill NaNs -> CodeExecutor
    return state

def generate_features_node(state: AgentState):
    console.print("🔵 [STEP] Generating Feature Ideas")
    # Logic: GigaChat reads summary -> returns code
    return state

def execute_node(state: AgentState):
    console.print("🟠 [STEP] Executing Features")
    # Logic: CodeExecutor runs the code
    return state

def evaluate_node(state: AgentState):
    console.print("🟡 [STEP] Evaluating with CatBoost")
    # Logic: Train CatBoost, get importance, update pool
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
workflow.add_edge("evaluate", END) # Or back to generate if iterations < MAX

app = workflow.compile()

if __name__ == "__main__":
    console.print("[bold magenta]🚀 Starting Autonomous Feature Engineering Agent[/bold magenta]")
    start_state = AgentState(
        data_frames={}, 
        data_summary="", 
        iteration=0, 
        pool=[], 
        last_error="", 
        messages=[]
    )

    app.invoke(start_state)
