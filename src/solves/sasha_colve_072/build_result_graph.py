import sys
from pathlib import Path

if __package__ in (None, ""):
    _repo_root = Path(__file__).resolve().parents[3]
    _rp = str(_repo_root)
    if _rp not in sys.path:
        sys.path.insert(0, _rp)

from langgraph.graph import StateGraph, END
from rich.console import Console

from src.solves.sasha_colve_072.agent_state import AgentState, get_start_state


def get_top5_final_features_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]get_top5_final_features_node...[/bold magenta]")
    return state

def save_dfs_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]save_dfs_node...[/bold magenta]")
    return state

def SUUUUIIIII_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]SUUUUIIIII_node...[/bold magenta]")
    return state


# Build BUILD_RESULT subgraph
build_result_workflow = StateGraph(AgentState)
build_result_workflow.set_entry_point("get_top5_final_features")

build_result_workflow.add_node("get_top5_final_features", get_top5_final_features_node)
build_result_workflow.add_node("save_dfs", save_dfs_node)
build_result_workflow.add_node("SUUUUIIIII", SUUUUIIIII_node)

build_result_workflow.add_edge("get_top5_final_features", "save_dfs")
build_result_workflow.add_edge("save_dfs", "SUUUUIIIII")
build_result_workflow.add_edge("SUUUUIIIII", END)

build_result_workflow = build_result_workflow.compile()


# Simple test subgraph
if __name__ == "__main__":
    console_test = Console()
    console_test.print("[bold magenta]Starting test BUILD_RESULT subgraph...[/bold magenta]")
    build_result_state: AgentState = get_start_state()
    final_state = build_result_workflow.invoke(build_result_state)
    build_result_state["console"].print(f"[bold green]Final state:[/bold green] {final_state}")
