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
from src.solves.sasha_colve_072.session_state import session


def generate_ideas_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]generate_ideas_node...[/bold magenta]")
    session.hui()
    return state

def generate_promts_to_exec_features_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]generate_promts_to_exec_features_node...[/bold magenta]")
    return state

def evaluate_features_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]evaluate_features_node...[/bold magenta]")
    return state

def analyze_results_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]analyze_results_node...[/bold magenta]")
    return state

def decide_where_to_go(state: AgentState):
    cuda_idem = int(input("Введите 1 если хотите сосать хуй, 2 если хотите ебаться: "))
    if cuda_idem == 1:
        return "to_generate_ideas"
    else:
        return "to_get_summary_to_build_result"

def get_summary_to_build_result_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]get_summary_to_build_result_node...[/bold magenta]")
    return state


# Build GENERATE_FEATURES subgraph
generate_features_workflow = StateGraph(AgentState)
generate_features_workflow.set_entry_point("generate_ideas")

generate_features_workflow.add_node("generate_ideas", generate_ideas_node)
generate_features_workflow.add_node("generate_promts_to_exec_features", generate_promts_to_exec_features_node)
generate_features_workflow.add_node("evaluate_features", evaluate_features_node)
generate_features_workflow.add_node("analyze_results", analyze_results_node)
generate_features_workflow.add_node("get_summary_to_build_result", get_summary_to_build_result_node)

generate_features_workflow.add_edge("generate_ideas", "generate_promts_to_exec_features")
generate_features_workflow.add_edge("generate_promts_to_exec_features", "evaluate_features")
generate_features_workflow.add_edge("evaluate_features", "analyze_results")

generate_features_workflow.add_conditional_edges(
    'analyze_results',
    decide_where_to_go,
    {
        "to_generate_ideas": "generate_ideas",
        "to_get_summary_to_build_result": "get_summary_to_build_result"
    }
)


generate_features_workflow.add_edge("get_summary_to_build_result", END)
generate_features_workflow = generate_features_workflow.compile()


# Simple test subgraph
if __name__ == "__main__":
    console_test = Console()
    console_test.print("[bold magenta]Starting test GENERATE_FEATURES subgraph...[/bold magenta]")
    generate_features_state: AgentState = get_start_state()
    final_state = generate_features_workflow.invoke(generate_features_state)
    generate_features_state["console"].print(f"[bold green]Final state:[/bold green] {final_state}")
