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
from src.solves.sasha_colve_072.build_result_graph import build_result_workflow
from src.solves.sasha_colve_072.code_subagent_graph import code_subagent_workflow
from src.solves.sasha_colve_072.eda_graph import eda_workflow
from src.solves.sasha_colve_072.generate_features_graph import generate_features_workflow
from src.solves.sasha_colve_072.start_graph import start_workflow

# Build MAIN GRAPH
main_workflow = StateGraph(AgentState)
main_workflow.set_entry_point("start")

main_workflow.add_node("start", start_workflow)
main_workflow.add_node("eda", eda_workflow)
main_workflow.add_node("generate_features", generate_features_workflow)
main_workflow.add_node("code_subagent", code_subagent_workflow)
main_workflow.add_node("build_result", build_result_workflow)

main_workflow.add_edge("start", "eda")
main_workflow.add_edge("eda", "generate_features")
main_workflow.add_edge("generate_features", "code_subagent")
main_workflow.add_edge("code_subagent", "build_result")
main_workflow.add_edge("build_result", END)

main_workflow = main_workflow.compile()


# Simple test main graph
if __name__ == "__main__":
    console_test = Console()
    console_test.print("[bold magenta]Starting test MAIN GRAPH...[/bold magenta]")
    main_state: AgentState = get_start_state()
    final_state = main_workflow.invoke(main_state)
    main_state["console"].print(f"[bold green]Final state:[/bold green] {final_state}")
