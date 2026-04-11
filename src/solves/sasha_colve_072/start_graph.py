from langgraph.graph import StateGraph, END
from rich.console import Console

from src.solves.sasha_colve_072.agent_state import AgentState, get_start_state

def build_context_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]build_context_node...[/bold magenta]")
    return state

def analyze_context_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]analyze_context_node...[/bold magenta]")
    return state

def primary_EDA_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]primary_EDA_node...[/bold magenta]")
    return state

def data_preparation_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]data_preparation_node...[/bold magenta]")
    return state


# Build sub graph
start_workflow = StateGraph(AgentState)
start_workflow.add_node("build_context", build_context_node)
start_workflow.add_node("analyze_context", analyze_context_node)
start_workflow.add_node("primary_EDA", primary_EDA_node)
start_workflow.add_node("data_preparation", data_preparation_node)

start_workflow.set_entry_point("build_context")
start_workflow.add_edge("build_context", "analyze_context")
start_workflow.add_edge("analyze_context", "primary_EDA")
start_workflow.add_edge("primary_EDA", "data_preparation")
start_workflow.add_edge("data_preparation", END)
start_workflow = start_workflow.compile()


# Simple test subgraph
if __name__ == "__main__":
    console_test = Console()
    console_test.print("[bold magenta]Starting test START subgraph...[/bold magenta]")
    start_state: AgentState = get_start_state()
    final_state = start_workflow.invoke(start_state)
    start_state["console"].print(f"[bold green]Final state:[/bold green] {final_state}")
