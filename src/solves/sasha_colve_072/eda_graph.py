from langgraph.graph import END, StateGraph
from rich.console import Console

from src.solves.sasha_colve_072.agent_state import AgentState, get_start_state

"""
-> gen
gen -> anal
anal -> gen
    anal -> end
"""

def genetate_new_idea_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]genetate_new_idea_node...[/bold magenta]")
    return state

def analyze_outputs_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]analyze_outputs_node...[/bold magenta]")
    return state


def decide_where_to_go(state: AgentState):
    cuda_idem = int(input("Введите 1 если хотите сосать хуй, 2 если хотите ебаться: "))
    if cuda_idem == 1:
        return "to_genetate_new_idea"
    else:
        return "to_end"

# Build EDA subgraph
eda_workflow = StateGraph(AgentState)
eda_workflow.set_entry_point("genetate_new_idea")

eda_workflow.add_node("genetate_new_idea", genetate_new_idea_node)
eda_workflow.add_node("analyze_outputs", analyze_outputs_node)

eda_workflow.add_edge("genetate_new_idea", "analyze_outputs")

eda_workflow.add_conditional_edges(
    "analyze_outputs",
    decide_where_to_go,
    {
        "to_genetate_new_idea": "genetate_new_idea",
        "to_end": END
    }
)

eda_workflow = eda_workflow.compile()


# Simple test subgraph
if __name__ == "__main__":
    console_test = Console()
    console_test.print("[bold magenta]Starting test EDA subgraph...[/bold magenta]")
    eda_state: AgentState = get_start_state()
    final_state = eda_workflow.invoke(eda_state)
    eda_state["console"].print(f"[bold green]Final state:[/bold green] {final_state}")
