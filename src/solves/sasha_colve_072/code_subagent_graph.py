from langgraph.graph import StateGraph, END
from rich.console import Console

from src.solves.sasha_colve_072.agent_state import AgentState, get_start_state

"""
-> write_code
write_code -> execute_code
    execute_code -> return_result
    execute_code -> end
"""

def write_code_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]write_code_node...[/bold magenta]")
    return state

def execute_code_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]execute_code_node...[/bold magenta]")
    return state

# Conditional edges
def decide_where_to_go(state: AgentState):
    cuda_idem = int(input("Введите 1 если хотите сосать хуй, 2 если хотите ебаться: "))
    if cuda_idem == 1:
        return "to_write_code"
    else:
        return "to_return_result"

def return_result_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]return_result_node...[/bold magenta]")
    return state


# Build CODE_SUBAGENT subgraph
code_subagent_workflow = StateGraph(AgentState)
code_subagent_workflow.set_entry_point("write_code")

code_subagent_workflow.add_node("write_code", write_code_node)
code_subagent_workflow.add_node("execute_code", execute_code_node)
code_subagent_workflow.add_node("return_result", return_result_node)

code_subagent_workflow.add_edge("write_code", "execute_code")
code_subagent_workflow.add_edge("return_result", END)   

code_subagent_workflow.add_conditional_edges(
    "execute_code",
    decide_where_to_go,
    {
        "to_write_code": "write_code",
        "to_return_result": 'return_result'
    }
)

code_subagent_workflow = code_subagent_workflow.compile()

# Simple test subgraph
if __name__ == "__main__":
    console_test = Console()
    console_test.print("[bold magenta]Starting test CODE_SUBAGENT subgraph...[/bold magenta]")
    code_subagent_state: AgentState = get_start_state()
    final_state = code_subagent_workflow.invoke(code_subagent_state)
    code_subagent_state["console"].print(f"[bold green]Final state:[/bold green] {final_state}")
