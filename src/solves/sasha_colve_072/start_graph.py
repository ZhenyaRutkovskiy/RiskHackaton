from langgraph.graph import StateGraph, END
from rich.console import Console

from src.solves.sasha_colve_072.agent_state import AgentState, get_start_state
from src.solves.sasha_colve_072.code_subagent_graph import code_subagent_workflow
from .session_state import session

def build_context_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]собираем контекст[/bold magenta]")
    popa = session.data_profiler.build_context_text(
        include_readme=True, 
        include_info=True, 
        include_head=True
    )
    state["dfs"] = session.data_profiler.load_all_csv()
    state["data_summary"] = popa
    return state

def analyze_context_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]ANALyze...[/bold magenta]")
    prompt = session.prompt_manager.get_promt("start/analyze_context.md")
    response = session.main_agent.ask(f"{prompt}\n\nКОНТЕКСТ ДАННЫХ:\n{state['data_summary']}")
    state["context"] = response
    return state

def primary_EDA_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]первичная EDA[/bold magenta]")
    eda_prompt = session.prompt_manager.get_promt("start/primary_eda.md")
    full_task = (
        f"ИНСТРУКЦИЯ: {eda_prompt}\n\n"
        f"ТЕХНИЧЕСКИЙ ПАСПОРТ ДАННЫХ (JSON):\n{state['context']}\n\n"
    )
    
    state["console"].print(f"DEBUG: Длина промпта: {len(full_task)}")

    response = session.main_agent.ask(full_task)
    state["prompt_to_code_agent"] = response
    return state

def data_preparation_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]подготовка данных[/bold magenta]")
    prep_prompt = session.prompt_manager.get_promt("start/preprocessing.md")
    task = f"ИНСТРУКЦИЯ: {prep_prompt}\n\nТЕХНИЧЕСКИЙ ПАСПОРТ: {state['context']}"
    response = session.main_agent.ask(task)
    state["prompt_to_code_agent"] = response
    return state


# Build sub graph
start_workflow = StateGraph(AgentState)
start_workflow.add_node("build_context", build_context_node)
start_workflow.add_node("analyze_context", analyze_context_node)
start_workflow.add_node("primary_EDA", primary_EDA_node)

start_workflow.add_node("code_subagent", code_subagent_workflow)

start_workflow.add_node("data_preparation", data_preparation_node)


start_workflow.set_entry_point("build_context")

start_workflow.add_edge("build_context", "analyze_context")
start_workflow.add_edge("analyze_context", "primary_EDA")
start_workflow.add_edge("primary_EDA", "code_subagent")
start_workflow.add_edge("data_preparation", "code_subagent") 

def router(state: AgentState):
    if state.get("current_stage") == "eda":
        return "data_preparation"
    if state.get("goto") == "return_result":
        return END
    return "code_subagent"

start_workflow.add_conditional_edges(
    "code_subagent",
    router,
    {
        "data_preparation": "data_preparation",
        "code_subagent": "code_subagent",
        END: END
    }
)
start_workflow = start_workflow.compile()


# Simple test subgraph
if __name__ == "__main__":
    console_test = Console()
    console_test.print("[bold magenta]Starting test START subgraph...[/bold magenta]")
    start_state: AgentState = get_start_state()
    final_state = start_workflow.invoke(start_state)
    start_state["console"].print(f"[bold green]Final state:[/bold green] {final_state}")
