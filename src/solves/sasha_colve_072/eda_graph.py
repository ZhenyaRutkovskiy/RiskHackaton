import sys
from pathlib import Path

if __package__ in (None, ""):
    _repo_root = Path(__file__).resolve().parents[3]
    _rp = str(_repo_root)
    if _rp not in sys.path:
        sys.path.insert(0, _rp)

from langgraph.graph import END, StateGraph
from rich.console import Console

from src.solves.sasha_colve_072.agent_state import AgentState, get_start_state
from src.solves.sasha_colve_072.session_state import session
from src.solves.sasha_colve_072.code_subagent_graph import code_subagent_workflow

"""
-> gen
gen -> anal
anal -> gen
    anal -> end
"""

def genetate_new_idea_node(state: AgentState) -> AgentState:
    """
    Гигачат генерит гпитоезу и пишет промпт для кодингого суб агента
    """
    prompt = session.prompt_manager.get_prompt('eda/generate_new_hypothesis.md')
    response = session.main_agent.ask(prompt) # TODO: Метод ask должен возвращать JSON; UPD: Не всегда
    prompt_to_code_agent = response
    
    state['prompt_to_code_agent'] = prompt_to_code_agent

    return state

def concat_fields(data: dict, exclude: str) -> str:
    return ''.join(str(v) for k, v in data.items() if k != exclude)


def analyze_outputs_node(state: AgentState) -> AgentState:
    """
    Принимаем ответ от кодингого суб агента и анализируем его
    """
    state["console"].print("[bold magenta]analyze_outputs_node...[/bold magenta]")

    from_code_exec = state['text']
    prompt = session.prompt_manager.get_prompt('eda/analyse_results.md')
    prompt = session.prompt_manager.build_prompt(prompt, from_code_exec)
    response = session.main_agent.ask(prompt, json=True)
    
    state['analyse_results'] = concat_fields(response, 'goto')
    state['goto'] = response['goto']

    return state


def decide_where_to_go(state: AgentState):
    """
    Решаем, куда идти дальше
    """
    return state['goto']  # to_genetate_new_idea | to_end

# Build EDA subgraph
eda_workflow = StateGraph(AgentState)
eda_workflow.set_entry_point("genetate_new_idea")

eda_workflow.add_node("genetate_new_idea", genetate_new_idea_node)
eda_workflow.add_node("code_subagent", code_subagent_workflow)
eda_workflow.add_node("analyze_outputs", analyze_outputs_node)

eda_workflow.add_edge("genetate_new_idea", "code_subagent")
eda_workflow.add_edge("code_subagent", "analyze_outputs")

eda_workflow.add_conditional_edges(
    "analyze_outputs",
    decide_where_to_go,
    {
        "generate_new_hypothesis": "genetate_new_idea",
        "generate_features": END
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
