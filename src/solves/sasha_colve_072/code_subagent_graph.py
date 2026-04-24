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

import json

"""
-> write_code
write_code -> execute_code
    execute_code -> return_result
    execute_code -> end
"""

def write_code_node(state: AgentState) -> AgentState:
    """
    Получаем заказ на код, или на тулзу, надо понять, что именно нужно сделать
    """
    state["console"].print("[bold magenta]write_code_node...[/bold magenta]")

    # Получаем заказ на код, или на тулзу, надо понять, что именно нужно сделать
    prompt_to_code_agent = state['prompt_to_code_agent']
    # Строим промпт для кодингого суб агента
    prompt = session.prompt_manager.get_prompt('code_subagent/write_code.md')
    prompt_to_code_agent = session.prompt_manager.build_prompt(prompt, prompt_to_code_agent)

    # Отправляем и получаем заказ на код, или на тулзу, кодинговому суб агенту
    response = session.code_agent.ask(prompt_to_code_agent, json=True)

    # ask(..., json=True) даёт dict только если ответ распарсился; иначе — строка ошибки
    # (например Invalid \\escape в JSON из-за кода в code_exec).
    if isinstance(response, dict):
        raw = response.get('code_exec')
        state['code_exec'] = raw if isinstance(raw, str) else ''
    else:
        state['code_exec'] = ''
        state['last_error'] = str(response)

    return state



# Так называемый `run_code_node`
def execute_code_node(state: AgentState) -> AgentState:
    """
    Получаем код для выполнения и выполняем его
    """
    state["console"].print("[bold magenta]execute_code_node...[/bold magenta]")

    # Получаем код для выполнения
    code_exec = state['code_exec']

    # Исоплняем код  TODO: надо куда-то засунуть tools.py
    python_context = {
        "locals": {},
        "globals": {}
    }

    # TODO: переписать метод execute
    result = session.exec_manager.execute(code_exec, state['dfs'], python_context) # args: code, dfs

    system_pompt = session.prompt_manager.get_prompt('code_subagent/run_code.md')
    if result['success']:
        # dfs_info = session.data_profiler.get_info_dfs_v(*python_context['locals']['dfs'].values())
    
        prompt_to_code_agent = session.prompt_manager.build_prompt(system_pompt)#, 'locals: ', python_context['locals'])
        response = session.code_agent.ask(prompt_to_code_agent, json=True)

        state['dfs'] = python_context['locals']['dfs']
        state['goto'] = response['goto']
        state['text'] = ' '.join(response['details'])  # TODO: надо определится с названием поля для ответа ЛЛМ
        return state
    else:
        # TODO: добавить промпт для кодингого суб агента

        state['error'] = result['error']
        state['traceback'] = result['traceback']

        # TODO: сделать нормальный промпт с ошибкой
        prompt = session.prompt_manager.build_prompt(system_pompt, 'ERROR: ', result['error'], 'TRACEBACK: ', result['traceback'])
        response = session.code_agent.ask(prompt, json=True)

        # Захардкодил
        state['goto'] = response['goto']
        state['prompt_to_code_agent'] = ''.join(response['details'])
        state['text'] = 'ЧТО ТО СЛОМАЛОСЬ....'
        return state


# Conditional edges
def decide_where_to_go(state: AgentState):
    if state['goto'] == 'write_code':
        return "write_code"
    elif state['goto'] == 'return_result':
        return "return_result"

def return_result_node(state: AgentState) -> AgentState:
    state["console"].print("[bold magenta]return_result_node...[/bold magenta]")
    
    system_pompt = session.prompt_manager.get_prompt('code_subagent/return_results.md')
    response = session.code_agent.ask(system_pompt, json=True)

    def _join_llm_field(value):
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, (list, tuple)):
            return " ".join(str(item) for item in value if item is not None)
        return str(value)

    if not isinstance(response, dict):
        state['summary'] = ''
        state['new_features'] = ''
        state['issues'] = ''
        state['next_action'] = ''
        state['last_error'] = str(response)
        return state

    # state['goto'] = response['goto']
    state['summary'] = _join_llm_field(response.get('summary'))
    state['new_features'] = _join_llm_field(response.get('new_features'))
    state['issues'] = _join_llm_field(response.get('issues'))
    state['next_action'] = _join_llm_field(response.get('next_action'))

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
        "write_code": "write_code",
        "return_result": 'return_result'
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
