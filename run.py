"""Hackathon entrypoint delegating to the baseline LangGraph pipeline."""

from __future__ import annotations

from src.solves.sasha_colve_072.agent_state import AgentState, get_start_state
from src.solves.sasha_colve_072.graph import main_workflow

if __name__ == "__main__":
    print('START')
    main_state: AgentState = get_start_state()
    final_state = main_workflow.invoke(main_state)
    print('END')
