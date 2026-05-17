import operator
from typing import Annotated, Sequence, TypedDict

from langchain_core.messages import BaseMessage


def _merge_dicts(a: dict, b: dict) -> dict:
    """Merge reducer for specialist_outputs — safe for parallel Send fan-out."""
    return {**a, **b}


class AgentState(TypedDict):
    # Conversation message history — each node appends, never overwrites
    messages: Annotated[Sequence[BaseMessage], operator.add]

    # Original user query (set at entry, never mutated)
    user_query: str

    # Categories the supervisor determined are relevant (e.g. ["services", "contact"])
    intent_categories: list[str]

    # Merged by _merge_dicts so parallel specialist nodes can each write their key
    specialist_outputs: Annotated[dict[str, str], _merge_dicts]

    # Final synthesized response from the aggregator
    final_response: str

    # Internal routing hint used between supervisor and dispatcher
    next_agent: str

    # True once supervisor has classified the query
    routing_complete: bool
