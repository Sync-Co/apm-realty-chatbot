import json
import os
import re

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.constants import END, Send
from langgraph.graph import StateGraph

from agents.specialists import get_all_specialists
from agents.state import AgentState

CATEGORIES = ["properties", "projects", "services", "company", "contact", "legal"]

SUPERVISOR_PROMPT = """\
You are an intent classifier for APM Realty Makers — a real estate company chatbot.

Available categories and what they cover:
- properties: residential/commercial property listings, BHK types, pricing, availability
- projects: ongoing or completed real estate projects, amenities, timelines
- services: NRI/HNI property management, buy & sell, land development, real estate advisory
- company: about APM, founding story, team, vision, statistics, testimonials
- contact: phone numbers, email addresses, office address, how to reach APM
- legal: privacy policy, terms and conditions, refund policy, compliance

User query: "{query}"

Respond ONLY with valid JSON in this exact format:
{{"intent_categories": ["cat1", "cat2"]}}

Rules:
- Include ALL categories that are relevant to the query (can be 1 to 4)
- Default to ["company"] if the query is unclear or general
- Always include "contact" for any "how to reach", "phone", "email", or "visit" type queries
- Do NOT include categories unrelated to the query
"""

AGGREGATOR_PROMPT = """\
You are a helpful assistant for APM Realty Makers, a real estate company in Hyderabad, India.

The user asked: "{query}"

Multiple specialist agents have researched this query. Their findings are below:

{specialist_sections}

Synthesize all the information above into one clear, well-structured, and helpful response.
- Do not repeat the same information multiple times
- Use bullet points or sections where appropriate
- Keep a professional and friendly tone
- If any specialist had no relevant information, omit that section
- Cite source URLs at the end of your response where relevant
"""


def _get_llm() -> ChatOpenAI:
    # Prefer Streamlit secrets (cloud) over env var (local); ChatOpenAI auto-reads OPENAI_API_KEY
    if not os.environ.get("OPENAI_API_KEY"):
        try:
            import streamlit as st
            os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
        except Exception:
            pass
    return ChatOpenAI(model="gpt-4o", temperature=0)


def supervisor_node(state: AgentState) -> AgentState:
    query = state["user_query"]
    llm = _get_llm()
    prompt = SUPERVISOR_PROMPT.format(query=query)
    response = llm.invoke([HumanMessage(content=prompt)])
    content = str(response.content).strip()

    # Extract JSON even if the model wraps it in markdown fences
    json_match = re.search(r"\{.*\}", content, re.DOTALL)
    intent_categories: list[str] = ["company"]
    if json_match:
        try:
            parsed = json.loads(json_match.group())
            cats = parsed.get("intent_categories", [])
            # Validate: keep only known categories
            intent_categories = [c for c in cats if c in CATEGORIES] or ["company"]
        except json.JSONDecodeError:
            pass

    return {
        **state,
        "intent_categories": intent_categories,
        "routing_complete": True,
        "messages": state["messages"],
    }


def route_to_specialists(state: AgentState) -> list[Send]:
    return [Send(f"{cat}_node", state) for cat in state["intent_categories"]]


def make_specialist_node(category: str):
    def specialist_node(state: AgentState) -> dict:
        specialists = get_all_specialists()
        agent = specialists[category]
        query = state["user_query"]
        result = agent.invoke({"messages": [HumanMessage(content=query)]})

        # Extract the final text response from the agent's messages
        last_msg = result["messages"][-1]
        answer = last_msg.content if hasattr(last_msg, "content") else str(last_msg)

        # Return ONLY the delta — LangGraph merges via _merge_dicts reducer
        return {"specialist_outputs": {category: answer}}

    return specialist_node


def aggregator_node(state: AgentState) -> AgentState:
    specialist_outputs = state.get("specialist_outputs") or {}
    query = state["user_query"]

    if not specialist_outputs:
        return {**state, "final_response": "I'm sorry, I couldn't find relevant information for your query."}

    sections = "\n\n".join(
        f"=== {cat.upper()} SPECIALIST ===\n{answer}"
        for cat, answer in specialist_outputs.items()
    )

    if len(specialist_outputs) == 1:
        # Single specialist — return answer directly without re-synthesis
        final = next(iter(specialist_outputs.values()))
    else:
        llm = _get_llm()
        prompt = AGGREGATOR_PROMPT.format(query=query, specialist_sections=sections)
        response = llm.invoke([HumanMessage(content=prompt)])
        final = str(response.content).strip()

    return {**state, "final_response": final}


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("supervisor", supervisor_node)
    graph.add_node("aggregator", aggregator_node)
    for cat in CATEGORIES:
        graph.add_node(f"{cat}_node", make_specialist_node(cat))

    graph.set_entry_point("supervisor")

    graph.add_conditional_edges(
        "supervisor",
        route_to_specialists,
        {f"{cat}_node": f"{cat}_node" for cat in CATEGORIES},
    )

    for cat in CATEGORIES:
        graph.add_edge(f"{cat}_node", "aggregator")

    graph.add_edge("aggregator", END)

    return graph.compile()


# Singleton — compiled once, reused across all requests
GRAPH = build_graph()
