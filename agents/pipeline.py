"""
agents/pipeline.py — LangGraph Multi-Agent Pipeline

THIS IS WHERE THE MAGIC HAPPENS.

LangGraph models your multi-agent system as a DIRECTED GRAPH:
  - Nodes = agents (or any Python function)
  - Edges = data flow between agents
  - State = the TypedDict that flows through all nodes

Our graph:
  START → researcher → curriculum_designer → content_writer → END

With conditional edges:
  If any agent fails, we jump straight to END
  (no point running downstream agents on bad data)

WHY LANGGRAPH OVER PLAIN FUNCTION CALLS?
  You could just call researcher() → curriculum_designer() → content_writer()
  sequentially. LangGraph adds:
  1. Built-in state management and checkpointing
  2. Conditional branching (route based on agent output)
  3. Visual graph inspection (graph.get_graph().draw_mermaid())
  4. Easy to add parallelism later (run agents concurrently)
  5. Standard interface that integrates with LangSmith/Langfuse

INTERVIEW TALKING POINT:
  "LangGraph gave us conditional routing — if the Researcher fails,
  we skip downstream agents entirely rather than wasting LLM calls."
"""

import os
from functools import partial
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langfuse import Langfuse

from agents.state import CourseState
from agents.researcher import researcher_agent
from agents.curriculum_designer import curriculum_designer_agent
from agents.content_writer import content_writer_agent


# ── Routing logic ──────────────────────────────────────────────────────────
# These functions decide which node to visit NEXT based on current state.
# This is how you implement conditional branching in LangGraph.

def should_continue_to_curriculum(state: CourseState) -> str:
    """After Researcher: continue or fail fast?"""
    if state.get("research_status") == "success":
        return "curriculum_designer"
    return END   # skip remaining agents — nothing to work with


def should_continue_to_content(state: CourseState) -> str:
    """After Curriculum Designer: continue or fail fast?"""
    if state.get("outline_status") == "success":
        return "content_writer"
    return END


# ── Build the graph ────────────────────────────────────────────────────────

def build_pipeline(groq_api_key: str, langfuse_public_key: str, langfuse_secret_key: str) -> StateGraph:
    """
    Builds and compiles the LangGraph pipeline.
    Called once at Django startup — not on every request.
    """

    # Shared LLM — all 3 agents use the same model instance
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        groq_api_key=groq_api_key,
        temperature=0.3,       # Slight creativity for content generation
        max_tokens=4096,       # Lessons need more tokens than short summaries
    )

    # Langfuse client — shared across all agents
    langfuse = Langfuse(
        public_key=langfuse_public_key,
        secret_key=langfuse_secret_key,
        host="https://cloud.langfuse.com",
    )

    # Bind LLM + Langfuse into each agent using partial()
    # partial() "pre-fills" function arguments so LangGraph can call agent(state)
    # without knowing about llm or langfuse
    researcher       = partial(researcher_agent,       llm=llm, langfuse=langfuse)
    curriculum       = partial(curriculum_designer_agent, llm=llm, langfuse=langfuse)
    content_writer   = partial(content_writer_agent,   llm=llm, langfuse=langfuse)

    # ── Define the graph ───────────────────────────────────────────────────
    graph = StateGraph(CourseState)

    # Add nodes (name → function)
    graph.add_node("researcher",          researcher)
    graph.add_node("curriculum_designer", curriculum)
    graph.add_node("content_writer",      content_writer)

    # Set entry point
    graph.set_entry_point("researcher")

    # Conditional edges — route based on agent output
    graph.add_conditional_edges(
        "researcher",                           # from this node
        should_continue_to_curriculum,          # call this function to decide
        {
            "curriculum_designer": "curriculum_designer",   # if returned "curriculum_designer"
            END: END                                         # if returned END
        }
    )

    graph.add_conditional_edges(
        "curriculum_designer",
        should_continue_to_content,
        {
            "content_writer": "content_writer",
            END: END
        }
    )

    # Final node goes straight to END
    graph.add_edge("content_writer", END)

    # Compile = validates the graph structure and returns a runnable
    compiled = graph.compile()
    return compiled, langfuse


def run_pipeline(compiled_graph, langfuse: Langfuse, topic: str, audience: str, num_modules: int) -> CourseState:
    """
    Run the full pipeline for a given topic.
    Returns the final state after all agents have run.
    """

    # Create the top-level Langfuse trace for the entire pipeline run
    # Child traces created inside each agent will be linked to this
    trace = langfuse.trace(
        name="course-generation-pipeline",
        input={"topic": topic, "audience": audience, "num_modules": num_modules},
        metadata={"pipeline_version": "1.0"}
    )

    # Initial state — this is what Researcher receives
    initial_state: CourseState = {
        "topic": topic,
        "audience": audience,
        "num_modules": num_modules,
        "research_notes": None,
        "research_status": None,
        "course_outline": None,
        "outline_status": None,
        "lessons": None,
        "lessons_status": None,
        "error_log": [],
        "current_agent": "researcher",
    }

    # Run the graph — LangGraph handles node execution and state passing
    final_state = compiled_graph.invoke(initial_state)

    # Update Langfuse trace with final outcome
    trace.update(output={
        "research_status": final_state.get("research_status"),
        "outline_status": final_state.get("outline_status"),
        "lessons_status": final_state.get("lessons_status"),
        "lessons_count": len(final_state.get("lessons") or []),
        "errors": final_state.get("error_log"),
    })

    langfuse.flush()  # Ensure all events are sent before returning
    return final_state
