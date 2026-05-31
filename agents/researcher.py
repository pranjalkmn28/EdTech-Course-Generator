"""
agents/researcher.py — Agent 1: The Researcher

WHAT IT DOES:
  Given a topic + audience, researches the subject using Groq LLM
  and produces structured research notes for the Curriculum Designer.

WHY NO ACTUAL WEB SEARCH:
  Groq free tier doesn't support tool calling with web search in the same
  way Anthropic/OpenAI do. Instead, we use the LLM's knowledge with a
  prompt that forces structured, comprehensive research output.
  In production: add a Tavily/Serper search tool here.

INTERVIEW TALKING POINT:
  "The Researcher is stateless — it takes topic+audience and always
  produces the same type of output. This makes it independently testable."
"""

import json
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langfuse import Langfuse
from agents.state import CourseState


RESEARCHER_SYSTEM_PROMPT = """You are an expert educational researcher and subject matter expert.

Your job is to research a topic thoroughly and produce structured research notes
that a Curriculum Designer can use to build a course outline.

Your research notes MUST cover:
1. Core concepts and fundamentals (3-5 key concepts)
2. Prerequisites the audience needs
3. Common misconceptions to address
4. Real-world applications and use cases
5. Suggested learning progression (what to teach first, second, third)
6. Key terms and definitions
7. Difficulty level assessment

CRITICAL: Output ONLY valid JSON. No preamble. No explanation. Just JSON.

Output format:
{
  "topic_summary": "2-3 sentence overview",
  "core_concepts": ["concept1", "concept2", ...],
  "prerequisites": ["prereq1", "prereq2", ...],
  "misconceptions": ["misconception1", ...],
  "applications": ["application1", ...],
  "learning_progression": ["step1", "step2", ...],
  "key_terms": {"term": "definition", ...},
  "difficulty": "beginner|intermediate|advanced",
  "estimated_hours": number
}"""


def researcher_agent(state: CourseState, llm: ChatGroq, langfuse: Langfuse) -> CourseState:
    """
    Agent 1: Researcher Node

    Reads:  state["topic"], state["audience"]
    Writes: state["research_notes"], state["research_status"]

    LangGraph calls this function with the current state.
    We return an updated copy of state.
    """

    # ── Langfuse: start a span for this agent ─────────────────────────────
    # A "span" is one unit of work inside a trace.
    # The trace was created in pipeline.py before the graph ran.
    trace = langfuse.trace(
        name="researcher-agent",
        input={"topic": state["topic"], "audience": state["audience"]},
        metadata={"agent": "researcher", "model": "llama-3.3-70b-versatile"}
    )

    try:
        messages = [
            SystemMessage(content=RESEARCHER_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Research this topic for me:\n\n"
                f"Topic: {state['topic']}\n"
                f"Target audience: {state['audience']}\n\n"
                f"Produce comprehensive research notes in the JSON format specified."
            ))
        ]

        response = llm.invoke(messages)
        raw = response.content.strip()

        # Strip markdown code fences if the LLM wraps output in ```json
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        # Validate it's actually JSON — if not, treat as failure
        parsed = json.loads(raw)

        # ── Langfuse: log success ──────────────────────────────────────────
        trace.update(output={"status": "success", "concepts_found": len(parsed.get("core_concepts", []))})

        return {
            **state,
            "research_notes": raw,
            "research_status": "success",
            "current_agent": "curriculum_designer",
            "error_log": state.get("error_log") or [],
        }

    except json.JSONDecodeError as e:
        error_msg = f"Researcher: LLM returned invalid JSON — {str(e)}"
        trace.update(output={"status": "failed", "error": error_msg})
        return {
            **state,
            "research_notes": None,
            "research_status": "failed",
            "current_agent": "failed",
            "error_log": (state.get("error_log") or []) + [error_msg],
        }

    except Exception as e:
        error_msg = f"Researcher: Unexpected error — {str(e)}"
        trace.update(output={"status": "failed", "error": error_msg})
        return {
            **state,
            "research_notes": None,
            "research_status": "failed",
            "current_agent": "failed",
            "error_log": (state.get("error_log") or []) + [error_msg],
        }
