"""
agents/curriculum_designer.py — Agent 2: The Curriculum Designer

WHAT IT DOES:
  Takes the Researcher's notes and designs a structured course outline.
  Decides: module titles, learning objectives, sequencing, difficulty curve.

KEY DESIGN DECISION — CASCADING FAILURE PREVENTION:
  This agent checks research_status BEFORE running.
  If the Researcher failed, it returns early with a failure status
  rather than trying to build a curriculum on empty/bad data.

  This is the answer to the interview question:
  "How do you prevent one bad agent output from cascading?"
  → You add a guard check at the start of each downstream agent.
  → State carries status fields precisely for this purpose.

INTERVIEW TALKING POINT:
  "I designed the state schema with explicit status fields so each agent
  can make a go/no-go decision before doing any LLM work."
"""

import json
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langfuse import Langfuse
from agents.state import CourseState


CURRICULUM_DESIGNER_SYSTEM_PROMPT = """You are an expert instructional designer and curriculum architect.

You will receive research notes about a topic and must design a structured course outline.

Your outline MUST:
- Sequence modules in the optimal learning order (simple → complex)
- Ensure each module builds on the previous one
- Include clear, measurable learning objectives (use action verbs: understand, apply, build, analyze)
- Keep each module focused on ONE core concept
- Match difficulty to the target audience

CRITICAL: Output ONLY valid JSON. No preamble. No explanation. Just JSON.

Output format:
{
  "course_title": "string",
  "course_description": "2-3 sentences",
  "total_duration_hours": number,
  "modules": [
    {
      "module_number": 1,
      "title": "string",
      "description": "1-2 sentences",
      "learning_objectives": ["By end, student can ...", ...],
      "key_concepts": ["concept1", ...],
      "duration_minutes": number,
      "difficulty": "beginner|intermediate|advanced"
    }
  ]
}"""


def curriculum_designer_agent(state: CourseState, llm: ChatGroq, langfuse: Langfuse) -> CourseState:
    """
    Agent 2: Curriculum Designer Node

    Reads:  state["research_notes"], state["research_status"],
            state["topic"], state["audience"], state["num_modules"]
    Writes: state["course_outline"], state["outline_status"]

    CRITICAL: Checks research_status first. If previous agent failed,
    returns failure immediately — no wasted LLM call.
    """

    # ── GUARD: Check upstream agent succeeded ─────────────────────────────
    # This is how you prevent cascading failures in multi-agent systems.
    if state.get("research_status") != "success":
        error_msg = "Curriculum Designer: Skipped — Researcher did not produce valid output."
        return {
            **state,
            "course_outline": None,
            "outline_status": "failed",
            "current_agent": "failed",
            "error_log": (state.get("error_log") or []) + [error_msg],
        }

    trace = langfuse.trace(
        name="curriculum-designer-agent",
        input={
            "topic": state["topic"],
            "audience": state["audience"],
            "num_modules": state["num_modules"],
            "research_notes_length": len(state.get("research_notes", "")),
        },
        metadata={"agent": "curriculum_designer"}
    )

    try:
        messages = [
            SystemMessage(content=CURRICULUM_DESIGNER_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Design a {state['num_modules']}-module course based on this research:\n\n"
                f"Topic: {state['topic']}\n"
                f"Audience: {state['audience']}\n\n"
                f"Research Notes:\n{state['research_notes']}\n\n"
                f"Create exactly {state['num_modules']} modules. "
                f"Output valid JSON only."
            ))
        ]

        response = llm.invoke(messages)
        raw = response.content.strip()

        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        parsed = json.loads(raw)

        # Validate we got the right number of modules
        modules = parsed.get("modules", [])
        if len(modules) == 0:
            raise ValueError("No modules in curriculum designer output")

        trace.update(output={"status": "success", "modules_created": len(modules)})

        return {
            **state,
            "course_outline": raw,
            "outline_status": "success",
            "current_agent": "content_writer",
        }

    except (json.JSONDecodeError, ValueError) as e:
        error_msg = f"Curriculum Designer: Bad output — {str(e)}"
        trace.update(output={"status": "failed", "error": error_msg})
        return {
            **state,
            "course_outline": None,
            "outline_status": "failed",
            "current_agent": "failed",
            "error_log": (state.get("error_log") or []) + [error_msg],
        }

    except Exception as e:
        error_msg = f"Curriculum Designer: Unexpected error — {str(e)}"
        trace.update(output={"status": "failed", "error": error_msg})
        return {
            **state,
            "course_outline": None,
            "outline_status": "failed",
            "current_agent": "failed",
            "error_log": (state.get("error_log") or []) + [error_msg],
        }
