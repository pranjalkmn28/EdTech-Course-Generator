"""
agents/content_writer.py — Agent 3: The Content Writer

WHAT IT DOES:
  Takes the course outline and generates full lesson content
  for every module — explanations, examples, exercises, quizzes.

KEY DESIGN DECISION — PARTIAL SUCCESS:
  If the Content Writer fails to generate one lesson, it doesn't
  fail the whole pipeline. It logs the error and continues.
  The final state has lessons = [...] with whatever was generated.

  This is production thinking: partial output is better than no output.

INTERVIEW TALKING POINT:
  "The Content Writer uses per-lesson error handling — one bad lesson
  doesn't kill the whole course. The pipeline returns partial results
  and the error_log tells you exactly which modules failed."
"""

import json
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langfuse import Langfuse
from agents.state import CourseState


CONTENT_WRITER_SYSTEM_PROMPT = """You are an expert educational content writer who creates engaging, 
practical learning material.

For each module, create complete lesson content that includes:
- A clear explanation of the concept (not too academic, conversational tone)
- A real-world analogy that makes the concept click
- A concrete code example or practical example
- 2-3 key takeaways
- 1 practice exercise with a hint

Keep content appropriate for the specified difficulty level.
Use clear headers and structure.

Output as plain text with clear section headers — NOT JSON.
The content should be ready to paste into a learning platform."""


def content_writer_agent(state: CourseState, llm: ChatGroq, langfuse: Langfuse) -> CourseState:
    """
    Agent 3: Content Writer Node

    Reads:  state["course_outline"], state["outline_status"],
            state["topic"], state["audience"]
    Writes: state["lessons"] (list of lesson dicts)

    Generates one lesson per module. Per-lesson error handling —
    partial results are captured rather than failing the whole run.
    """

    # ── GUARD: Check upstream agent succeeded ─────────────────────────────
    if state.get("outline_status") != "success":
        error_msg = "Content Writer: Skipped — Curriculum Designer did not produce valid outline."
        return {
            **state,
            "lessons": [],
            "lessons_status": "failed",
            "current_agent": "done",
            "error_log": (state.get("error_log") or []) + [error_msg],
        }

    # Parse the outline to get individual modules
    try:
        outline = json.loads(state["course_outline"])
    except json.JSONDecodeError:
        error_msg = "Content Writer: Could not parse course outline JSON."
        return {
            **state,
            "lessons": [],
            "lessons_status": "failed",
            "current_agent": "done",
            "error_log": (state.get("error_log") or []) + [error_msg],
        }

    trace = langfuse.trace(
        name="content-writer-agent",
        input={
            "course_title": outline.get("course_title"),
            "num_modules": len(outline.get("modules", [])),
        },
        metadata={"agent": "content_writer"}
    )

    lessons = []
    errors = list(state.get("error_log") or [])
    modules = outline.get("modules", [])

    for module in modules:
        # Per-lesson span in Langfuse
        span = trace.span(
            name=f"lesson-{module['module_number']}",
            input={"module_title": module["title"]}
        )

        try:
            messages = [
                SystemMessage(content=CONTENT_WRITER_SYSTEM_PROMPT),
                HumanMessage(content=(
                    f"Write full lesson content for this module:\n\n"
                    f"Course: {outline.get('course_title')}\n"
                    f"Target audience: {state['audience']}\n\n"
                    f"Module {module['module_number']}: {module['title']}\n"
                    f"Description: {module['description']}\n"
                    f"Learning objectives: {', '.join(module.get('learning_objectives', []))}\n"
                    f"Key concepts: {', '.join(module.get('key_concepts', []))}\n"
                    f"Difficulty: {module.get('difficulty', 'intermediate')}\n"
                    f"Duration: {module.get('duration_minutes', 30)} minutes\n\n"
                    f"Write engaging, practical lesson content."
                ))
            ]

            response = llm.invoke(messages)
            content = response.content.strip()

            lesson = {
                "module_number": module["module_number"],
                "title": module["title"],
                "description": module["description"],
                "duration_minutes": module.get("duration_minutes", 30),
                "difficulty": module.get("difficulty", "intermediate"),
                "learning_objectives": module.get("learning_objectives", []),
                "content": content,
                "status": "success",
            }
            lessons.append(lesson)
            span.end(output={"status": "success", "content_length": len(content)})

        except Exception as e:
            error_msg = f"Content Writer: Failed to write lesson {module['module_number']} — {str(e)}"
            errors.append(error_msg)
            # Append a failed lesson placeholder — don't skip the module entirely
            lessons.append({
                "module_number": module["module_number"],
                "title": module["title"],
                "description": module["description"],
                "duration_minutes": module.get("duration_minutes", 30),
                "difficulty": module.get("difficulty", "intermediate"),
                "learning_objectives": module.get("learning_objectives", []),
                "content": f"[Content generation failed for this module: {str(e)}]",
                "status": "failed",
            })
            span.end(output={"status": "failed", "error": str(e)})

    successful = sum(1 for l in lessons if l["status"] == "success")
    final_status = "success" if successful > 0 else "failed"

    trace.update(output={
        "total_lessons": len(lessons),
        "successful": successful,
        "failed": len(lessons) - successful,
    })

    return {
        **state,
        "lessons": lessons,
        "lessons_status": final_status,
        "current_agent": "done",
        "error_log": errors,
    }
