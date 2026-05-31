"""
agents/state.py — Shared state that flows through the LangGraph pipeline.

THIS IS THE MOST IMPORTANT CONCEPT IN MULTI-AGENT SYSTEMS.

In a multi-agent system, agents don't talk to each other directly.
They all read from and write to a SHARED STATE object.

Think of it like a shared document:
  - Researcher writes research notes into it
  - Curriculum Designer reads notes, writes outline into it
  - Content Writer reads outline, writes lessons into it

LangGraph passes this TypedDict between every node (agent).
Each agent gets the full state, adds its output, passes it forward.

Senior note: Defining state upfront is the design step.
If you get state wrong, the whole pipeline breaks.
"""

from typing import TypedDict, Optional


class CourseState(TypedDict):
    """
    The single source of truth flowing through the entire pipeline.
    Every agent reads from this. Every agent writes back to this.
    """

    # ── INPUT (set by the user, never modified) ────────────────────────────
    topic: str              # e.g. "Machine Learning for Beginners"
    audience: str           # e.g. "software engineers with no ML background"
    num_modules: int        # e.g. 5 (how many lessons to generate)

    # ── AGENT 1 OUTPUT → AGENT 2 INPUT ────────────────────────────────────
    research_notes: Optional[str]       # Raw research gathered by Researcher
    research_status: Optional[str]      # "success" | "failed"

    # ── AGENT 2 OUTPUT → AGENT 3 INPUT ────────────────────────────────────
    course_outline: Optional[str]       # Structured JSON outline from Curriculum Designer
    outline_status: Optional[str]       # "success" | "failed"

    # ── AGENT 3 OUTPUT (final) ─────────────────────────────────────────────
    lessons: Optional[list]             # List of lesson dicts from Content Writer
    lessons_status: Optional[str]       # "success" | "failed"

    # ── PIPELINE METADATA ──────────────────────────────────────────────────
    error_log: Optional[list]           # Accumulated errors from any agent
    current_agent: Optional[str]        # Which agent is running right now (for UI)
