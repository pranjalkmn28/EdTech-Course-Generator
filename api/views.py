"""
api/views.py — Django views for the EdTech Course Generator.

POST /generate  → runs the full 3-agent pipeline
GET  /health    → checks all services are configured
"""

import json
import os
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from agents.pipeline import build_pipeline, run_pipeline

# ── Build the pipeline once at module load ─────────────────────────────────
GROQ_API_KEY         = os.getenv("GROQ_API_KEY", "")
LANGFUSE_PUBLIC_KEY  = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY  = os.getenv("LANGFUSE_SECRET_KEY", "")

_pipeline = None
_langfuse = None

if GROQ_API_KEY and LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY:
    _pipeline, _langfuse = build_pipeline(
        groq_api_key=GROQ_API_KEY,
        langfuse_public_key=LANGFUSE_PUBLIC_KEY,
        langfuse_secret_key=LANGFUSE_SECRET_KEY,
    )
    print("✅ EdTech Agent pipeline ready.")
elif GROQ_API_KEY:
    # Langfuse optional — run pipeline without observability
    from functools import partial
    from langchain_groq import ChatGroq
    from langgraph.graph import StateGraph, END
    from unittest.mock import MagicMock

    mock_langfuse = MagicMock()
    mock_langfuse.trace.return_value = MagicMock()
    mock_langfuse.trace.return_value.span.return_value = MagicMock()
    mock_langfuse.trace.return_value.update.return_value = None

    _pipeline, _langfuse = build_pipeline(
        groq_api_key=GROQ_API_KEY,
        langfuse_public_key="pk-lf-dummy",
        langfuse_secret_key="sk-lf-dummy",
    )
    print("⚠️  Pipeline running without Langfuse (add LANGFUSE keys to enable tracing).")
else:
    print("⚠️  GROQ_API_KEY not set. Pipeline will not run.")


@require_http_methods(["GET"])
def health_view(request):
    return JsonResponse({
        "status": "ok",
        "pipeline_ready": _pipeline is not None,
        "groq_configured": bool(GROQ_API_KEY),
        "langfuse_configured": bool(LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY),
    })


@csrf_exempt
@require_http_methods(["POST"])
def generate_view(request):
    if not _pipeline:
        return JsonResponse({"error": "Pipeline not ready. Check GROQ_API_KEY."}, status=503)

    try:
        body = json.loads(request.body)
    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON body."}, status=400)

    topic       = body.get("topic", "").strip()
    audience    = body.get("audience", "").strip()
    num_modules = int(body.get("num_modules", 4))

    if not topic:
        return JsonResponse({"error": "topic is required."}, status=400)
    if not audience:
        return JsonResponse({"error": "audience is required."}, status=400)
    if not (2 <= num_modules <= 6):
        return JsonResponse({"error": "num_modules must be between 2 and 6."}, status=400)

    final_state = run_pipeline(_pipeline, _langfuse, topic, audience, num_modules)

    # Parse the course outline for the response
    course_outline = None
    if final_state.get("course_outline"):
        try:
            course_outline = json.loads(final_state["course_outline"])
        except Exception:
            course_outline = None

    return JsonResponse({
        "topic":            topic,
        "audience":         audience,
        "research_status":  final_state.get("research_status"),
        "outline_status":   final_state.get("outline_status"),
        "lessons_status":   final_state.get("lessons_status"),
        "course_outline":   course_outline,
        "lessons":          final_state.get("lessons") or [],
        "error_log":        final_state.get("error_log") or [],
    })
