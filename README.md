# EdTech Course Generator — Week 3 Project

A 3-agent LangGraph pipeline that generates complete courses from a topic + audience.

## Architecture

```
User Input (topic + audience)
        │
        ▼
┌───────────────────────────────────────┐
│         LangGraph Pipeline            │
│                                       │
│  ┌───────────┐    ┌────────────────┐  │
│  │ Researcher│───▶│ Curriculum     │  │
│  │ Agent 1   │    │ Designer Ag. 2 │  │
│  └───────────┘    └───────┬────────┘  │
│   Writes:                 │           │
│   research_notes          ▼           │
│   research_status  ┌─────────────┐    │
│                    │Content      │    │
│                    │Writer Ag. 3 │    │
│                    └──────┬──────┘    │
│                           │           │
└───────────────────────────┼───────────┘
                            ▼
                     Final CourseState
                     (lessons, outline, errors)

Every agent run → Langfuse trace
```

## Setup

```bash
# 1. Install
pip install -r requirements.txt

# 2. Set environment variables
export GROQ_API_KEY=gsk_...

# Optional but recommended — get free keys at cloud.langfuse.com
export LANGFUSE_PUBLIC_KEY=pk-lf-...
export LANGFUSE_SECRET_KEY=sk-lf-...

# 3. Run
python manage.py runserver 8000

# 4. Open index.html in browser
```

## Project Structure

```
edtech-agent/
├── agents/
│   ├── state.py              ← Shared TypedDict (most important file)
│   ├── researcher.py         ← Agent 1: researches the topic
│   ├── curriculum_designer.py← Agent 2: builds course outline
│   ├── content_writer.py     ← Agent 3: writes lesson content
│   └── pipeline.py           ← LangGraph wiring + conditional routing
├── api/
│   ├── views.py              ← Django endpoints
│   └── middleware.py         ← CORS
├── settings.py
├── urls.py
├── manage.py
├── index.html                ← Frontend UI
└── requirements.txt
```

## Key Concepts to Know Cold

### 1. State Schema (agents/state.py)
The CourseState TypedDict is the shared document all agents read from and write to.
Status fields (research_status, outline_status) are the key design decision —
they let each agent make a go/no-go decision without needing to inspect the content.

### 2. Cascading Failure Prevention
Each downstream agent has this guard at the top:
```python
if state.get("research_status") != "success":
    return { **state, "outline_status": "failed", ... }
```
This is the answer to "how do you prevent bad agent output from cascading?"

### 3. Conditional Routing (pipeline.py)
```python
graph.add_conditional_edges(
    "researcher",
    should_continue_to_curriculum,   # decides: next node or END
    { "curriculum_designer": "...", END: END }
)
```
If Researcher fails → graph goes to END immediately. No wasted LLM calls.

### 4. Partial Success (content_writer.py)
Content Writer has per-lesson error handling. One failed lesson ≠ failed course.
The pipeline returns partial results with failed lessons marked in the error_log.

### 5. Langfuse Observability
Every agent creates a trace:
```python
trace = langfuse.trace(name="researcher-agent", input={...})
trace.update(output={...})
```
In Langfuse dashboard you see: latency per agent, tokens used, errors, full I/O.

## Interview Questions You Should Know Cold

**Q: Why LangGraph over just calling agents sequentially?**
A: LangGraph adds conditional routing (skip agents on failure), built-in state management,
and a standard interface. Sequential calls work but you lose the routing logic —
a failed researcher would still invoke the curriculum designer on empty data.

**Q: How does state flow between agents?**
A: Each agent receives the full CourseState, adds its output fields, and returns
the updated state. LangGraph passes this between nodes automatically.
Agents never call each other directly.

**Q: What happens if Agent 2 fails?**
A: content_writer_agent checks outline_status at the top. If it's not "success",
it returns immediately with lessons_status = "failed" without making any LLM calls.
The error is logged in error_log for the client to see.

**Q: How would you scale this to run agents in parallel?**
A: LangGraph supports parallel branches natively. If Researcher produced enough data,
you could run CurriculumDesigner and a SummaryAgent in parallel using graph.add_node
and having both point to a Merge node that combines their outputs.

**Q: What's the role of Langfuse here?**
A: Observability layer. Every agent run creates a trace with input, output, latency.
In production this lets you: debug bad outputs, measure per-agent cost, set up
alerts when error rates spike. Without it you're flying blind.
