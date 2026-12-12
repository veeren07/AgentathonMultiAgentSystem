"""LangGraph multi-agent workflow for adaptive technology learning.

Architecture:
    START -> router_planner
          -> [Send] parallel specialist workers:
                - mental_model_worker (tool: lookup_paradigm_bridge)
                - code_lab_worker     (tools: lookup_framework_reference, verify_python_syntax)
                - pitfall_worker      (tools: lookup_anti_patterns, lookup_framework_reference)
          -> synthesizer (combines blueprint + generates diagnostic quiz)
          -> reviewer    (maker-checker rubric evaluation)
          -> [conditional] refiner -> reviewer (max 1 revision) | END
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Iterator, Literal

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from agents.llm import get_groq_model
from agents.tools import (
    lookup_anti_patterns,
    lookup_framework_reference,
    lookup_paradigm_bridge,
    verify_python_syntax,
)

MAX_REVISIONS = 1

SpecialistRole = Literal["mental_model_translator", "code_lab_architect", "pitfall_advisor"]
TrackName = Literal["systems_backend", "frontend_ui", "ai_agents_ml", "core_language"]

ROLE_TO_NODE: dict[str, str] = {
    "mental_model_translator": "mental_model_worker",
    "code_lab_architect": "code_lab_worker",
    "pitfall_advisor": "pitfall_worker",
}


class WorkerAssignment(BaseModel):
    role: SpecialistRole = Field(description="Which second-level specialist handles this slice")
    title: str = Field(description="Short 2-5 word section title")
    instruction: str = Field(description="Specific instruction tailored to the learner's stack and level")


class CurriculumPlan(BaseModel):
    track: TrackName = Field(description="Specialized learning track routed from target technology")
    diagnosis: str = Field(description="One or two sentences diagnosing the learner's key mental-model gap")
    assignments: list[WorkerAssignment] = Field(
        description="Exactly 3 assignments, one per specialist role: mental_model_translator, code_lab_architect, pitfall_advisor"
    )


class QuizQuestion(BaseModel):
    question: str = Field(description="A conceptual or code-reasoning question testing mastery")
    options: list[str] = Field(description="Exactly 4 concise answer choices")
    correct_index: int = Field(description="Zero-based index (0-3) of the correct option")
    explanation: str = Field(description="Short explanation of why the correct option is right")


class QuizSet(BaseModel):
    questions: list[QuizQuestion] = Field(description="Exactly 3 diagnostic quiz questions")


class ReviewReport(BaseModel):
    mental_model_alignment: int = Field(description="Score 1-10 for bridging source stack to target tech")
    technical_accuracy: int = Field(description="Score 1-10 for idiomatic correctness and API accuracy")
    hands_on_practicality: int = Field(description="Score 1-10 for runnable exercises and clarity")
    level_calibration: int = Field(description="Score 1-10 for fit with the learner's stated experience level")
    overall_score: int = Field(description="Overall score 1-10")
    passed: bool = Field(description="True only if overall_score >= 8 and all dimension scores >= 7")
    revision_notes: str = Field(description="Actionable improvement notes if failed, or 'Approved as-is.'")


class LearningState(TypedDict):
    goal: str
    source_stack: str
    target_tech: str
    level: str
    focus_areas: list[str]
    track: str
    diagnosis: str
    assignments: list[dict[str, str]]
    worker_outputs: Annotated[list[dict[str, str]], operator.add]
    blueprint: str
    quiz: list[dict[str, Any]]
    review: dict[str, Any]
    revision_count: Annotated[int, operator.add]
    trace: Annotated[list[dict[str, str]], operator.add]


def _run_specialist(packet: dict[str, Any], agent: Any, role_label: str) -> dict[str, Any]:
    """Execute one second-level specialist agent on its isolated Send payload."""
    prompt = (
        f"Learner goal: {packet['goal']}\n"
        f"Source background: {packet['source_stack']}\n"
        f"Target technology: {packet['target_tech']}\n"
        f"Experience level: {packet['level']}\n"
        f"Learning track: {packet['track']}\n"
        f"Diagnosis: {packet['diagnosis']}\n"
        f"Your section title: {packet['title']}\n"
        f"Focus areas requested: {', '.join(packet['focus_areas']) or 'Comprehensive'}\n"
        f"Specific assignment: {packet['instruction']}\n\n"
        "Use your tools first to ground your response, then write a concise, high-signal markdown section "
        "(180-280 words, using clear bullet points or verified code blocks)."
    )
    result = agent.invoke({"messages": [HumanMessage(content=prompt)]})
    content = result["messages"][-1].content.strip()
    tool_calls = [
        getattr(msg, "name", "tool")
        for msg in result["messages"]
        if getattr(msg, "type", "") == "tool"
    ]
    tool_summary = ", ".join(dict.fromkeys(tool_calls)) if tool_calls else "direct reasoning"
    return {
        "worker_outputs": [
            {
                "role": role_label,
                "title": packet["title"],
                "content": content,
                "tools_used": tool_summary,
            }
        ],
        "trace": [
            {
                "agent": role_label,
                "detail": f"Completed '{packet['title']}' using tools: {tool_summary}.",
            }
        ],
    }


def _normalize_assignments(raw_assignments: list[WorkerAssignment]) -> list[dict[str, str]]:
    """Ensure all three specialist roles are represented cleanly without duplicates."""
    by_role: dict[str, WorkerAssignment] = {}
    for item in raw_assignments:
        if item.role not in by_role:
            by_role[item.role] = item

    defaults = {
        "mental_model_translator": (
            "Mental-model bridge",
            "Map core concepts from the learner's source stack to the target technology's idioms.",
        ),
        "code_lab_architect": (
            "Hands-on micro-lab",
            "Design a runnable starter exercise with verified syntax and clear milestones.",
        ),
        "pitfall_advisor": (
            "Pitfalls and best practices",
            "Highlight common beginner traps, debugging signals, and production conventions.",
        ),
    }
    ordered: list[dict[str, str]] = []
    for role, (default_title, default_instr) in defaults.items():
        if role in by_role:
            a = by_role[role]
            ordered.append({"role": role, "title": a.title, "instruction": a.instruction})
        else:
            ordered.append({"role": role, "title": default_title, "instruction": default_instr})
    return ordered


def build_learning_graph() -> Any:
    """Build and compile the multi-agent LangGraph workflow backed by Groq gpt-oss-120b."""
    planner_llm = get_groq_model(temperature=0.0, max_tokens=700).with_structured_output(CurriculumPlan)
    worker_llm = get_groq_model(temperature=0.1, max_tokens=900)
    synthesizer_llm = get_groq_model(temperature=0.1, max_tokens=1800)
    quiz_llm = get_groq_model(temperature=0.0, max_tokens=900).with_structured_output(QuizSet)
    reviewer_llm = get_groq_model(temperature=0.0, max_tokens=600).with_structured_output(ReviewReport)

    mental_model_agent = create_agent(
        model=worker_llm,
        tools=[lookup_paradigm_bridge],
        system_prompt=(
            "You are the Mental-Model Translator agent. Always call lookup_paradigm_bridge first. "
            "Translate concepts from the learner's existing stack into the target technology using crisp side-by-side comparisons."
        ),
    )
    code_lab_agent = create_agent(
        model=worker_llm,
        tools=[lookup_framework_reference, verify_python_syntax],
        system_prompt=(
            "You are the Code & Lab Architect agent. Call lookup_framework_reference first. "
            "If you write Python code, verify it with verify_python_syntax before finalizing. "
            "Deliver one focused, runnable mini-lab with clear step-by-step tasks."
        ),
    )
    pitfall_agent = create_agent(
        model=worker_llm,
        tools=[lookup_anti_patterns, lookup_framework_reference],
        system_prompt=(
            "You are the Pitfall & Production Advisor agent. Call lookup_anti_patterns first. "
            "Surface the sharpest traps learners hit when migrating from their source stack, plus how to spot and fix each."
        ),
    )

    def router_planner(state: LearningState) -> dict[str, Any]:
        prompt = (
            "Route this learning request to the best track and plan 3 parallel specialist assignments.\n"
            f"Goal: {state['goal']}\n"
            f"Source stack: {state['source_stack']}\n"
            f"Target technology: {state['target_tech']}\n"
            f"Level: {state['level']}\n"
            f"Requested focus areas: {', '.join(state['focus_areas']) or 'All'}\n"
        )
        plan: CurriculumPlan = planner_llm.invoke(prompt)
        assignments = _normalize_assignments(plan.assignments)
        return {
            "track": plan.track,
            "diagnosis": plan.diagnosis,
            "assignments": assignments,
            "trace": [
                {
                    "agent": "Router & Planner",
                    "detail": f"Routed to '{plan.track}' track. Diagnosis: {plan.diagnosis}",
                }
            ],
        }

    def fan_out_specialists(state: LearningState) -> list[Send]:
        sends: list[Send] = []
        for item in state["assignments"]:
            node_name = ROLE_TO_NODE[item["role"]]
            payload = {
                "goal": state["goal"],
                "source_stack": state["source_stack"],
                "target_tech": state["target_tech"],
                "level": state["level"],
                "focus_areas": state["focus_areas"],
                "track": state["track"],
                "diagnosis": state["diagnosis"],
                "title": item["title"],
                "instruction": item["instruction"],
            }
            sends.append(Send(node_name, payload))
        return sends

    def mental_model_worker(packet: dict[str, Any]) -> dict[str, Any]:
        return _run_specialist(packet, mental_model_agent, "Mental-Model Translator")

    def code_lab_worker(packet: dict[str, Any]) -> dict[str, Any]:
        return _run_specialist(packet, code_lab_agent, "Code & Lab Architect")

    def pitfall_worker(packet: dict[str, Any]) -> dict[str, Any]:
        return _run_specialist(packet, pitfall_agent, "Pitfall & Production Advisor")

    def synthesizer(state: LearningState) -> dict[str, Any]:
        sections_text = "\n\n".join(
            f"### {item['role']} — {item['title']}\n{item['content']}"
            for item in state["worker_outputs"]
        )
        synth_prompt = (
            "You are the Curriculum Synthesizer. Merge the 3 specialist contributions below into one cohesive, "
            "well-structured markdown Learning Blueprint tailored to the learner.\n\n"
            f"Learner goal: {state['goal']}\n"
            f"Transition: {state['source_stack']} -> {state['target_tech']} ({state['level']}, track: {state['track']})\n"
            f"Diagnosis: {state['diagnosis']}\n\n"
            f"Specialist contributions:\n{sections_text}\n\n"
            "Requirements:\n"
            "- Open with a concise Learning Roadmap summary (2-3 bullets).\n"
            "- Keep clear sections: 1) Mental-Model Bridge, 2) Hands-On Code Lab, 3) Pitfalls & Guardrails, 4) Next Mastery Milestone.\n"
            "- Preserve concrete code examples and tool-grounded details without filler."
        )
        blueprint = synthesizer_llm.invoke(synth_prompt).content.strip()

        quiz_prompt = (
            "Create 3 high-signal diagnostic multiple-choice questions (4 options each, correct_index 0-3) "
            "based on this Learning Blueprint so the learner can verify understanding.\n\n"
            f"Target: {state['target_tech']} (from {state['source_stack']}, {state['level']})\n\n"
            f"Blueprint:\n{blueprint[:3500]}"
        )
        quiz_set: QuizSet = quiz_llm.invoke(quiz_prompt)
        quiz_dicts = [
            {
                "question": q.question,
                "options": q.options[:4] if len(q.options) >= 4 else q.options + ["None of the above"] * (4 - len(q.options)),
                "correct_index": min(max(q.correct_index, 0), 3),
                "explanation": q.explanation,
            }
            for q in quiz_set.questions[:3]
        ]
        return {
            "blueprint": blueprint,
            "quiz": quiz_dicts,
            "trace": [
                {
                    "agent": "Curriculum Synthesizer",
                    "detail": f"Assembled Learning Blueprint and {len(quiz_dicts)} diagnostic quiz questions.",
                }
            ],
        }

    def reviewer(state: LearningState) -> dict[str, Any]:
        review_prompt = (
            "You are a strict Pedagogical Reviewer (Maker-Checker gate). Evaluate this Learning Blueprint.\n"
            f"Target learner: {state['source_stack']} -> {state['target_tech']} ({state['level']})\n"
            f"Goal: {state['goal']}\n"
            f"Current revision round: {state['revision_count']}\n\n"
            f"Blueprint:\n{state['blueprint']}\n\n"
            "Score each rubric dimension from 1 to 10 honestly. Set passed=True only if overall_score >= 8 "
            "and every dimension is >= 7. If any concrete gap exists, provide specific revision_notes."
        )
        report: ReviewReport = reviewer_llm.invoke(review_prompt)
        report_dict = report.model_dump()
        verdict = "Approved" if report.passed else "Revision requested"
        return {
            "review": report_dict,
            "trace": [
                {
                    "agent": "Pedagogical Reviewer",
                    "detail": f"{verdict} (overall {report.overall_score}/10). {report.revision_notes}",
                }
            ],
        }

    def refiner(state: LearningState) -> dict[str, Any]:
        refine_prompt = (
            "You are the Curriculum Refiner. Improve the Learning Blueprint below by addressing every point "
            "in the reviewer's revision notes while keeping the existing structure intact.\n\n"
            f"Reviewer notes: {state['review'].get('revision_notes', '')}\n\n"
            f"Current Blueprint:\n{state['blueprint']}"
        )
        improved = synthesizer_llm.invoke(refine_prompt).content.strip()
        return {
            "blueprint": improved,
            "revision_count": 1,
            "trace": [
                {
                    "agent": "Curriculum Refiner",
                    "detail": f"Applied reviewer feedback (revision #{state['revision_count'] + 1}).",
                }
            ],
        }

    def review_gate(state: LearningState) -> str:
        if state["review"].get("passed", True) or state["revision_count"] >= MAX_REVISIONS:
            return "done"
        return "revise"

    builder = StateGraph(LearningState)
    builder.add_node("router_planner", router_planner)
    builder.add_node("mental_model_worker", mental_model_worker)
    builder.add_node("code_lab_worker", code_lab_worker)
    builder.add_node("pitfall_worker", pitfall_worker)
    builder.add_node("synthesizer", synthesizer)
    builder.add_node("reviewer", reviewer)
    builder.add_node("refiner", refiner)

    builder.add_edge(START, "router_planner")
    builder.add_conditional_edges(
        "router_planner",
        fan_out_specialists,
        ["mental_model_worker", "code_lab_worker", "pitfall_worker"],
    )
    builder.add_edge("mental_model_worker", "synthesizer")
    builder.add_edge("code_lab_worker", "synthesizer")
    builder.add_edge("pitfall_worker", "synthesizer")
    builder.add_edge("synthesizer", "reviewer")
    builder.add_conditional_edges("reviewer", review_gate, {"revise": "refiner", "done": END})
    builder.add_edge("refiner", "reviewer")

    return builder.compile()


def stream_learning_workflow(
    goal: str,
    source_stack: str,
    target_tech: str,
    level: str,
    focus_areas: list[str],
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Stream node-by-node updates from the multi-agent LangGraph workflow."""
    graph = build_learning_graph()
    initial_state: LearningState = {
        "goal": goal,
        "source_stack": source_stack,
        "target_tech": target_tech,
        "level": level,
        "focus_areas": focus_areas,
        "track": "",
        "diagnosis": "",
        "assignments": [],
        "worker_outputs": [],
        "blueprint": "",
        "quiz": [],
        "review": {},
        "revision_count": 0,
        "trace": [],
    }
    for update in graph.stream(initial_state, stream_mode="updates"):
        for node_name, node_output in update.items():
            yield node_name, node_output


def get_architecture_mermaid() -> str:
    """Return the Mermaid diagram describing the multi-agent workflow topology."""
    return """flowchart TD
    START(["Learner Request"]) --> RP["Router & Curriculum Planner"]
    RP -->|"Send: mental_model_translator"| MM["Mental-Model Translator Agent<br/>tool: lookup_paradigm_bridge"]
    RP -->|"Send: code_lab_architect"| CL["Code & Lab Architect Agent<br/>tools: lookup_framework_reference, verify_python_syntax"]
    RP -->|"Send: pitfall_advisor"| PA["Pitfall & Production Advisor Agent<br/>tools: lookup_anti_patterns, lookup_framework_reference"]
    MM --> SYN["Curriculum Synthesizer + Quiz Generator"]
    CL --> SYN
    PA --> SYN
    SYN --> REV["Pedagogical Reviewer<br/>Maker-Checker Rubric Gate"]
    REV -->|"needs revision <= 1"| REF["Curriculum Refiner"]
    REF --> REV
    REV -->|"approved or max revisions"| END(["Final Learning Blueprint + Quiz"])"""
