"""Main Learning Studio page: orchestrates the multi-agent workflow and renders results."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
import streamlit as st

from agents.graph import stream_learning_workflow
from agents.llm import GROQ_MODEL, has_groq_key

PRESETS: dict[str, dict[str, Any]] = {
    "Python to Rust": {
        "goal": "Build an async CLI and HTTP service in Rust without fighting the borrow checker",
        "source_stack": "Python",
        "target_tech": "Rust",
        "level": "Intermediate",
        "focus_areas": ["Mental-model bridge", "Hands-on code lab", "Pitfalls & guardrails"],
    },
    "Python to LangGraph": {
        "goal": "Architect a stateful multi-agent workflow with parallel workers and a review loop",
        "source_stack": "Plain Python",
        "target_tech": "LangGraph",
        "level": "Intermediate",
        "focus_areas": ["Mental-model bridge", "Hands-on code lab", "Pitfalls & guardrails", "Diagnostic quiz"],
    },
    "React to Next.js": {
        "goal": "Migrate a client-side React SPA to Next.js App Router with Server Components and Actions",
        "source_stack": "React SPA",
        "target_tech": "Next.js",
        "level": "Intermediate",
        "focus_areas": ["Mental-model bridge", "Pitfalls & guardrails"],
    },
    "NumPy to PyTorch": {
        "goal": "Understand tensors, autograd, and a clean training/evaluation loop in PyTorch",
        "source_stack": "NumPy",
        "target_tech": "PyTorch",
        "level": "Beginner",
        "focus_areas": ["Mental-model bridge", "Hands-on code lab", "Diagnostic quiz"],
    },
}

FOCUS_OPTIONS = [
    "Mental-model bridge",
    "Hands-on code lab",
    "Pitfalls & guardrails",
    "Diagnostic quiz",
]

NODE_LABELS: dict[str, str] = {
    "router_planner": "Router & Curriculum Planner",
    "mental_model_worker": "Mental-Model Translator Agent",
    "code_lab_worker": "Code & Lab Architect Agent",
    "pitfall_worker": "Pitfall & Production Advisor Agent",
    "synthesizer": "Curriculum Synthesizer & Quiz Generator",
    "reviewer": "Pedagogical Reviewer (Maker-Checker)",
    "refiner": "Curriculum Refiner",
}


def _init_state() -> None:
    st.session_state.setdefault("goal_input", PRESETS["Python to LangGraph"]["goal"])
    st.session_state.setdefault("source_input", PRESETS["Python to LangGraph"]["source_stack"])
    st.session_state.setdefault("target_input", PRESETS["Python to LangGraph"]["target_tech"])
    st.session_state.setdefault("level_input", PRESETS["Python to LangGraph"]["level"])
    st.session_state.setdefault("focus_input", PRESETS["Python to LangGraph"]["focus_areas"])
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("quiz_checked", False)


def _apply_preset(preset_name: str) -> None:
    preset = PRESETS[preset_name]
    st.session_state["goal_input"] = preset["goal"]
    st.session_state["source_input"] = preset["source_stack"]
    st.session_state["target_input"] = preset["target_tech"]
    st.session_state["level_input"] = preset["level"]
    st.session_state["focus_input"] = list(preset["focus_areas"])


def _summarize_node_step(node_name: str, output: dict[str, Any]) -> str:
    if node_name == "router_planner":
        assignments = output.get("assignments", [])
        titles = ", ".join(a.get("title", "") for a in assignments)
        return f"**Track:** `{output.get('track', '')}`\n\n**Diagnosis:** {output.get('diagnosis', '')}\n\n**Parallel workers:** {titles}"
    if node_name in {"mental_model_worker", "code_lab_worker", "pitfall_worker"}:
        workers = output.get("worker_outputs", [])
        if workers:
            w = workers[0]
            return f"**Section:** {w.get('title', '')}\n\n**Tools used:** `{w.get('tools_used', 'none')}`"
    if node_name == "synthesizer":
        quiz_count = len(output.get("quiz", []))
        return f"Synthesized blueprint and generated **{quiz_count}** diagnostic quiz questions."
    if node_name == "reviewer":
        rev = output.get("review", {})
        status_text = "Approved" if rev.get("passed") else "Revision requested"
        return f"**Verdict:** {status_text} ({rev.get('overall_score', 0)}/10)\n\n{rev.get('revision_notes', '')}"
    if node_name == "refiner":
        return "Applied reviewer feedback to strengthen the learning blueprint."
    return "Step completed."


_init_state()

st.title("Adaptive tech learning studio", icon=":material/school:")
st.caption(
    f"Multi-agent curriculum architect for programming languages and frameworks — powered by Groq (`{GROQ_MODEL}`)."
)

if not has_groq_key():
    st.error(
        "No `GROQ_API_KEY` found. Add `GROQ_API_KEY` to `.streamlit/secrets.toml` locally "
        "or configure it under App Settings -> Secrets in Streamlit Cloud.",
        icon=":material/key:",
    )

with st.container(border=True):
    st.markdown("**Quick-start stack transitions**")
    with st.container(horizontal=True):
        for preset_name in PRESETS:
            st.button(
                preset_name,
                key=f"preset_{preset_name}",
                icon=":material/bolt:",
                on_click=_apply_preset,
                args=(preset_name,),
            )

    with st.form("learning_request_form", border=False):
        col_src, col_tgt = st.columns(2)
        with col_src:
            source_stack = st.text_input(
                "Your current language or stack",
                key="source_input",
                placeholder="e.g. Python, React SPA, Java, NumPy",
            )
        with col_tgt:
            target_tech = st.text_input(
                "Target language or framework",
                key="target_input",
                placeholder="e.g. Rust, LangGraph, Next.js, FastAPI, PyTorch",
            )

        goal = st.text_area(
            "What do you want to build or master?",
            key="goal_input",
            height=90,
            placeholder="Describe your concrete learning goal or project...",
        )

        col_level, col_focus = st.columns([1, 2], vertical_alignment="top")
        with col_level:
            level = st.segmented_control(
                "Experience level in target tech",
                options=["Beginner", "Intermediate", "Advanced"],
                key="level_input",
            )
        with col_focus:
            focus_areas = st.pills(
                "Learning focus areas",
                options=FOCUS_OPTIONS,
                selection_mode="multi",
                key="focus_input",
            )

        submitted = st.form_submit_button(
            "Generate learning blueprint",
            type="primary",
            icon=":material/rocket_launch:",
            width="stretch",
        )

if submitted:
    clean_goal = (goal or "").strip()
    clean_src = (source_stack or "").strip() or "General programming"
    clean_tgt = (target_tech or "").strip()
    selected_level = level or "Intermediate"
    selected_focus = list(focus_areas or FOCUS_OPTIONS)

    if not clean_goal or not clean_tgt:
        st.warning("Please specify both a target language/framework and your learning goal.", icon=":material/info:")
    elif not has_groq_key():
        st.error("Cannot run agents without `GROQ_API_KEY` configured in secrets.", icon=":material/error:")
    else:
        st.session_state["quiz_checked"] = False
        collected_state: dict[str, Any] = {
            "goal": clean_goal,
            "source_stack": clean_src,
            "target_tech": clean_tgt,
            "level": selected_level,
            "focus_areas": selected_focus,
            "track": "",
            "diagnosis": "",
            "worker_outputs": [],
            "blueprint": "",
            "quiz": [],
            "review": {},
            "revision_count": 0,
            "trace": [],
            "steps": [],
        }

        started_at = time.perf_counter()
        try:
            with st.status(":shimmer[Running multi-agent curriculum pipeline]", type="compact") as pipeline_status:
                for node_name, output in stream_learning_workflow(
                    goal=clean_goal,
                    source_stack=clean_src,
                    target_tech=clean_tgt,
                    level=selected_level,
                    focus_areas=selected_focus,
                ):
                    label = NODE_LABELS.get(node_name, node_name)
                    detail = _summarize_node_step(node_name, output)

                    if "track" in output:
                        collected_state["track"] = output["track"]
                    if "diagnosis" in output:
                        collected_state["diagnosis"] = output["diagnosis"]
                    if "worker_outputs" in output:
                        collected_state["worker_outputs"].extend(output["worker_outputs"])
                    if "blueprint" in output:
                        collected_state["blueprint"] = output["blueprint"]
                    if "quiz" in output:
                        collected_state["quiz"] = output["quiz"]
                    if "review" in output:
                        collected_state["review"] = output["review"]
                    if "revision_count" in output:
                        collected_state["revision_count"] += output["revision_count"]
                    if "trace" in output:
                        collected_state["trace"].extend(output["trace"])

                    collected_state["steps"].append({"label": label, "detail": detail})
                    step_box = pipeline_status.status(label, type="step", state="complete")
                    step_box.markdown(detail)

                elapsed = round(time.perf_counter() - started_at, 1)
                collected_state["elapsed_seconds"] = elapsed
                pipeline_status.update(
                    label=f"Completed multi-agent workflow in {elapsed}s",
                    state="complete",
                )
            st.session_state["last_result"] = collected_state
        except Exception as exc:
            st.error(f"Agent execution failed: {exc}", icon=":material/error:")

result = st.session_state.get("last_result")
if result:
    review = result.get("review", {})
    overall = review.get("overall_score", 0)
    revisions = result.get("revision_count", 0)
    review_delta = "Approved first pass" if revisions == 0 else f"Refined {revisions}x"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Routed track", result.get("track", "—"), border=True, height="stretch")
    c2.metric("Parallel specialists", f"{len(result.get('worker_outputs', []))} agents", border=True, height="stretch")
    c3.metric("Reviewer score", f"{overall}/10", delta=review_delta, border=True, height="stretch")
    c4.metric("Total runtime", f"{result.get('elapsed_seconds', 0)}s", border=True, height="stretch")

    tab_blueprint, tab_quiz, tab_telemetry, tab_trace = st.tabs(
        ["Learning blueprint", "Diagnostic quiz", "Rubric & telemetry", "Agent trace"]
    )

    with tab_blueprint:
        if result.get("diagnosis"):
            st.info(result["diagnosis"], icon=":material/psychology:", title="Learner gap diagnosis")
        st.markdown(result.get("blueprint", ""))
        st.download_button(
            "Download blueprint (.md)",
            data=result.get("blueprint", ""),
            file_name=f"{result['target_tech'].lower().replace(' ', '_')}_learning_blueprint.md",
            mime="text/markdown",
            icon=":material/download:",
        )

    with tab_quiz:
        questions = result.get("quiz", [])
        if not questions:
            st.caption("No quiz questions were generated for this run.")
        else:
            st.caption("Test your grasp of the mental-model bridge and code lab before moving on.")
            for idx, q in enumerate(questions):
                st.radio(
                    f"Q{idx + 1}. {q['question']}",
                    options=q["options"],
                    index=None,
                    key=f"quiz_answer_{idx}",
                )

            if st.button("Check quiz answers", key="check_quiz_btn", type="primary", icon=":material/fact_check:"):
                st.session_state["quiz_checked"] = True

            if st.session_state.get("quiz_checked"):
                correct_count = 0
                for idx, q in enumerate(questions):
                    chosen = st.session_state.get(f"quiz_answer_{idx}")
                    expected = q["options"][q["correct_index"]]
                    if chosen == expected:
                        correct_count += 1
                        st.success(f"Q{idx + 1}: Correct — {q['explanation']}", icon=":material/check_circle:")
                    else:
                        st.error(
                            f"Q{idx + 1}: Expected **{expected}** — {q['explanation']}",
                            icon=":material/cancel:",
                        )
                st.metric("Quiz score", f"{correct_count} / {len(questions)}", border=True)

    with tab_telemetry:
        if review:
            rubric_df = pd.DataFrame(
                {
                    "Dimension": [
                        "Mental-model alignment",
                        "Technical accuracy",
                        "Hands-on practicality",
                        "Level calibration",
                    ],
                    "Score": [
                        review.get("mental_model_alignment", 0),
                        review.get("technical_accuracy", 0),
                        review.get("hands_on_practicality", 0),
                        review.get("level_calibration", 0),
                    ],
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": rubric_df},
                    "xAxis": {"type": "value", "min": 0, "max": 10},
                    "yAxis": {"type": "category", "inverse": True},
                    "series": [{"type": "bar", "encode": {"x": "Score", "y": "Dimension"}}],
                },
                height=240,
                alt="Pedagogical reviewer scores across four quality dimensions out of 10",
            )
            st.caption(f"Reviewer notes: {review.get('revision_notes', 'None')}")

        worker_rows = [
            {
                "Specialist agent": w.get("role", ""),
                "Assigned section": w.get("title", ""),
                "Tools invoked": w.get("tools_used", ""),
            }
            for w in result.get("worker_outputs", [])
        ]
        if worker_rows:
            st.dataframe(
                pd.DataFrame(worker_rows),
                hide_index=True,
                alt="Table of second-level specialist agents, their assigned sections, and tools invoked",
            )

    with tab_trace:
        steps = result.get("steps", [])
        for step in steps:
            with st.status(step["label"], type="step", state="complete"):
                st.markdown(step["detail"])
