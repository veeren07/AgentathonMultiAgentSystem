"""Multi-Agent Architecture page explaining the patterns, tools, and design benefits."""

import pandas as pd
import streamlit as st

from agents.graph import get_architecture_mermaid
from agents.llm import GROQ_MODEL

st.title("Multi-agent architecture", icon=":material/hub:")
st.caption(
    "Why a single prompt falls short for cross-stack technology learning — and how four coordinated patterns solve it."
)

with st.container(border=True):
    st.subheader("The domain problem", icon=":material/psychology_alt:")
    st.markdown(
        "Experienced engineers learning a new language or framework (for example, **Python to Rust**, "
        "**Plain Python to LangGraph**, or **React SPA to Next.js App Router**) rarely struggle with basic syntax. "
        "They get blocked by **mental-model mismatches**, **unverified code examples**, and **subtle runtime traps** "
        "(such as Rust borrowing vs Python GC, Next.js server/client boundaries, or LangGraph state mutation bugs). "
        "A single generic prompt produces bloated tutorials that miss the learner's prior stack and never verify their own output."
    )

st.subheader("Design benefits of this multi-agent system", icon=":material/verified:")

benefits = [
    (
        ":material/bolt: Parallel speedup via Send fan-out",
        "After the Router diagnoses the gap, LangGraph dispatches three independent specialist agents concurrently "
        "via `Send(...)`, cutting wall-clock latency compared to sequential single-agent chaining.",
    ),
    (
        ":material/build: Second-level tool & prompt specialization",
        "Each worker uses a focused system prompt and domain-specific tools (`lookup_paradigm_bridge`, "
        "`lookup_framework_reference`, `verify_python_syntax`, `lookup_anti_patterns`) instead of one overloaded agent.",
    ),
    (
        ":material/fact_check: Quality assurance via Maker-Checker reflection",
        "A dedicated Pedagogical Reviewer scores the synthesized blueprint across 4 rubric dimensions using strict "
        "`json_schema` structured output and triggers a targeted Curriculum Refiner loop whenever the score falls below 8/10.",
    ),
    (
        ":material/layers: Context isolation per specialist",
        "Workers spawned by `Send` receive only their scoped packet (goal, source/target stacks, diagnosis, and "
        "assignment), preventing intermediate tool noise from distracting sibling agents.",
    ),
]

with st.grid(2):
    for title, body in benefits:
        with st.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            st.markdown(body)

st.subheader("Workflow topology", icon=":material/account_tree:")
st.mermaid_chart(
    get_architecture_mermaid(),
    alt="LangGraph multi-agent flowchart from router planner through three parallel specialist workers, synthesizer, reviewer, and conditional refiner loop",
)

st.subheader("Agent and tool inventory", icon=":material/table_chart:")
inventory_df = pd.DataFrame(
    [
        {
            "Node": "router_planner",
            "Pattern role": "Router + Orchestrator",
            "Model / mode": f"{GROQ_MODEL} (strict json_schema)",
            "Tools": "Structured CurriculumPlan",
        },
        {
            "Node": "mental_model_worker",
            "Pattern role": "2nd-level Specialist",
            "Model / mode": f"{GROQ_MODEL} (tool-calling agent)",
            "Tools": "lookup_paradigm_bridge",
        },
        {
            "Node": "code_lab_worker",
            "Pattern role": "2nd-level Specialist",
            "Model / mode": f"{GROQ_MODEL} (tool-calling agent)",
            "Tools": "lookup_framework_reference, verify_python_syntax",
        },
        {
            "Node": "pitfall_worker",
            "Pattern role": "2nd-level Specialist",
            "Model / mode": f"{GROQ_MODEL} (tool-calling agent)",
            "Tools": "lookup_anti_patterns, lookup_framework_reference",
        },
        {
            "Node": "synthesizer",
            "Pattern role": "Combiner + Quiz Generator",
            "Model / mode": f"{GROQ_MODEL} (text + json_schema)",
            "Tools": "Structured QuizSet",
        },
        {
            "Node": "reviewer",
            "Pattern role": "Maker-Checker Gate",
            "Model / mode": f"{GROQ_MODEL} (strict json_schema)",
            "Tools": "Structured ReviewReport",
        },
        {
            "Node": "refiner",
            "Pattern role": "Reflection Improver",
            "Model / mode": f"{GROQ_MODEL} (conditional loop)",
            "Tools": "Uses reviewer revision_notes",
        },
    ]
)
st.dataframe(
    inventory_df,
    hide_index=True,
    alt="Inventory of the seven LangGraph nodes, their pattern roles, model configurations, and assigned tools",
)
