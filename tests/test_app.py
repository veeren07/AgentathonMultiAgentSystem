"""Automated tests for tools, graph helpers, and Streamlit AppTest UI."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from agents.tools import (  # noqa: E402
    lookup_anti_patterns,
    lookup_framework_reference,
    lookup_paradigm_bridge,
    verify_python_syntax,
)


def test_tools_return_grounded_content() -> None:
    bridge = lookup_paradigm_bridge.invoke({"source_stack": "Python", "target_tech": "Rust"})
    assert "ownership" in bridge.lower()

    ref = lookup_framework_reference.invoke({"tech": "LangGraph"})
    assert "StateGraph" in ref

    trap = lookup_anti_patterns.invoke({"tech": "FastAPI"})
    assert "event loop" in trap.lower()

    ok = verify_python_syntax.invoke({"code": "def add(a: int, b: int) -> int:\n    return a + b\n"})
    assert ok.startswith("SYNTAX OK")

    bad = verify_python_syntax.invoke({"code": "def broken(:\n    pass"})
    assert bad.startswith("SYNTAX ERROR")


def test_app_renders_both_pages_and_runs_mocked_workflow() -> None:
    def fake_stream(*args, **kwargs):
        yield (
            "router_planner",
            {
                "track": "ai_agents_ml",
                "diagnosis": "Shift from sequential scripts to typed graph state.",
                "assignments": [
                    {"role": "mental_model_translator", "title": "State bridge", "instruction": "Map concepts."},
                    {"role": "code_lab_architect", "title": "Mini graph lab", "instruction": "Build a lab."},
                    {"role": "pitfall_advisor", "title": "Graph pitfalls", "instruction": "List traps."},
                ],
                "trace": [{"agent": "Router & Planner", "detail": "Routed to ai_agents_ml."}],
            },
        )
        yield (
            "mental_model_worker",
            {
                "worker_outputs": [
                    {
                        "role": "Mental-Model Translator",
                        "title": "State bridge",
                        "content": "TypedDict state replaces global dicts.",
                        "tools_used": "lookup_paradigm_bridge",
                    }
                ],
                "trace": [{"agent": "Mental-Model Translator", "detail": "Done."}],
            },
        )
        yield (
            "synthesizer",
            {
                "blueprint": "## Learning Roadmap\n- Step 1: Learn StateGraph.",
                "quiz": [
                    {
                        "question": "How do Send workers communicate with shared state?",
                        "options": [
                            "They mutate global variables",
                            "They return partial dicts merged via reducers",
                            "They read the parent state directly",
                            "They bypass StateGraph",
                        ],
                        "correct_index": 1,
                        "explanation": "Send workers receive only their payload and return partial updates merged by reducers.",
                    }
                ],
                "trace": [{"agent": "Curriculum Synthesizer", "detail": "Synthesized."}],
            },
        )
        yield (
            "reviewer",
            {
                "review": {
                    "mental_model_alignment": 9,
                    "technical_accuracy": 9,
                    "hands_on_practicality": 8,
                    "level_calibration": 9,
                    "overall_score": 9,
                    "passed": True,
                    "revision_notes": "Approved as-is.",
                },
                "trace": [{"agent": "Pedagogical Reviewer", "detail": "Approved (9/10)."}],
            },
        )

    with patch("agents.graph.stream_learning_workflow", side_effect=fake_stream):
        at = AppTest.from_file(str(PROJECT_DIR / "streamlit_app.py"), default_timeout=15).run()
        assert not at.exception
        assert any("Adaptive tech learning studio" in h.value for h in at.title)

        # Submit the form
        at.form_submit_button[0].click().run()
        assert not at.exception
        assert len(at.metric) >= 4
        assert at.metric[2].value == "9/10"
        assert len(at.echarts_chart) == 1

        # Switch to Architecture page
        at.switch_page("app_pages/architecture.py").run()
        assert not at.exception
        assert any("Multi-agent architecture" in h.value for h in at.title)
