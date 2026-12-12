# Adaptive Tech Learning Studio

A LangGraph + Streamlit multi-agent application for **Learning -> Technology Languages & Frameworks**, powered by Groq (`openai/gpt-oss-120b`).

## Why Multi-Agent?

Instead of a single generic tutorial prompt, this studio coordinates four patterns:

1. **Router + Orchestrator (`router_planner`):** Diagnoses the learner's mental-model gap from their current stack to the target technology, routes to a specialized track, and dispatches 3 targeted tasks.
2. **Parallel Fan-Out (`Send` + 2nd-level tool-using specialists):**
   - **Mental-Model Translator** (`lookup_paradigm_bridge`) — maps prior stack concepts to target idioms.
   - **Code & Lab Architect** (`lookup_framework_reference`, `verify_python_syntax`) — writes syntax-verified hands-on labs.
   - **Pitfall & Production Advisor** (`lookup_anti_patterns`, `lookup_framework_reference`) — flags subtle bugs and gotchas.
3. **Combiner + Structured Quiz (`synthesizer`):** Merges the parallel contributions into a Learning Blueprint and generates a 3-question diagnostic quiz.
4. **Maker-Checker Reflection (`reviewer` -> `refiner`):** Scores the blueprint across 4 pedagogical dimensions via strict `json_schema` output and triggers a refinement pass if the overall score is below 8/10.

## Local Setup & Run

```powershell
# From the workspace root (using the signed Python 3.14 .venv)
..\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Secrets are read from `.streamlit/secrets.toml` (already git-ignored via `.gitignore`).

## Deploy to GitHub & Streamlit Community Cloud

1. **Push `tech_learning_studio` to GitHub** (`.gitignore` excludes `.streamlit/secrets.toml` and `.env`).
2. Go to [share.streamlit.io](https://share.streamlit.io), click **Create app**, choose your repo, branch, and main file `streamlit_app.py`.
3. Open **Advanced settings -> Secrets** and paste:
   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   ```
4. Click **Deploy**.
