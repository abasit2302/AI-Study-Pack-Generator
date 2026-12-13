"""
app.py — Streamlit front end (main file) for the AI Study Pack Generator.
Run locally:   streamlit run app.py
Deploy:        Streamlit Community Cloud, main file = app.py
"""

import io
import json
import os

import streamlit as st
from pypdf import PdfReader

from workflow import (DEFAULT_MODELS, STAGES, WorkflowContext, WorkflowError,
                      pack_to_markdown, run_workflow)

st.set_page_config(page_title="AI Study Pack Generator", page_icon="📚",
                   layout="wide")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_api_key(typed: str) -> str:
    if typed.strip():
        return typed.strip()
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.environ.get("GROQ_API_KEY", "")


def read_file(upload) -> str:
    try:
        if upload.name.lower().endswith(".pdf"):
            reader = PdfReader(io.BytesIO(upload.getvalue()))
            return "\n".join((p.extract_text() or "") for p in reader.pages)
        return upload.getvalue().decode("utf-8", errors="ignore")
    except Exception as e:
        st.warning(f"Could not read {upload.name}: {e}")
        return ""


ICONS = {"pending": "⏳", "running": "🔄", "ok": "✅", "warning": "⚠️", "failed": "❌"}

# ---------------------------------------------------------------------------
# Sidebar — personalization & settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("👤 Learner Profile")
    level = st.selectbox("Level", ["School", "College / Intermediate",
                                   "University", "Postgraduate"], index=2)
    goal = st.selectbox("Goal", ["Exam preparation", "Quick revision",
                                 "Deep understanding", "Assignment / project help"])
    weak_areas = st.text_input("Weak areas (optional)",
                               placeholder="e.g. formulas, diagrams")
    days = st.slider("Days available", 1, 14, 5)

    st.header("🧩 Pack Size")
    n_flash = st.slider("Flashcards", 4, 20, 8)
    n_mcq = st.slider("MCQs", 4, 20, 8)
    n_short = st.slider("Short questions", 2, 10, 4)

    st.header("⚙️ Model")
    main_model = st.selectbox("Main Groq model", DEFAULT_MODELS)
    api_key_in = st.text_input("Groq API key (optional if set in Secrets)",
                               type="password")

# ---------------------------------------------------------------------------
# Main area — inputs
# ---------------------------------------------------------------------------
st.title("📚 AI Study Pack Generator")
st.caption("Multi-stage AI workflow: Planning → Content → Assessment → "
           "Review → Refinement · powered by Groq")

with st.expander("🔍 How the workflow works"):
    st.markdown("""
1. **Planning** — builds subtopics and learning objectives for your profile.
2. **Content Generation** — summary, key concepts, explanations, flashcards.
3. **Assessment** — MCQs and short questions mapped to each objective.
4. **Review** — an AI reviewer scores the pack (0–10) and lists issues.
5. **Refinement** — fixes the issues and adds a study plan; loops back to Review
   if the score is below 8 (max 2 rounds).

Context is passed between stages; each call has retries, JSON repair,
schema validation and fallback models.""")

topic = st.text_input("Topic", placeholder="e.g. Photosynthesis, Binary Search Trees")
uploads = st.file_uploader("Upload notes (PDF / TXT / MD)",
                           type=["pdf", "txt", "md"], accept_multiple_files=True)
pasted = st.text_area("Or paste notes", height=120)

if st.button("✨ Generate Study Pack", type="primary", use_container_width=True):
    notes = "\n\n".join(read_file(u) for u in uploads or []) + "\n" + pasted
    api_key = get_api_key(api_key_in)

    if not topic.strip() and not notes.strip():
        st.error("Please enter a topic or add some notes.")
        st.stop()
    if not api_key:
        st.error("No Groq API key found. Add it in the sidebar or in Secrets.")
        st.stop()

    models = [main_model] + [m for m in DEFAULT_MODELS if m != main_model]
    ctx = WorkflowContext(topic=topic.strip(), notes=notes.strip(), level=level,
                          goal=goal, weak_areas=weak_areas, days=days,
                          n_flashcards=n_flash, n_mcqs=n_mcq, n_short=n_short)

    # live progress display
    st.subheader("⚙️ Workflow Progress")
    cols = st.columns(len(STAGES))
    boxes = {s: cols[i].empty() for i, s in enumerate(STAGES)}
    for s in STAGES:
        boxes[s].info(f"{ICONS['pending']} {s}")
    bar = st.progress(0.0)
    done = set()

    def on_update(stage, status, msg):
        text = f"{ICONS.get(status, '')} {stage}"
        box = boxes[stage]
        if status == "ok":
            box.success(text)
            done.add(stage)
        elif status == "warning":
            box.warning(text)
        elif status == "failed":
            box.error(text)
        else:
            box.info(text)
        bar.progress(len(done) / len(STAGES))

    try:
        with st.spinner("Running AI workflow..."):
            run_workflow(ctx, api_key, models, on_update)
        bar.progress(1.0)
        st.session_state["ctx"] = ctx
        st.session_state.pop("quiz_answers", None)
    except WorkflowError as e:
        st.error(f"Workflow stopped: {e}")
        with st.expander("Workflow log"):
            st.code("\n".join(ctx.logs))
        st.stop()
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        st.stop()

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
ctx = st.session_state.get("ctx")
if ctx:
    pack = ctx.final_pack
    content, assess, plan = pack["content"], pack["assessment"], pack["plan"]

    for w in ctx.warnings:
        st.warning(w)

    st.header(f"📘 {pack.get('title', 'Study Pack')}")
    score = ctx.review.get("score", "—") if ctx.review else "—"
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Review score", f"{score}/10")
    m2.metric("Review rounds", len(ctx.review_history))
    m3.metric("MCQs", len(assess.get("mcqs", [])))
    m4.metric("Total time", f"{sum(ctx.timings.values()):.0f}s")

    tabs = st.tabs(["🎯 Plan", "📝 Content", "🃏 Flashcards", "✅ Quiz",
                    "✍️ Short Qs", "📅 Study Plan", "🔎 Review", "🪵 Log"])

    with tabs[0]:
        st.write(f"**Difficulty:** {plan.get('difficulty', '')}")
        st.write("**Subtopics:** " + ", ".join(plan.get("subtopics", [])))
        for o in plan.get("objectives", []):
            st.markdown(f"- **{o.get('id')}** {o.get('objective')} "
                        f"*({o.get('bloom', '')})*")
        if plan.get("focus_notes"):
            st.info(plan["focus_notes"])

    with tabs[1]:
        st.subheader("Summary")
        st.write(content.get("summary", ""))
        st.subheader("Key Concepts")
        for k in content.get("key_concepts", []):
            st.markdown(f"- **{k.get('term')}**: {k.get('definition')}")
        st.subheader("Explanations")
        for e in content.get("explanations", []):
            with st.expander(e.get("subtopic", "Subtopic")):
                st.write(e.get("explanation", ""))
                st.markdown(f"> **Example:** {e.get('example', '')}")

    with tabs[2]:
        for i, f in enumerate(content.get("flashcards", []), 1):
            with st.expander(f"{i}. {f.get('front')}"):
                st.write(f.get("back"))

    with tabs[3]:
        answers = st.session_state.setdefault("quiz_answers", {})
        mcqs = assess.get("mcqs", [])
        with st.form("quiz"):
            for i, q in enumerate(mcqs):
                answers[i] = st.radio(f"**Q{i+1}. {q.get('question')}**",
                                      q.get("options", []), index=None, key=f"q{i}")
            submitted = st.form_submit_button("Check answers")
        if submitted:
            correct = 0
            for i, q in enumerate(mcqs):
                right = str(q.get("answer", "")).strip().upper()[:1]
                chosen = (answers.get(i) or "").strip()[:1].upper()
                if chosen == right:
                    correct += 1
                    st.success(f"Q{i+1}: Correct ✅")
                else:
                    st.error(f"Q{i+1}: You chose {chosen or '—'}, answer is {right}. "
                             f"{q.get('explanation', '')}")
            st.metric("Your score", f"{correct}/{len(mcqs)}")

    with tabs[4]:
        for i, q in enumerate(assess.get("short_questions", []), 1):
            with st.expander(f"{i}. {q.get('question')}"):
                st.write(q.get("model_answer"))

    with tabs[5]:
        for d in pack.get("study_plan", []):
            st.markdown(f"**Day {d.get('day')} — {d.get('focus', '')}**  \n"
                        f"{d.get('tasks', '')}")
        if pack.get("exam_tips"):
            st.subheader("💡 Exam Tips")
            for t in pack["exam_tips"]:
                st.markdown(f"- {t}")

    with tabs[6]:
        for r, rev in enumerate(ctx.review_history, 1):
            st.markdown(f"**Round {r}: score {rev.get('score')}/10 — "
                        f"{rev.get('verdict', '')}**")
            for iss in rev.get("issues", []):
                st.markdown(f"- `{iss.get('location', '')}` {iss.get('problem', '')} "
                            f"→ *{iss.get('fix', '')}*")
        if pack.get("changes_made"):
            st.subheader("Changes made in refinement")
            for c in pack["changes_made"]:
                st.markdown(f"- {c}")

    with tabs[7]:
        st.json({"stage_status": ctx.stage_status, "timings_sec": ctx.timings})
        st.code("\n".join(ctx.logs))

    st.divider()
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download study pack (.md)", pack_to_markdown(ctx),
                       file_name="study_pack.md", mime="text/markdown",
                       use_container_width=True)
    d2.download_button("⬇️ Download full workflow output (.json)",
                       json.dumps(ctx.to_dict(), indent=2),
                       file_name="study_pack_workflow.json",
                       mime="application/json", use_container_width=True)
