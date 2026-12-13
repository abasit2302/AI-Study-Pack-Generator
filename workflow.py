"""
workflow.py — Multi-stage AI workflow for personalized study-pack generation.

Stages:  1. Planning -> 2. Content Generation -> 3. Assessment
         -> 4. Review -> 5. Refinement (loops back to Review if needed)

Each stage reads from and writes to a shared WorkflowContext (context passing).
Every LLM call has retries, JSON repair, schema validation and model fallback
(error handling). LLM provider: Groq (https://console.groq.com).
"""

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from groq import Groq

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Best -> weakest. The app tries them in this order and skips any that are
# not available on the user's Groq account.
PREFERRED_MODELS = [
    "openai/gpt-oss-120b",
    "moonshotai/kimi-k2-instruct-0905",
    "llama-3.3-70b-versatile",
    "qwen/qwen3-32b",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "openai/gpt-oss-20b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "llama-3.1-8b-instant",
]
DEFAULT_MODELS = PREFERRED_MODELS  # kept for backward compatibility

# Groq models that are not text-chat models (speech, safety guards, tools)
NON_CHAT_WORDS = ("whisper", "tts", "playai", "orpheus", "guard", "compound",
                  "distil", "safeguard")
MAX_RETRIES = 3            # retries per model
MAX_REFINE_ROUNDS = 2      # review -> refine loops
QUALITY_THRESHOLD = 8      # review score (out of 10) needed to stop refining
MAX_NOTE_CHARS = 25000     # notes are trimmed to stay inside token limits


class WorkflowError(Exception):
    """Raised when a stage cannot produce valid output after all retries."""


# ---------------------------------------------------------------------------
# Shared context (passed through every stage)
# ---------------------------------------------------------------------------
@dataclass
class WorkflowContext:
    # ---- user inputs / personalization ----
    topic: str
    notes: str = ""
    level: str = "University"
    goal: str = "Exam preparation"
    weak_areas: str = ""
    days: int = 5
    n_flashcards: int = 8
    n_mcqs: int = 8
    n_short: int = 4

    # ---- stage outputs ----
    plan: dict = field(default_factory=dict)
    content: dict = field(default_factory=dict)
    assessment: dict = field(default_factory=dict)
    review: dict = field(default_factory=dict)
    review_history: list = field(default_factory=list)
    final_pack: dict = field(default_factory=dict)

    # ---- run info ----
    models_used: list = field(default_factory=list)    # filled in automatically
    stage_status: dict = field(default_factory=dict)   # stage -> ok / warning / failed
    timings: dict = field(default_factory=dict)        # stage -> seconds
    logs: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def log(self, msg: str):
        self.logs.append(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def learner_profile(self) -> str:
        return (f"Level: {self.level}\nGoal: {self.goal}\n"
                f"Weak areas to focus on: {self.weak_areas or 'none given'}\n"
                f"Days available: {self.days}")

    def to_dict(self) -> dict:
        return {
            "inputs": {"topic": self.topic, "level": self.level, "goal": self.goal,
                       "weak_areas": self.weak_areas, "days": self.days},
            "plan": self.plan, "content": self.content,
            "assessment": self.assessment, "review": self.review,
            "review_history": self.review_history, "final_pack": self.final_pack,
            "models_used": self.models_used,
            "stage_status": self.stage_status, "timings": self.timings,
            "logs": self.logs, "warnings": self.warnings,
        }


# ---------------------------------------------------------------------------
# LLM client with retries, JSON repair and model fallback
# ---------------------------------------------------------------------------
def _is_unavailable_error(e: Exception) -> bool:
    """True when the model itself cannot be used (removed, not found, no access)."""
    s = str(e).lower()
    code = getattr(e, "status_code", None)
    return code in (400, 403, 404) and "model" in s or any(w in s for w in (
        "model_not_found", "does not exist", "decommissioned", "not found",
        "model_decommissioned", "not supported", "no access"))


def _is_rate_limit(e: Exception) -> bool:
    return getattr(e, "status_code", None) == 429 or "rate limit" in str(e).lower()


class LLMClient:
    def __init__(self, api_key: str, models: Optional[list] = None):
        if not api_key:
            raise WorkflowError("Groq API key is missing.")
        self.client = Groq(api_key=api_key)
        self.models = models or self.discover_models()
        self.dead = set()          # models that failed for good in this run
        self.used = []             # models that actually answered (for the log)

    def discover_models(self) -> list:
        """
        Ask Groq which models this key can use, then order them:
        preferred models first (best -> weakest), then any other chat models.
        If the list call fails, fall back to the built-in preference list.
        """
        try:
            available = {m.id for m in self.client.models.list().data
                         if getattr(m, "active", True)}
        except Exception:
            return list(PREFERRED_MODELS)
        ordered = [m for m in PREFERRED_MODELS if m in available]
        extras = sorted(m for m in available if m not in ordered
                        and not any(w in m.lower() for w in NON_CHAT_WORDS))
        return ordered + extras or list(PREFERRED_MODELS)

    @staticmethod
    def _parse_json(text: str) -> dict:
        """Parse JSON, repairing common problems (code fences, extra text)."""
        text = (text or "").strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, re.DOTALL)   # grab outer object
            if match:
                return json.loads(match.group(0))
            raise

    def ask_json(self, system: str, user: str, validator: Callable[[dict], list],
                 ctx: WorkflowContext, temperature: float = 0.4) -> dict:
        """
        Call the LLM and return a dict that passes `validator`.
        validator(data) returns a list of problems ([] means valid).
        Tries each model MAX_RETRIES times with exponential backoff.
        """
        last_error = "unknown error"
        for model in self.models:
            if model in self.dead:
                continue  # already failed earlier in this run -> skip
            messages = [
                {"role": "system", "content": system + "\nRespond with valid JSON only."},
                {"role": "user", "content": user},
            ]
            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    resp = self.client.chat.completions.create(
                        model=model, messages=messages, temperature=temperature,
                        response_format={"type": "json_object"}, max_tokens=8000,
                    )
                    data = self._parse_json(resp.choices[0].message.content)
                    problems = validator(data)
                    if not problems:
                        if model not in self.used:
                            self.used.append(model)
                        ctx.models_used = list(self.used)
                        return data
                    # ask the model to fix its own output (self-correction)
                    last_error = "schema problems: " + "; ".join(problems[:5])
                    ctx.log(f"   {model} attempt {attempt}: {last_error}")
                    messages += [
                        {"role": "assistant", "content": json.dumps(data)},
                        {"role": "user", "content": "Fix these problems and return "
                         "the full corrected JSON: " + "; ".join(problems[:10])},
                    ]
                except json.JSONDecodeError as e:
                    last_error = f"invalid JSON ({e})"
                    ctx.log(f"   {model} attempt {attempt}: {last_error}")
                except Exception as e:  # API errors, rate limits, timeouts
                    last_error = f"{type(e).__name__}: {e}"
                    ctx.log(f"   {model} attempt {attempt}: {last_error[:200]}")
                    if _is_unavailable_error(e):
                        self.dead.add(model)   # never try this model again this run
                        break                  # go straight to the next model
                    if _is_rate_limit(e) and attempt >= 2:
                        break                  # don't wait long; next model has its own limit
                time.sleep(min(2 ** attempt, 8))  # backoff
            ctx.log(f"   switching from {model} to next model")
        raise WorkflowError(f"All models failed. Last error: {last_error}")


# ---------------------------------------------------------------------------
# Validators (schema checks for each stage)
# ---------------------------------------------------------------------------
def _need(data, keys):
    return [f"missing '{k}'" for k in keys if not data.get(k)]


def validate_plan(d):
    p = _need(d, ["title", "subtopics", "objectives", "difficulty"])
    for i, o in enumerate(d.get("objectives", [])):
        if not isinstance(o, dict) or not o.get("id") or not o.get("objective"):
            p.append(f"objective {i+1} needs 'id' and 'objective'")
    return p


def validate_content(d):
    p = _need(d, ["summary", "key_concepts", "explanations", "flashcards"])
    if len(d.get("flashcards", [])) < 3:
        p.append("need more flashcards")
    for i, f in enumerate(d.get("flashcards", [])):
        if not f.get("front") or not f.get("back"):
            p.append(f"flashcard {i+1} needs 'front' and 'back'")
    return p


def validate_assessment(d):
    p = _need(d, ["mcqs", "short_questions"])
    for i, q in enumerate(d.get("mcqs", [])):
        opts = q.get("options", [])
        if len(opts) != 4:
            p.append(f"MCQ {i+1} must have exactly 4 options")
        if str(q.get("answer", "")).strip().upper()[:1] not in "ABCD" or not q.get("answer"):
            p.append(f"MCQ {i+1} answer must be A, B, C or D")
    for i, q in enumerate(d.get("short_questions", [])):
        if not q.get("question") or not q.get("model_answer"):
            p.append(f"short question {i+1} needs 'question' and 'model_answer'")
    return p


def validate_review(d):
    p = []
    try:
        s = float(d.get("score", -1))
        if not 0 <= s <= 10:
            p.append("score must be 0-10")
    except (TypeError, ValueError):
        p.append("score must be a number")
    if "issues" not in d or not isinstance(d["issues"], list):
        p.append("'issues' must be a list")
    return p


def validate_refined(d):
    return validate_content(d.get("content", {})) + \
        validate_assessment(d.get("assessment", {})) + \
        _need(d, ["study_plan", "exam_tips"])


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
SYSTEM = "You are an expert teacher and instructional designer."


def stage_planning(ctx: WorkflowContext, llm: LLMClient):
    notes = ctx.notes[:MAX_NOTE_CHARS]
    user = f"""Create a learning plan for a personalized study pack.

Topic: {ctx.topic or 'derive it from the notes'}
{ctx.learner_profile()}
Student notes (main source if given):
\"\"\"{notes or 'No notes given — use reliable general knowledge.'}\"\"\"

Return JSON:
{{"title": "...", "difficulty": "beginner|intermediate|advanced",
  "subtopics": ["..."],
  "objectives": [{{"id": "O1", "objective": "Student can ...", "bloom": "remember|understand|apply|analyze"}}],
  "focus_notes": "how to adapt for this learner (weak areas, goal)"}}
Use 4-7 subtopics and 4-8 objectives. Give extra weight to the weak areas."""
    ctx.plan = llm.ask_json(SYSTEM, user, validate_plan, ctx)


def stage_content(ctx: WorkflowContext, llm: LLMClient):
    user = f"""Using this learning plan, write the study content.

PLAN: {json.dumps(ctx.plan)}
{ctx.learner_profile()}
Notes (if any): \"\"\"{ctx.notes[:MAX_NOTE_CHARS]}\"\"\"

Return JSON:
{{"summary": "150-250 words",
  "key_concepts": [{{"term": "...", "definition": "...", "objective_id": "O1"}}],
  "explanations": [{{"subtopic": "...", "explanation": "clear explanation", "example": "concrete example"}}],
  "flashcards": [{{"front": "...", "back": "...", "objective_id": "O1"}}]}}
Write exactly {ctx.n_flashcards} flashcards and one explanation per subtopic.
Cover every objective. Match the {ctx.level} level."""
    ctx.content = llm.ask_json(SYSTEM, user, validate_content, ctx)


def stage_assessment(ctx: WorkflowContext, llm: LLMClient):
    user = f"""Create assessments aligned to the plan and content.

OBJECTIVES: {json.dumps(ctx.plan.get('objectives', []))}
KEY CONCEPTS: {json.dumps(ctx.content.get('key_concepts', []))}
{ctx.learner_profile()}

Return JSON:
{{"mcqs": [{{"question": "...", "options": ["A) ...", "B) ...", "C) ...", "D) ..."],
            "answer": "A", "explanation": "...", "objective_id": "O1", "bloom": "apply"}}],
  "short_questions": [{{"question": "...", "model_answer": "2-4 sentences", "objective_id": "O2"}}]}}
Write exactly {ctx.n_mcqs} MCQs and {ctx.n_short} short questions.
Mix Bloom levels, use plausible distractors, vary the correct letter."""
    ctx.assessment = llm.ask_json(SYSTEM, user, validate_assessment, ctx)


def stage_review(ctx: WorkflowContext, llm: LLMClient):
    user = f"""Act as a strict reviewer. Check this study pack.

LEARNER: {ctx.learner_profile()}
PLAN: {json.dumps(ctx.plan)}
CONTENT: {json.dumps(ctx.content)}
ASSESSMENT: {json.dumps(ctx.assessment)}

Check: factual accuracy, every objective covered, MCQ answers correct and
unambiguous, difficulty fits the level, weak areas addressed, clarity.
Return JSON:
{{"score": 0-10, "verdict": "approve|revise",
  "coverage": {{"O1": true}},
  "issues": [{{"location": "e.g. mcqs[2]", "problem": "...", "fix": "..."}}],
  "strengths": ["..."]}}"""
    ctx.review = llm.ask_json("You are a careful academic reviewer.", user,
                              validate_review, ctx, temperature=0.1)
    ctx.review_history.append(ctx.review)


def stage_refinement(ctx: WorkflowContext, llm: LLMClient, final: bool):
    user = f"""Improve the study pack by fixing ONLY the reviewer's issues.
Keep everything that is already good.

LEARNER: {ctx.learner_profile()}
CONTENT: {json.dumps(ctx.content)}
ASSESSMENT: {json.dumps(ctx.assessment)}
REVIEW ISSUES: {json.dumps(ctx.review.get('issues', []))}

Return JSON:
{{"content": {{same structure as CONTENT}},
  "assessment": {{same structure as ASSESSMENT}},
  "study_plan": [{{"day": 1, "focus": "...", "tasks": "..."}}],
  "exam_tips": ["..."],
  "changes_made": ["..."]}}
The study plan must have {ctx.days} days, spend more time on the weak areas,
and end with self-testing using the flashcards and MCQs. Give 4-6 exam tips."""
    refined = llm.ask_json(SYSTEM, user, validate_refined, ctx)
    ctx.content = refined["content"]
    ctx.assessment = refined["assessment"]
    ctx.final_pack = {
        "title": ctx.plan.get("title", ctx.topic),
        "plan": ctx.plan,
        "content": ctx.content,
        "assessment": ctx.assessment,
        "study_plan": refined.get("study_plan", []),
        "exam_tips": refined.get("exam_tips", []),
        "changes_made": refined.get("changes_made", []),
    }


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
STAGES = ["Planning", "Content Generation", "Assessment", "Review", "Refinement"]


def run_workflow(ctx: WorkflowContext, api_key: str, models: Optional[list] = None,
                 on_update: Optional[Callable[[str, str, str], None]] = None):
    """
    Runs all stages in order. on_update(stage, status, message) is called so the
    UI can show live progress. Returns the context (check ctx.stage_status).
    """
    notify = on_update or (lambda *a: None)
    llm = LLMClient(api_key, models)
    ctx.log(f"Model order: {', '.join(llm.models)}")

    def run_stage(name, fn, critical=True, *args):
        notify(name, "running", "")
        ctx.log(f"▶ {name} started")
        t0 = time.time()
        try:
            fn(ctx, llm, *args)
            ctx.stage_status[name] = "ok"
            ctx.log(f"✔ {name} finished")
            notify(name, "ok", "")
            return True
        except Exception as e:
            ctx.log(f"✖ {name} failed: {e}")
            if critical:
                ctx.stage_status[name] = "failed"
                notify(name, "failed", str(e))
                raise WorkflowError(f"{name} failed: {e}") from e
            ctx.stage_status[name] = "warning"
            ctx.warnings.append(f"{name} skipped: {e}")
            notify(name, "warning", str(e))
            return False
        finally:
            ctx.timings[name] = round(ctx.timings.get(name, 0) + time.time() - t0, 1)

    # Stages 1-3 are critical: without them there is no study pack
    run_stage("Planning", stage_planning)
    run_stage("Content Generation", stage_content)
    run_stage("Assessment", stage_assessment)

    # Stages 4-5: review/refine loop (non-critical — degrade gracefully)
    for rnd in range(1, MAX_REFINE_ROUNDS + 1):
        ctx.log(f"Review round {rnd}")
        if not run_stage("Review", stage_review, False):
            break
        score = float(ctx.review.get("score", 0))
        ctx.log(f"Review score: {score}/10, {len(ctx.review.get('issues', []))} issues")
        last_round = rnd == MAX_REFINE_ROUNDS
        if not run_stage("Refinement", stage_refinement, False, last_round):
            break
        if score >= QUALITY_THRESHOLD:
            break  # good enough after this refinement

    # Fallback: if refinement never succeeded, still deliver a pack
    if not ctx.final_pack:
        ctx.warnings.append("Delivered the unrefined pack (refinement unavailable).")
        ctx.final_pack = {
            "title": ctx.plan.get("title", ctx.topic), "plan": ctx.plan,
            "content": ctx.content, "assessment": ctx.assessment,
            "study_plan": [], "exam_tips": [], "changes_made": [],
        }
    ctx.log("Workflow complete")
    return ctx


# ---------------------------------------------------------------------------
# Export helper
# ---------------------------------------------------------------------------
def pack_to_markdown(ctx: WorkflowContext) -> str:
    p = ctx.final_pack
    c, a, plan = p.get("content", {}), p.get("assessment", {}), p.get("plan", {})
    md = [f"# 📚 {p.get('title', 'Study Pack')}",
          f"*Level: {ctx.level} · Goal: {ctx.goal} · Difficulty: {plan.get('difficulty', '')}*\n",
          "## 🎯 Learning Objectives"]
    md += [f"- **{o.get('id')}** {o.get('objective')} *({o.get('bloom', '')})*"
           for o in plan.get("objectives", [])]
    md += ["", "## 📝 Summary", c.get("summary", ""), "", "## 🔑 Key Concepts"]
    md += [f"- **{k.get('term')}**: {k.get('definition')}" for k in c.get("key_concepts", [])]
    md += ["", "## 📖 Explanations"]
    for e in c.get("explanations", []):
        md += [f"### {e.get('subtopic')}", e.get("explanation", ""),
               f"> **Example:** {e.get('example', '')}", ""]
    md.append("## 🃏 Flashcards")
    md += [f"{i}. **{f.get('front')}** → {f.get('back')}"
           for i, f in enumerate(c.get("flashcards", []), 1)]
    md += ["", "## ✅ MCQs"]
    for i, q in enumerate(a.get("mcqs", []), 1):
        md.append(f"**Q{i}. {q.get('question')}**")
        md += [f"- {o}" for o in q.get("options", [])]
        md.append(f"\n*Answer: {q.get('answer')}* — {q.get('explanation', '')}\n")
    md.append("## ✍️ Short Questions")
    for i, q in enumerate(a.get("short_questions", []), 1):
        md += [f"**{i}. {q.get('question')}**", q.get("model_answer", ""), ""]
    if p.get("study_plan"):
        md.append("## 📅 Study Plan")
        md += [f"- **Day {d.get('day')} — {d.get('focus', '')}:** {d.get('tasks', '')}"
               for d in p["study_plan"]]
    if p.get("exam_tips"):
        md += ["", "## 💡 Exam Tips"] + [f"- {t}" for t in p["exam_tips"]]
    return "\n".join(md)
