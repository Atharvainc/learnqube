"""
exam_api.py - FastAPI exam paper generator built on the extracted question JSONs.

Run:   uvicorn exam_api:app --reload
Docs:  http://127.0.0.1:8000/docs

Input files:  questions/<subject>/ch1.json, ch2.json, ...  (output of question_extract.py)
Override the root folder with the QUESTIONS_ROOT environment variable.

Paper type is chosen from the number of distinct chapters:
    1-3 chapters -> Unit Test (20 marks)
    4-6 chapters -> Mid-Semester (40 marks)
    7+  chapters -> End-Semester (60 marks)
"""

import json
import os
import random
import re
from collections import Counter
from itertools import permutations
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

QUESTIONS_ROOT = Path(os.environ.get("QUESTIONS_ROOT", "./questions"))

KNOWN_TYPES = {
    "fill_in_blank", "give_reason", "short_notes", "answer_in_brief",
    "mcq", "match_the_following", "true_false", "long_answer", "numerical",
}
OBJECTIVE_TYPES = ["fill_in_blank", "mcq", "true_false", "match_the_following"]
OBJECTIVE_HEADINGS = {
    "fill_in_blank": "Fill in the blanks.",
    "mcq": "Choose the correct option.",
    "true_false": "State whether the following statements are true or false.",
    "match_the_following": "Match the columns.",
}


# --- BLUEPRINTS --------------------------------------------------------------
# objective: `count` questions of ONE type (distinct type per objective section) worth
#            `marks` in total. Fewer questions available -> marks are redistributed.
#            A match-the-following question is a single question carrying all `marks`.
# choice:    `shown` questions printed, student attempts `attempt`, `each` marks apiece.
#            `fallback` types are used only if the primary types run short.
def _objective(count, marks):
    return {"kind": "objective", "count": count, "marks": marks}


def _choice(heading, types, shown, attempt, each, fallback=()):
    return {"kind": "choice", "heading": heading, "types": list(types),
            "shown": shown, "attempt": attempt, "each": each, "fallback": list(fallback)}


_BRIEF_NUM = ["answer_in_brief", "numerical"]

BLUEPRINTS = {
    "unit_test": {"name": "Unit Test", "total": 20, "sections": [
        _objective(4, 4),
        _objective(4, 4),
        _choice("Write short notes.", ["short_notes"], 3, 2, 2),
        _choice("Give reasons.", ["give_reason"], 3, 2, 2),
        _choice("Answer the following.", ["answer_in_brief", "numerical", "long_answer"], 2, 1, 4),
    ]},
    "midsem": {"name": "Mid-Semester Exam", "total": 40, "sections": [
        _objective(6, 6),
        _objective(4, 4),
        _objective(4, 4),
        _choice("Write short notes.", ["short_notes"], 5, 3, 2),
        _choice("Give reasons.", ["give_reason"], 4, 3, 3),
        _choice("Answer in brief / solve the numericals.", _BRIEF_NUM, 3, 2, 3),
        _choice("Answer the following in detail.", ["long_answer"], 2, 1, 5, fallback=_BRIEF_NUM),
    ]},
    "endsem": {"name": "End-Semester Exam", "total": 60, "sections": [
        _objective(8, 8),
        _objective(6, 6),
        _objective(6, 6),
        _choice("Write short notes.", ["short_notes"], 5, 3, 2),
        _choice("Give reasons.", ["give_reason"], 4, 3, 3),
        _choice("Answer in brief.", ["answer_in_brief"], 5, 3, 3),
        _choice("Solve the numericals.", ["numerical"], 3, 2, 3),
        _choice("Answer the following in detail.", ["long_answer"], 3, 2, 5, fallback=_BRIEF_NUM),
    ]},
}


def paper_kind(n_chapters: int) -> str:
    if n_chapters <= 3:
        return "unit_test"
    if n_chapters <= 6:
        return "midsem"
    return "endsem"


# --- LOADING -----------------------------------------------------------------
def _safe_subject(subject: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", subject):
        raise HTTPException(400, "Invalid subject name")
    return subject


def load_pool(subject: str, chapters: list[int], include_figures: bool):
    base = QUESTIONS_ROOT / _safe_subject(subject)
    pool, missing, skipped = [], [], 0
    for ch in sorted(set(chapters)):
        path = base / f"ch{ch}.json"
        if not path.exists():
            missing.append(ch)
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise HTTPException(500, f"Could not read {path.name}: {e}")
        for i, q in enumerate(data):
            if (not isinstance(q, dict) or not q.get("question")
                    or q.get("type") not in KNOWN_TYPES):
                continue
            # Entries the extractor flagged as incomplete, and figure-based questions
            # (the figure isn't in the JSON), are left out of generated papers.
            if q.get("needs_review") or (q.get("has_figure") and not include_figures):
                skipped += 1
                continue
            pool.append({"id": f"ch{ch}-{i}", "chapter": ch, "type": q["type"],
                         "text": q["question"]})
    return pool, missing, skipped


# --- SELECTION ---------------------------------------------------------------
def split_marks(total: int, k: int) -> list[int]:
    base, extra = divmod(total, k)
    return [base + (1 if i < extra else 0) for i in range(k)]


def _free(by_type, types, used):
    return [q for t in types for q in by_type.get(t, []) if q["id"] not in used]


def _take(items, k, rng, used):
    picks = rng.sample(items, k)
    used.update(q["id"] for q in picks)
    return picks


def _q(q, marks):
    return {"id": q["id"], "chapter": q["chapter"], "type": q["type"],
            "text": q["text"], "marks": marks}


def assign_objective_types(specs, by_type, rng):
    """Pick a distinct type per objective section, maximizing how well each section can
    be filled; ties are broken randomly."""
    def score(t, spec):
        avail = len(by_type.get(t, []))
        if t == "match_the_following":
            return 1.0 if avail else 0.0
        return min(avail, spec["count"]) / spec["count"]

    best, best_score = [], -1.0
    for perm in permutations(OBJECTIVE_TYPES, len(specs)):
        s = sum(score(t, sp) for t, sp in zip(perm, specs))
        if s > best_score + 1e-9:
            best, best_score = [perm], s
        elif abs(s - best_score) <= 1e-9:
            best.append(perm)
    return rng.choice(best)


def build_objective(spec, qtype, by_type, rng, used, warnings, n):
    avail = _free(by_type, [qtype], used)
    if qtype == "match_the_following":
        k = min(1, len(avail))
        marks = [spec["marks"]] * k
    else:
        k = min(spec["count"], len(avail))
        marks = split_marks(spec["marks"], k) if k else []
        if 0 < k < spec["count"]:
            warnings.append(f"Q{n}: only {k} {qtype} question(s) available "
                            f"(wanted {spec['count']}); marks redistributed")
    if k == 0:
        warnings.append(f"Q{n}: no {qtype} questions available; section is empty")
    picks = _take(avail, k, rng, used)
    return {"kind": "objective", "instruction": OBJECTIVE_HEADINGS[qtype], "qtype": qtype,
            "attempt": None, "marks": sum(marks),
            "questions": [_q(p, m) for p, m in zip(picks, marks)]}


def build_choice(spec, by_type, rng, used, warnings, n):
    avail = _free(by_type, spec["types"], used)
    picks = _take(avail, min(spec["shown"], len(avail)), rng, used)
    if len(picks) < spec["shown"] and spec["fallback"]:
        extra = _free(by_type, spec["fallback"], used)
        more = _take(extra, min(spec["shown"] - len(picks), len(extra)), rng, used)
        if more:
            warnings.append(f"Q{n}: not enough {'/'.join(spec['types'])} questions; "
                            f"filled {len(more)} from {'/'.join(spec['fallback'])}")
        picks += more
    shown = len(picks)
    attempt = min(spec["attempt"], shown)
    if shown < spec["shown"]:
        warnings.append(f"Q{n}: only {shown} question(s) available (wanted {spec['shown']}); "
                        f"attempt {attempt}")
    instruction = spec["heading"]
    if 0 < attempt < shown:
        instruction += f" (Attempt any {attempt} out of {shown})"
    return {"kind": "choice", "instruction": instruction, "qtype": "/".join(spec["types"]),
            "attempt": attempt, "marks": attempt * spec["each"],
            "questions": [_q(p, spec["each"]) for p in picks]}


def build_paper(pool: list[dict], kind: str, rng: random.Random):
    bp = BLUEPRINTS[kind]
    by_type: dict[str, list[dict]] = {}
    for q in pool:
        by_type.setdefault(q["type"], []).append(q)

    used: set[str] = set()
    warnings: list[str] = []
    obj_specs = [s for s in bp["sections"] if s["kind"] == "objective"]
    obj_types = iter(assign_objective_types(obj_specs, by_type, rng))

    sections = []
    for n, spec in enumerate(bp["sections"], 1):
        if spec["kind"] == "objective":
            sec = build_objective(spec, next(obj_types), by_type, rng, used, warnings, n)
        else:
            sec = build_choice(spec, by_type, rng, used, warnings, n)
        sec["number"] = n
        sections.append(sec)

    total = sum(s["marks"] for s in sections)
    if total != bp["total"]:
        warnings.append(f"Paper totals {total} marks instead of {bp['total']} "
                        f"because the selected chapters have too few questions of some types")
    return sections, total, warnings


# --- RENDERING ---------------------------------------------------------------
def _md_escape(text: str) -> str:
    # Blanks like "____" and stray * would otherwise be read as markdown emphasis.
    return re.sub(r"([*_])", r"\\\1", text)


def render_markdown(title, chapters, total, sections, seed) -> str:
    out = [f"# {title}", "",
           f"**Total marks:** {total} &nbsp;|&nbsp; **Chapters:** {', '.join(map(str, chapters))}",
           "", "---", ""]
    for s in sections:
        out += [f"### Q{s['number']}. {s['instruction']}  *[{s['marks']} marks]*", ""]
        for i, q in enumerate(s["questions"]):
            body = _md_escape(q["text"]).replace("\n", "  \n")
            out += [f"**({chr(97 + i)})** {body} *[{q['marks']}]*", ""]
    out += ["---", f"*Seed: {seed}*", ""]
    return "\n".join(out)


# --- API ---------------------------------------------------------------------
app = FastAPI(title="Exam Generator API")


class GenerateRequest(BaseModel):
    chapters: list[int] = Field(min_length=1, description="Chapter numbers, e.g. [1, 2, 3]")
    subject: str = Field("science1", description="Folder name under the questions root")
    seed: Optional[int] = Field(None, description="Reuse a seed to regenerate the same paper")
    title: Optional[str] = None
    include_figure_questions: bool = Field(
        False, description="Include questions that depend on a figure (the figure is not in the JSON)")


@app.get("/subjects/{subject}/chapters")
def list_chapters(subject: str):
    base = QUESTIONS_ROOT / _safe_subject(subject)
    if not base.is_dir():
        raise HTTPException(404, f"No question folder for subject '{subject}'")
    chapters = []
    for p in base.glob("ch*.json"):
        m = re.fullmatch(r"ch(\d+)\.json", p.name)
        if not m:
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = []
        chapters.append({"chapter": int(m.group(1)), "questions": len(data),
                         "by_type": dict(Counter(q.get("type") for q in data))})
    return sorted(chapters, key=lambda c: c["chapter"])


@app.post("/generate")
def generate(req: GenerateRequest, format: Literal["json", "markdown"] = Query("json")):
    if any(c < 1 for c in req.chapters):
        raise HTTPException(422, "Chapter numbers must be positive")
    chapters = sorted(set(req.chapters))

    pool, missing, skipped = load_pool(req.subject, chapters, req.include_figure_questions)
    if missing:
        raise HTTPException(404, f"No question file for chapter(s) {missing} in '{req.subject}'")
    if not pool:
        raise HTTPException(422, "The selected chapters contain no usable questions")

    kind = paper_kind(len(chapters))
    seed = req.seed if req.seed is not None else random.randrange(2**31)
    sections, total, warnings = build_paper(pool, kind, random.Random(seed))
    if skipped:
        warnings.append(f"{skipped} question(s) left out (flagged needs_review or figure-based)")

    title = req.title or f"{req.subject} - {BLUEPRINTS[kind]['name']}"
    markdown = render_markdown(title, chapters, total, sections, seed)

    if format == "markdown":
        return PlainTextResponse(markdown, media_type="text/markdown; charset=utf-8")
    return {"title": title, "paper_type": kind, "total_marks": total, "chapters": chapters,
            "seed": seed, "warnings": warnings, "sections": sections, "markdown": markdown}