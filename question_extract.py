"""
question_extract.py - migrated to google-genai SDK
Extracts and structures questions from dedicated question-bank PDFs.

Folder contract:
  question_bank/science1/ch1.pdf, ch2.pdf, ...

Output: questions/science1/ch1.json, ch2.json, ...
"""

import json
import os
import re
import io
import time

import fitz
from PIL import Image
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()

# --- CONFIG ------------------------------------------------------------------
PDF_PATH       = "./question_bank/science1/ch1.pdf"
QUESTIONS_ROOT = "./questions/science1"
# Tried in order for every unit of work; the second is only used if the first is blocked.
GEMINI_MODELS  = ["gemini-flash-lite-latest", "gemini-flash-latest"]
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
RENDER_ZOOM    = 2.5
TEMPERATURES   = (0.7, 1.0)   # tried in order per model
MAX_SPLIT_DEPTH = 2           # whole chapter -> pages -> half pages
RETRY_DELAYS   = (5, 15, 45)  # seconds between retries on 429/500/503/504
REFINE         = True         # text-only pass that merges sub-questions split by mistake

REFINE_PROMPT = """Below is a numbered list of science exam questions extracted from a
textbook chapter. Some entries are really sub-parts of ONE original question and should
be merged. Merge entries when:
- they repeat the same stem or given data (e.g. the same electronic configuration,
  the same table, the same passage), or
- they are one-word / one-line items that came from a single instruction
  (e.g. "Name the ...", "Identify the ...", "What is the name and symbol of ...?" asked
  for several items).
Each entry has a "parent": the printed number of the exercise question it came from.
Entries with the same parent came from one question; only merge entries that share a
parent (if parent is missing, merge only neighbouring entries on the same topic).
Only merge items whose answers are just a word, name, symbol, number, formula or option.
The merged question should state the shared instruction once, then the parts.
Do NOT merge independent questions, and never merge entries that ask for the definition,
meaning, explanation or reason of separate terms or concepts (e.g. "What is free fall?"
and "What is escape velocity?" must stay separate).

Return ONLY a JSON array of merges, no markdown fences:
[{{"indices": [i, j, ...], "question": "<shared stem once, then the parts numbered (a), (b), ... each on its own line, separated by \\n>", "type": "long_answer", "marks": <int>}}]
- marks = sum of part marks (1 per one-word/one-line part, 2 per reason/short explanation).
- Keep every number, data item and option. Each index in at most one group; at least 2
  indices per group. Return [] if nothing should be merged.

Questions:
{questions}
"""

QUESTION_TYPES = [
    "fill_in_blank", "give_reason", "short_notes", "answer_in_brief",
    "mcq", "match_the_following", "true_false", "long_answer", "numerical",
]

CLASSIFY_PROMPT = """You are a question bank organizer for Maharashtra SSC Board science
(physics, chemistry, biology). These images show exercise pages. Extract only the
exercise questions students are expected to answer.

WHAT TO SKIP
- Section headers, instructions, page numbers, answer keys / "Ans:" lines.
- Worked/solved examples, "Do you know?" boxes, activity and project boxes.

REWORDING (critical - your output must NOT match the printed text)
- Write every question stem as a fresh sentence in your own words. Change the sentence
  structure and vocabulary, not just a word or two, and do not follow the printed
  wording or phrase order. Keep every number, formula, unit, term and condition.
- Never copy two or more consecutive printed words of a question stem beyond technical
  terms, names, and quantities.
- Short items may stay as printed: table cells, column entries, MCQ options, word-bank
  words, terms, numerical data.
- Never summarize a table or option list ("match the columns appropriately") and
  never solve it. List the items.
- If a question refers to a long passage, condense it into its key facts instead of
  copying it.

NO TYPE LABELS IN THE QUESTION TEXT
- The "type" field already says what kind of question it is, so the question text must
  never begin with, or contain, a label such as "Give reasons:", "Match the following.",
  "Short notes:", "Fill in the blanks:", "True or false:", "Answer in brief:".
- Write each question as the natural question a teacher would ask.
  give_reason: ask it directly ("Why does ...?"), not "Give reasons: ...".
  short_notes: "What is free fall?" or "Explain the term X.", not "Write short notes on X."
  match_the_following: start straight with the column lines, with no lead-in sentence.
  true_false: state the statement only. fill_in_blank: the sentence with "____".

SELF-CONTAINED QUESTIONS
Every entry must be answerable without seeing the page. Include in the question text
everything the student needs: tables and columns, MCQ options (a)-(d), word banks,
given data, equations, and the key facts of any passage the question refers to.
- If a question depends on a figure/diagram that cannot be written as text, describe
  what the figure shows in square brackets inside the question and set "has_figure": true.

SPLITTING VS GROUPING
Decide this for each numbered question printed in the exercise:
- GROUP into ONE entry when its sub-parts all rely on one shared given (a configuration,
  a table, a data set, a passage, a diagram), OR when they are one-word / one-line items
  answered together under a single instruction (e.g. "Write the name and symbol of:
  (i) ... (v) ...", or "An element has configuration 2,8,2: (a) atomic number
  (b) group (c) period (d) ..."). Write the entry as the shared stem once, then the
  parts numbered (a), (b), ... each on its own line (separated by \\n).
  Set type long_answer and marks = total of the sub-part marks
  (1 per one-word/one-line part, 2 per reason or short explanation).
- SPLIT into separate entries when each sub-part asks for a definition, meaning,
  explanation, description, reason, or "what is/are ..." of a term or concept, i.e. the
  answer to each part is a sentence or more. Example: "What are (i) free fall
  (ii) escape velocity?" -> one entry per term ("What is free fall?"), type short_notes,
  2 marks each. Also split separate lettered questions (a, b, c) on different topics.
  Each split entry must be self-contained.
- DECISION TEST for a multi-part question: look at what each part's answer would be.
  If every part is answered by a word, name, symbol, number, formula or option
  (name and symbol of an element, group/period number, "identify the odd one out"),
  GROUP. If the parts need a definition or explanation, SPLIT.
  A printed instruction heading a lettered list (a, b, c, ...) of one-word-answer items,
  e.g. "Write the names from the description", "Name the following", "Identify ...",
  "Write the formulae of ...", "Give the name and symbol of ..." is ONE question: GROUP
  all its items into a single entry, with the heading as the stem, and never turn each
  lettered item into its own entry. Never group parts that
  need definitions or explanations, even if they share the stem "What are ...".
- Never produce entries that would be meaningless or ambiguous without a shared stem.
- Keep dependent parts together ("State the law. How did it help in deriving X?").

MATCH THE FOLLOWING / TABLE-BASED QUESTIONS
- Applies to "match the columns", "match the pairs", "rewrite the table so related
  items are in one row", "complete the table", etc.
- BEFORE writing, count the columns printed on the page (often 3, sometimes with no
  headings) and include every one of them. An entry with fewer columns than the page
  shows is wrong. If a column has no heading, call it Column A / Column B / Column C.
- Put the complete table in the question text in plain text: one line per column,
  items numbered in the order printed, e.g.
  "Column A: 1. <item> 2. <item> ...\\nColumn B: 1. <item> 2. <item> ..."
  (use as many columns as the page has, with the printed column headings).
- Read each column top-to-bottom on its own. If items on a printed row are not truly
  related (scrambled on purpose), keep the printed arrangement. Never output the
  correct pairings.
- "Complete the table" questions: reproduce the table with blanks marked as "____".

NOTATION
- Write math and chemistry as plain text: "v = u + at", "G = 6.67 x 10^-11 Nm2/kg2",
  "H2SO4", "Ca2+", "2H2 + O2 -> 2H2O" (put conditions in brackets, e.g.
  "-> [heat]"). Spell Greek letters out if unsure (delta, lambda).
- Keep units exactly as printed.

CLASSIFICATION
Use EXACTLY one of: {types}
Guide: "fill in the blanks" -> fill_in_blank; "true/false", "state whether" -> true_false;
"choose the correct option" -> mcq; "give reasons", "why" -> give_reason;
"write short notes", "what is/are", "define" -> short_notes; "distinguish between",
"answer in brief", "explain", "describe", "state", "write the laws" -> answer_in_brief;
calculations / "solve the following examples" -> numerical.
long_answer is used for (1) GROUPED multi-part questions (see SPLITTING VS GROUPING) and
(2) the rare question that demands an extended written answer (a full derivation, or a
detailed explanation with a labelled diagram). For a single-part question, choose
answer_in_brief unless it clearly needs an extended answer.
Marks: fill_in_blank/true_false/mcq->1, give_reason/short_notes->2,
answer_in_brief/numerical->3, match_the_following->4, long_answer->5

Return ONLY a JSON array, no markdown fences:
"parent" is the printed number of the main exercise question the entry comes from
(e.g. "2" for part b of question 2), the same for every entry from that question.
[{{"question": "...", "type": "...", "marks": <int>, "has_figure": <true|false>, "parent": "<number>"}}]
"""


# --- HELPERS -----------------------------------------------------------------
def chapter_from_filename(pdf_path: str) -> str:
    m = re.search(r"ch?(\d+)", os.path.basename(pdf_path), re.IGNORECASE)
    return f"ch{m.group(1)}" if m else os.path.splitext(os.path.basename(pdf_path))[0]


def render_all_pages(pdf_path: str) -> list[Image.Image]:
    doc = fitz.open(pdf_path)
    images = []
    for page_num in range(len(doc)):
        pix = doc[page_num].get_pixmap(matrix=fitz.Matrix(RENDER_ZOOM, RENDER_ZOOM))  # type: ignore
        images.append(Image.open(io.BytesIO(pix.tobytes("png"))))
    doc.close()
    print(f"  Rendered {len(images)} page(s)")
    return images


def _split_halves(img: Image.Image) -> list[Image.Image]:
    """Top and bottom halves with a small overlap so a question on the seam isn't cut."""
    w, h = img.size
    pad = int(h * 0.04)
    return [img.crop((0, 0, w, h // 2 + pad)), img.crop((0, h // 2 - pad, w, h))]


def _generate(client, prompt: str, images: list[Image.Image], model: str, temperature: float):
    """Returns (text, finish_reason). text may be partial when the response was cut off."""
    resp = None
    for attempt, delay in enumerate(RETRY_DELAYS + (None,)):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=[prompt] + images,
                config=types.GenerateContentConfig(temperature=temperature),
            )
            break
        except errors.APIError as e:
            retryable = getattr(e, "code", None) in (429, 500, 503, 504)
            if not retryable or delay is None:
                raise
            print(f"    {model}: API error {e.code}, retrying in {delay}s "
                  f"({attempt + 1}/{len(RETRY_DELAYS)})")
            time.sleep(delay)
    reason = None
    text = (resp.text or "").strip() if resp else ""

    if resp and resp.candidates:
        cand = resp.candidates[0]
        reason = str(cand.finish_reason)
        if not text and cand.content and cand.content.parts:
            # A blocked response can still carry text produced before the stop.
            text = "".join(p.text or "" for p in cand.content.parts).strip()
    return text, reason


def _parse(text: str) -> list[dict]:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())


def _parse_lenient(text: str) -> list[dict]:
    """Parse a JSON array; if it was cut off mid-way, keep the complete objects."""
    try:
        return _parse(text)
    except json.JSONDecodeError:
        pass
    body = text.strip()
    if body.startswith("```"):
        body = body.split("```")[1]
        if body.startswith("json"):
            body = body[4:]
    objs, depth, start, in_str, esc = [], 0, None, False, False
    for i, ch in enumerate(body):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    objs.append(json.loads(body[start:i + 1]))
                except json.JSONDecodeError:
                    pass
                start = None
    return objs


_LABEL_RE = re.compile(
    r"^\s*(give\s+reasons?|match\s+the\s+(following|columns|pairs)|(write\s+)?short\s+notes?"
    r"|fill\s+in\s+the\s+blanks?|true\s+or\s+false|state\s+whether\s+true\s+or\s+false"
    r"|answer\s+in\s+brief|answer\s+the\s+following)\s*[:.\-]+\s*",
    re.IGNORECASE,
)


def _strip_label(text: str) -> str:
    """Remove a leading type label like 'Give reasons:' left over from the model."""
    cleaned = _LABEL_RE.sub("", text, count=1).lstrip()
    if cleaned and cleaned != text:
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned or text


def _norm(q: dict) -> str:
    return re.sub(r"\W+", " ", q.get("question", "").lower()).strip()


def _validate(chapter: str, questions: list[dict]) -> None:
    """Print warnings for entries that look incomplete."""
    for i, q in enumerate(questions):
        text = q.get("question", "")
        qtype = q.get("type")
        if qtype not in QUESTION_TYPES:
            print(f"  WARNING [{chapter} #{i}]: unknown type {qtype!r}")
        if qtype == "match_the_following" and text.count("\n") < 2:
            q["needs_review"] = True
            print(f"  WARNING [{chapter} #{i}]: match_the_following with fewer than 3 columns "
                  f"(flagged needs_review): {text[:60]!r}")
        if qtype == "mcq" and "(a)" not in text and "a)" not in text:
            print(f"  WARNING [{chapter} #{i}]: mcq without options: {text[:60]!r}")


# --- EXTRACTION --------------------------------------------------------------
def _apply_merges(questions: list[dict], merges: list) -> list[dict]:
    used: set[int] = set()
    replace: dict[int, dict] = {}
    drop: set[int] = set()
    for m in merges if isinstance(merges, list) else []:
        if not isinstance(m, dict):
            continue
        idx = m.get("indices")
        if (not isinstance(idx, list) or len(idx) < 2 or not m.get("question")
                or not all(isinstance(i, int) and 0 <= i < len(questions) for i in idx)
                or any(i in used for i in idx)):
            continue
        idx = sorted(set(idx))
        if len(idx) < 2:
            continue
        used.update(idx)
        base = questions[idx[0]]
        try:
            marks = int(m.get("marks"))
        except (TypeError, ValueError):
            marks = sum(int(questions[i].get("marks", 1)) for i in idx)
        merged = dict(base)
        merged.update({
            "question": _strip_label(str(m["question"])),
            "type": m.get("type") if m.get("type") in QUESTION_TYPES else "long_answer",
            "marks": marks,
            "has_figure": any(questions[i].get("has_figure") for i in idx),
        })
        replace[idx[0]] = merged
        drop.update(idx[1:])
        print(f"  merged entries {idx} into one {merged['type']} ({marks} marks)")
    return [replace.get(i, q) for i, q in enumerate(questions) if i not in drop]


def refine_questions(client, questions: list[dict]) -> list[dict]:
    """Text-only pass: merge sub-questions that were split from one original question."""
    if len(questions) < 2:
        return questions
    listing = json.dumps(
        [{"i": i, "parent": q.get("parent"), "question": q.get("question", ""),
          "type": q.get("type")}
         for i, q in enumerate(questions)],
        ensure_ascii=False,
    )
    prompt = REFINE_PROMPT.format(questions=listing)
    for model in GEMINI_MODELS:
        try:
            text, _ = _generate(client, prompt, [], model, 0.2)
        except errors.APIError as e:
            print(f"  refine: {model} unavailable ({getattr(e, 'code', '?')}), next model")
            continue
        if not text:
            continue
        try:
            merges = _parse(text)
        except json.JSONDecodeError:
            print(f"  refine: {model} returned unparseable output")
            continue
        return _apply_merges(questions, merges)
    print("  refine: skipped (no model produced a usable answer)")
    return questions


def _run_unit(client, prompt: str, images: list[Image.Image], label: str):
    """Try each model x temperature on one unit. Returns a list of questions or None if blocked."""
    partial: list[dict] = []
    attempts = api_failures = 0
    for model in GEMINI_MODELS:
        for temp in TEMPERATURES:
            attempts += 1
            try:
                text, reason = _generate(client, prompt, images, model, temp)
            except errors.APIError as e:
                # Model overloaded/unavailable even after retries: try the next model.
                api_failures += 1
                print(f"  {label}: {model} unavailable ({getattr(e, 'code', '?')}), next model")
                break
            if not text:
                print(f"  {label}: {model} t={temp} -> no output ({reason})")
                continue
            batch = _parse_lenient(text)
            blocked = "RECITATION" in (reason or "") or "SAFETY" in (reason or "")
            if batch and not blocked:
                return batch
            if batch:
                print(f"  {label}: {model} t={temp} -> partial ({len(batch)} q, {reason})")
                if len(batch) > len(partial):
                    partial = batch
            else:
                print(f"  {label}: {model} t={temp} -> unparseable ({reason})")
    if not partial and api_failures and api_failures == len(GEMINI_MODELS):
        # Every model errored out. That's an outage, not a content block, so don't
        # waste calls splitting the pages; let the caller skip this chapter.
        raise RuntimeError(f"{label}: all models unavailable")
    return partial or None


def extract_chapter_questions(pdf_path: str, client) -> tuple[str, list[dict]]:
    chapter = chapter_from_filename(pdf_path)
    print(f"{chapter}: rendering {pdf_path}")

    images = render_all_pages(pdf_path)
    if not images:
        print(f"{chapter}: no pages found, skipping")
        return chapter, []

    prompt = CLASSIFY_PROMPT.format(types=", ".join(QUESTION_TYPES))

    # Work queue: start with the whole chapter; any unit that gets blocked is split
    # (chapter -> single pages -> half pages) and retried.
    pending: list[tuple[str, list[Image.Image], int]] = [("whole chapter", images, 0)]
    seen: set[str] = set()
    questions: list[dict] = []

    while pending:
        label, imgs, depth = pending.pop(0)
        batch = _run_unit(client, prompt, imgs, label)

        if batch:
            added = 0
            for q in batch:
                if isinstance(q.get("question"), str):
                    q["question"] = _strip_label(q["question"])
                key = _norm(q)
                if key and key not in seen:
                    seen.add(key)
                    q["source"] = "real"
                    q.setdefault("has_figure", False)
                    questions.append(q)
                    added += 1
            print(f"  {label}: {added} new question(s)")
            continue

        if depth >= MAX_SPLIT_DEPTH:
            print(f"  {label}: still blocked at finest split, giving up on this part")
            continue

        if len(imgs) > 1:
            print(f"  {label}: blocked, splitting into single pages")
            for i, im in enumerate(imgs):
                pending.append((f"page {i + 1}", [im], depth + 1))
        else:
            print(f"  {label}: blocked, splitting into half pages")
            for j, half in enumerate(_split_halves(imgs[0])):
                pending.append((f"{label} half {j + 1}", [half], depth + 1))

    if REFINE and questions:
        questions = refine_questions(client, questions)

    _validate(chapter, questions)
    return chapter, questions


def save_questions(chapter: str, questions: list[dict]):
    os.makedirs(QUESTIONS_ROOT, exist_ok=True)
    out_path = os.path.join(QUESTIONS_ROOT, f"{chapter}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(questions, f, indent=2, ensure_ascii=False)
    print(f"  Saved {len(questions)} questions -> {out_path}")


if __name__ == "__main__":
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set - check your .env file")
    client = genai.Client(api_key=GEMINI_API_KEY)
    chapter, questions = extract_chapter_questions(PDF_PATH, client)
    save_questions(chapter, questions)