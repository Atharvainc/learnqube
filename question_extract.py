"""
question_extract_vision.py
Extracts and structures exercise questions by RENDERING the exercise pages
as images and sending them to Gemini's vision capability — instead of
regex-parsing extracted text. This handles physics numericals, chemistry
formulas/molecular structures, derivations, and matching/diagram questions
correctly, because Gemini reads the page visually rather than relying on
PyMuPDF's text-order and font-size heuristics.

Steps per chapter:
  1. Find the page where "Exercises"/"Questions" section starts (heuristic
     text search — exercises are almost always at the end of the chapter).
  2. Render those pages to images.
  3. Send all of them to Gemini in ONE call, asking it to transcribe +
     split + classify + assign marks.

Output: questions/science1/ch<n>.json
"""

import glob
import json
import os
import re
from dotenv import load_dotenv
load_dotenv()
GEMINI_API_KEY=os.environ.get('GEMINI_API_KEY')

import fitz  # PyMuPDF
from PIL import Image
import io

from google.generativeai.client import configure
from google.generativeai.generative_models import GenerativeModel

TEXTBOOK_DIR   = "./txtbk/science1"
QUESTIONS_ROOT = "./questions/science1"
GEMINI_MODEL   = "gemini-flash-latest"
RENDER_ZOOM    = 2.5   # resolution for page renders — legible text/formulas

# Headings that mark the start of the exercise section. Add more if a
# chapter's heading doesn't match (check the printed output for chapters
# that come back with 0 pages found).
EXERCISE_HEADINGS = ["exercises", "questions", "exercise"]

QUESTION_TYPES = [
    "fill_in_blank", "give_reason", "short_notes", "answer_in_brief",
    "mcq", "match_the_following", "true_false", "long_answer", "numerical",
]

CLASSIFY_PROMPT = """You are transcribing and structuring exercise questions from
these images, which are pages from a Maharashtra SSC Board science textbook chapter.

Read the pages exactly as a student would — including chemical formulas, mathematical
notation, numericals, derivations, and any diagram-referencing questions ("Draw a
labelled diagram of...", "Identify the parts in figure 6.9...").

For each individual question you find:
- If a question has sub-parts (e.g. "1. Define: (a) Matter (b) Energy"), split each
  sub-part into its own separate entry.
- Skip section headers, instructions ("Answer the following"), and page numbers —
  these are not questions.
- Write chemical formulas and equations as plain readable text (e.g. "H2O", "CO2",
  "v = u + at") since this will be stored as plain text, not rendered math.
- Classify each question using EXACTLY one of these types: {types}
- Assign marks using standard SSC conventions:
  fill_in_blank/true_false/mcq -> 1 mark
  give_reason/short_notes -> 2 marks
  answer_in_brief -> 3 marks
  match_the_following -> 4 marks (whole set)
  numerical/long_answer (derive, explain with diagram, multi-step) -> 5 marks

Return ONLY a JSON array, no markdown fences, no commentary:
[{{"question": "...", "type": "...", "marks": <int>}}]
"""


def find_exercise_start_page(doc: fitz.Document) -> int:
    """Return the 0-indexed page where the exercise section starts."""
    for page_num in range(len(doc)):
        text = doc[page_num].get_text().lower()  # type: ignore
        for heading in EXERCISE_HEADINGS:
            # Match as a standalone heading-ish occurrence, not mid-sentence
            if re.search(rf"\b{heading}\b", text):
                return page_num
    return -1  # not found


def render_pages_as_images(doc: fitz.Document, start_page: int) -> list[Image.Image]:
    images = []
    for page_num in range(start_page, len(doc)):
        pix = doc[page_num].get_pixmap(matrix=fitz.Matrix(RENDER_ZOOM, RENDER_ZOOM))  # type: ignore
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        images.append(img)
    return images


def chapter_from_filename(pdf_path: str) -> str:
    m = re.search(r"c(\d+)", os.path.basename(pdf_path))
    return f"ch{m.group(1)}" if m else os.path.splitext(os.path.basename(pdf_path))[0]


def main():
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY env variable not set.")
    configure(api_key=GEMINI_API_KEY)
    model = GenerativeModel(GEMINI_MODEL)

    pdf_paths = sorted(glob.glob(os.path.join(TEXTBOOK_DIR, "*.pdf")))
    os.makedirs(QUESTIONS_ROOT, exist_ok=True)

    for pdf_path in pdf_paths:
        chapter = chapter_from_filename(pdf_path)
        doc = fitz.open(pdf_path)

        start_page = find_exercise_start_page(doc)
        if start_page == -1:
            print(f"{chapter}: no exercise heading found, skipping — check EXERCISE_HEADINGS or this chapter's layout")
            doc.close()
            continue

        images = render_pages_as_images(doc, start_page)
        doc.close()
        print(f"{chapter}: exercise section starts at page {start_page + 1}, {len(images)} page(s) to process")

        prompt = CLASSIFY_PROMPT.format(types=", ".join(QUESTION_TYPES))
        response = model.generate_content([prompt] + images)
        text = response.text.strip()

        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()

        try:
            questions = json.loads(text)
        except json.JSONDecodeError as e:
            print(f"  WARNING: could not parse Gemini output for {chapter}: {e}")
            with open(f"{chapter}_parse_error.txt", "w", encoding="utf-8") as f:
                f.write(text)
            continue

        for q in questions:
            q["source"] = "real"

        out_path = os.path.join(QUESTIONS_ROOT, f"{chapter}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(questions, f, indent=2, ensure_ascii=False)

        print(f"{chapter}: {len(questions)} structured questions -> {out_path}")


if __name__ == "__main__":
    main()