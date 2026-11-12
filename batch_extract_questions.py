"""
batch_extract_questions.py - migrated to google-genai SDK
Runs question extraction across all chapter PDFs in the question bank.
Test with question_extract.py against ch1.pdf first.
"""

import glob
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

from question_extract import (
    extract_chapter_questions,
    save_questions,
    chapter_from_filename,
    GEMINI_API_KEY,
    QUESTIONS_ROOT,
)

QUESTION_BANK_DIR = "./question_bank/science1"
SKIP_EXISTING = True   # skip chapters that already have a non-empty output JSON


def already_done(chapter: str) -> bool:
    path = os.path.join(QUESTIONS_ROOT, f"{chapter}.json")
    return os.path.exists(path) and os.path.getsize(path) > 2   # "[]" is 2 bytes


def main():
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set - check your .env file")
    client = genai.Client(api_key=GEMINI_API_KEY)

    pdf_paths = sorted(glob.glob(os.path.join(QUESTION_BANK_DIR, "*.pdf")))
    if not pdf_paths:
        print(f"No PDFs found in {QUESTION_BANK_DIR}")
        return

    print(f"Processing {len(pdf_paths)} chapters.\n")
    done, skipped, failed = [], [], []

    for pdf_path in pdf_paths:
        chapter = chapter_from_filename(pdf_path)

        if SKIP_EXISTING and already_done(chapter):
            print(f"{chapter}: already extracted, skipping\n")
            skipped.append(chapter)
            continue

        try:
            chapter, questions = extract_chapter_questions(pdf_path, client)
        except Exception as e:   # one bad chapter must not kill the batch
            print(f"{chapter}: FAILED ({e})\n")
            failed.append(chapter)
            continue

        if not questions:
            # Don't overwrite a previous good file with an empty list.
            print(f"{chapter}: no questions extracted, not saving\n")
            failed.append(chapter)
            continue

        save_questions(chapter, questions)
        done.append(chapter)
        print()

    print("Summary")
    print(f"  extracted: {len(done)}  {done}")
    print(f"  skipped:   {len(skipped)}  {skipped}")
    print(f"  failed:    {len(failed)}  {failed}")
    if failed:
        print("  Re-run the script to retry the failed chapters.")


if __name__ == "__main__":
    main()