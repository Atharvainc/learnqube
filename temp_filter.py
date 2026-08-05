"""
filter_existing_chunks.py
Removes question-heavy text chunks (review questions, "Can you recall?"
lists, etc.) from already-generated chunks.json files, in place.

Run this once after upgrading pdfextract.py's filter, on the
extracted_images/ tree you already have, then just re-run
build_chroma_index.py — no need to re-extract from the PDFs.
"""

import glob
import json
import os
import re

EXTRACTED_DIR = "./extracted_images"


MIN_WORD_COUNT = 5  # keep in sync with pdfextract.py


def is_question_heavy(text: str, ratio_threshold: float = 0.4) -> bool:
    numbered_questions = re.findall(r"\d+\.\s*[^.?!]{3,}\?", text)
    if len(numbered_questions) >= 2:
        return True
    sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", text) if s.strip()]
    if not sentences:
        return False
    question_count = sum(1 for s in sentences if s.endswith("?"))
    return (question_count / len(sentences)) >= ratio_threshold


def is_fragment(text: str) -> bool:
    """Short table cells / labels / headings that aren't real prose."""
    return len(text.split()) < MIN_WORD_COUNT


def main():
    pattern = os.path.join(EXTRACTED_DIR, "*", "*", "chunks.json")
    paths = sorted(glob.glob(pattern))
    if not paths:
        print(f"No chunks.json files found at {pattern}")
        return

    total_removed = 0
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        kept = []
        removed_examples = []
        text_changed = False
        for c in chunks:
            if c["type"] == "text" and is_question_heavy(c["content"]):
                total_removed += 1
                if len(removed_examples) < 3:
                    removed_examples.append(("question", c["content"][:80]))
                continue
            if c["type"] == "text" and is_fragment(c["content"]):
                total_removed += 1
                if len(removed_examples) < 3:
                    removed_examples.append(("fragment", c["content"][:80]))
                continue
            if c["type"] == "text":
                normalized = re.sub(r"\s+", " ", c["content"]).strip()
                if normalized != c["content"]:
                    text_changed = True
                c["content"] = normalized
            kept.append(c)

        if len(kept) != len(chunks) or text_changed:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(kept, f, indent=2, ensure_ascii=False)
            print(f"{path}: removed {len(chunks) - len(kept)} chunk(s)"
                  + (", normalized whitespace" if text_changed else ""))
            for reason, ex in removed_examples:
                print(f"    dropped ({reason}): {ex!r}")

    print(f"\nDone. Removed {total_removed} question-heavy chunks total across {len(paths)} files.")
    print("Now re-run build_chroma_index.py to rebuild the index.")


if __name__ == "__main__":
    main()