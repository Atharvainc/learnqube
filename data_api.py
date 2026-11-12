"""
api.py
Data API for LearnQube — exposes extracted textbook content (text chunks +
image URLs) by subject and chapter, so teammates can generate flashcards
or other study material without touching the raw files.

Run:   uvicorn api:app --host 0.0.0.0 --port 8000 --reload
Docs:  http://<your-ip>:8000/docs
"""

import json
import os

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

EXTRACTED_DIR = "./extracted_images"
IMAGES_URL    = "/images"

app = FastAPI(title="LearnQube Textbook Data API", version="0.1.0")

# Serve extracted images as static files so the caller gets usable URLs back
app.mount(IMAGES_URL, StaticFiles(directory=EXTRACTED_DIR), name="images")


# ─── HELPERS ───────────────────────────────────────────────────────────────

def image_url(subject: str, chapter: str, filename: str) -> str:
    """Build the public URL for an extracted image."""
    return f"{IMAGES_URL}/{subject}/{chapter}/{filename}"


def load_chunks(subject: str, chapter: str) -> list[dict]:
    path = os.path.join(EXTRACTED_DIR, subject, chapter, "chunks.json")
    if not os.path.exists(path):
        raise HTTPException(
            status_code=404,
            detail=f"No data found for {subject}/{chapter}. Run batch_extract.py first."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ─── ROUTES ────────────────────────────────────────────────────────────────

@app.get("/subjects", summary="List available subjects")
def list_subjects():
    """Returns all subjects that have been extracted."""
    subjects = [
        d for d in os.listdir(EXTRACTED_DIR)
        if os.path.isdir(os.path.join(EXTRACTED_DIR, d))
    ]
    return {"subjects": sorted(subjects)}


@app.get("/subjects/{subject}/chapters", summary="List chapters for a subject")
def list_chapters(subject: str):
    """Returns all extracted chapters for a subject."""
    subject_dir = os.path.join(EXTRACTED_DIR, subject)
    if not os.path.isdir(subject_dir):
        raise HTTPException(status_code=404, detail=f"Subject '{subject}' not found.")

    chapters = [
        d for d in os.listdir(subject_dir)
        if os.path.isdir(os.path.join(subject_dir, d))
        and os.path.exists(os.path.join(subject_dir, d, "chunks.json"))
    ]
    return {"subject": subject, "chapters": sorted(chapters)}


@app.get("/subjects/{subject}/chapters/{chapter}", summary="Get all content for a chapter")
def get_chapter(subject: str, chapter: str):
    """
    Returns all text chunks and images for a chapter.
    Intended for flashcard generation — each text chunk comes with the
    URLs of any diagrams found on the same page.
    """
    chunks = load_chunks(subject, chapter)

    # Build a page → [image_url, ...] map from image chunks
    images_by_page: dict[int, list[str]] = {}
    for c in chunks:
        if c["type"] == "image":
            filename = os.path.basename(c["path"])
            url = image_url(subject, chapter, filename)
            images_by_page.setdefault(c["page"], []).append(url)

    # Assemble text chunks with their linked image URLs
    text_items = []
    for c in chunks:
        if c["type"] != "text":
            continue
        text_items.append({
            "page":    c["page"],
            "content": c["content"],
            "images":  images_by_page.get(c["page"], []),
        })

    # Also return a flat list of all images with captions (useful for image-based cards)
    image_items = [
        {
            "page":    c["page"],
            "url":     image_url(subject, chapter, os.path.basename(c["path"])),
            "caption": c.get("caption", ""),
        }
        for c in chunks if c["type"] == "image"
    ]

    return {
        "subject":    subject,
        "chapter":    chapter,
        "text_count": len(text_items),
        "image_count": len(image_items),
        "text":       text_items,
        "images":     image_items,
    }


@app.get("/health", summary="Health check")
def health():
    subjects = [
        d for d in os.listdir(EXTRACTED_DIR)
        if os.path.isdir(os.path.join(EXTRACTED_DIR, d))
    ]
    return {"status": "ok", "subjects_available": sorted(subjects)}