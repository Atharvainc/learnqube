"""
rag_api.py
RAG chatbot API for LearnQube.

Flow:
  1. Embed the user's question
  2. Retrieve top-k text chunks from ChromaDB
  3. Pull linked images from those chunks
  4. Send retrieved context + conversation history to Gemini 2.5 Flash
  5. Return the generated answer + image URLs so the frontend can display them

Run:
  uvicorn rag_api:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
  POST /chat          — main RAG chatbot endpoint
  GET  /health        — health check
"""

import os
from contextlib import asynccontextmanager

import chromadb
import google.generativeai as genai
from google.generativeai.client import configure
from google.generativeai.generative_models import GenerativeModel
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

# ─── CONFIG ────────────────────────────────────────────────────────────────
CHROMA_DIR    = "./chroma_db"
COLLECTION    = "text_chunks"
EMBED_MODEL   = "BAAI/bge-large-en-v1.5"
EXTRACTED_DIR = "./extracted_images"
IMAGES_URL    = "/images"
TOP_K         = 5          # how many chunks to retrieve per query
GEMINI_MODEL  = "gemini-flash-latest"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")


# ─── STARTUP ───────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load heavy models once at startup, not per request
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY env variable not set.")

    configure(api_key=GEMINI_API_KEY)
    app.state.gemini   = GenerativeModel(GEMINI_MODEL)
    app.state.embedder = SentenceTransformer(EMBED_MODEL)
    app.state.chroma   = chromadb.PersistentClient(path=CHROMA_DIR)
    app.state.collection = app.state.chroma.get_collection(COLLECTION)
    print(f"Ready. {app.state.collection.count()} chunks indexed.")
    yield


app = FastAPI(title="LearnQube RAG Chatbot API", version="0.1.0", lifespan=lifespan)
app.mount(IMAGES_URL, StaticFiles(directory=EXTRACTED_DIR), name="images")


# ─── SCHEMA ────────────────────────────────────────────────────────────────
class Message(BaseModel):
    role: str      # "user" or "assistant"
    content: str

class ChatRequest(BaseModel):
    question: str
    history: list[Message] = []   # last 2-3 turns for context, oldest first
    subject: str | None = Field(default=None, examples=[None])  # optional: filter to a specific subject
    chapter: str | None = Field(default=None, examples=[None])  # optional: filter to a specific chapter


class ImageResult(BaseModel):
    url: str
    caption: str | None = None

class ChatResponse(BaseModel):
    answer: str
    images: list[str]   # image URLs to display alongside the answer
    sources: list[dict]  # which chunks were used (chapter, page)


# ─── HELPERS ───────────────────────────────────────────────────────────────
def build_image_url(image_id: str) -> str:
    """science1/ch2/page10_img2.png → /images/science1/ch2/page10_img2.png"""
    return f"{IMAGES_URL}/{image_id}"


def retrieve(app, question: str, subject: str | None, chapter: str | None,
             history: list | None = None) -> list[dict]:
    """Embed question and retrieve top-k chunks from ChromaDB."""
    # Common SSC science acronyms that don't match textbook wording directly —
    # expand them before embedding. Add to this dict as you hit more.
    ACRONYM_EXPANSIONS = {
        "tir": "total internal reflection",
        "emf": "electromotive force",
        "ac": "alternating current",
        "dc": "direct current",
        "led": "light emitting diode",
        "uv": "ultraviolet",
    }

    def expand_acronyms(text: str) -> str:
        words = text.split()
        expanded = [ACRONYM_EXPANSIONS.get(w.lower().strip("?.,"), w) for w in words]
        return " ".join(expanded)

    question_expanded = expand_acronyms(question)

    # For follow-ups ("give me an example of that"), fold the last user
    # question into what gets embedded so retrieval has something to anchor
    # to — cheap heuristic, no extra API call.
    retrieval_query = question_expanded
    if history:
        last_user_msgs = [m.content for m in history if m.role == "user"]
        if last_user_msgs:
            retrieval_query = f"{expand_acronyms(last_user_msgs[-1])} {question_expanded}"

    q_emb = app.state.embedder.encode(
        [retrieval_query], normalize_embeddings=True
    ).tolist()

    # Build metadata filter if subject/chapter specified
    where = None
    if subject and chapter:
        where = {"$and": [{"subject": subject}, {"chapter": chapter}]}
    elif subject:
        where = {"subject": subject}
    elif chapter:
        where = {"chapter": chapter}

    kwargs = dict(query_embeddings=q_emb, n_results=TOP_K)
    if where:
        kwargs["where"] = where  # type: ignore

    results = app.state.collection.query(**kwargs)

    # If a subject/chapter filter matched nothing (bad filter value, typo, etc.),
    # fall back to an unfiltered search rather than dead-ending with 404.
    if where and not results["documents"][0]:
        results = app.state.collection.query(query_embeddings=q_emb, n_results=TOP_K)

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        image_ids = [i for i in meta["linked_image_ids"].split(",") if i]
        chunks.append({
            "text":      doc,
            "chapter":   meta["chapter"],
            "subject":   meta["subject"],
            "page":      meta["page"],
            "score":     round(1 - dist, 4),
            "image_ids": image_ids,
        })
    return chunks


def build_prompt(question: str, chunks: list[dict], history: list[Message]) -> str:
    """
    Assemble the prompt sent to Gemini:
      - Conversation history (last 2-3 turns)
      - Retrieved textbook context
      - The current question
    """
    history_text = ""
    if history:
        history_text = "Conversation so far:\n"
        for msg in history[-3:]:   # cap at last 3 turns
            role = "Student" if msg.role == "user" else "Assistant"
            history_text += f"{role}: {msg.content}\n"
        history_text += "\n"

    context_text = "\n\n".join(
        f"[Chapter {c['chapter']}, Page {c['page']}]\n{c['text']}"
        for c in chunks
    )

    return f"""You are generating model answers for Maharashtra SSC Board science exams.
Answer using ONLY the concepts, facts and relationships present in the textbook content
below — but you MAY connect and reason across multiple pieces of that content to answer
questions the textbook doesn't state in exactly those words (for example, inferring how
two related concepts connect, even if no single sentence says so directly). Only say the
content is not covered if the underlying concepts genuinely aren't present in the context
at all — do not default to "not covered" just because the exact phrasing isn't there.

Write in the exact style of an SSC Board model answer:
- No greetings, no conversational filler ("Hello!", "Sure!", "I hope this helps"), no meta-commentary about the textbook or the question itself.
- Start directly with the definition or the core answer.
- Use numbered or bulleted points for comparisons, differences, or multi-part answers, matching board answer-key formatting.
- Use precise scientific terminology as it appears in the textbook, not simplified/casual language.
- Include relevant examples only where the textbook itself gives them.
- Keep it exam-appropriate in length — complete, but no padding or repetition.

{history_text}Relevant textbook content:
{context_text}

Question: {question}"""


# ─── ROUTES ────────────────────────────────────────────────────────────────
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request):
    app_state = request.app.state

    # 1. Retrieve relevant chunks
    chunks = retrieve(request.app, req.question, req.subject, req.chapter, req.history)
    if not chunks:
        raise HTTPException(status_code=404, detail="No relevant content found for this query.")

    # 2. Collect unique image URLs from retrieved chunks (preserve order)
    seen, image_urls = set(), []
    for c in chunks:
        for img_id in c["image_ids"]:
            url = build_image_url(img_id)
            if url not in seen:
                seen.add(url)
                image_urls.append(url)

    # 3. Build prompt and call Gemini
    prompt = build_prompt(req.question, chunks, req.history)
    response = app_state.gemini.generate_content(prompt)
    answer = response.text.strip()

    # 4. Return answer + images + sources
    sources = [
        {"subject": c["subject"], "chapter": c["chapter"], "page": c["page"], "score": c["score"]}
        for c in chunks
    ]
    return ChatResponse(answer=answer, images=image_urls, sources=sources)


@app.get("/health")
async def health(request: Request):
    count = request.app.state.collection.count()
    return {"status": "ok", "indexed_chunks": count, "model": GEMINI_MODEL}