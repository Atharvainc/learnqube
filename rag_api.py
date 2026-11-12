"""
rag_api.py — RAG Chatbot API for LearnQube
Migrated to google-genai SDK.

Run: uvicorn rag_api:app --host 0.0.0.0 --port 8000 --reload
"""

import os
from contextlib import asynccontextmanager

import chromadb
from google import genai
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

# ─── CONFIG ─────────────────────────────────────────────────────────────────
CHROMA_DIR     = "./chroma_db"
COLLECTION     = "text_chunks"
EMBED_MODEL    = "BAAI/bge-large-en-v1.5"
EXTRACTED_DIR  = "./extracted_images"
IMAGES_URL     = "/images"
TOP_K          = 6
GEMINI_MODEL   = "gemini-flash-latest"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

ACRONYM_EXPANSIONS = {
    "tir": "total internal reflection",
    "emf": "electromotive force",
    "ac":  "alternating current",
    "dc":  "direct current",
    "led": "light emitting diode",
    "uv":  "ultraviolet",
}


# ─── STARTUP ────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set — check your .env file")
    app.state.gemini      = genai.Client(api_key=GEMINI_API_KEY)
    app.state.embedder    = SentenceTransformer(EMBED_MODEL)
    app.state.chroma      = chromadb.PersistentClient(path=CHROMA_DIR)
    app.state.collection  = app.state.chroma.get_collection(COLLECTION)
    print(f"Ready. {app.state.collection.count()} chunks indexed.")
    yield


app = FastAPI(title="LearnQube RAG Chatbot API", version="0.2.0", lifespan=lifespan)
app.mount(IMAGES_URL, StaticFiles(directory=EXTRACTED_DIR), name="images")


# ─── SCHEMA ─────────────────────────────────────────────────────────────────
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    question: str
    history: list[Message] = []
    subject: str | None = Field(default=None, examples=[None])
    chapter: str | None = Field(default=None, examples=[None])

class ChatResponse(BaseModel):
    answer: str
    images: list[str]
    sources: list[dict]


# ─── HELPERS ────────────────────────────────────────────────────────────────
def build_image_url(image_id: str) -> str:
    return f"{IMAGES_URL}/{image_id}"


def expand_acronyms(text: str) -> str:
    words = text.split()
    return " ".join(ACRONYM_EXPANSIONS.get(w.lower().strip("?.,"), w) for w in words)


def retrieve(app, question: str, subject: str | None, chapter: str | None,
             history: list | None = None) -> list[dict]:
    question_expanded = expand_acronyms(question)
    retrieval_query   = question_expanded
    if history:
        last_user = [m.content for m in history if m.role == "user"]
        if last_user:
            retrieval_query = f"{expand_acronyms(last_user[-1])} {question_expanded}"

    q_emb = app.state.embedder.encode(
        [retrieval_query], normalize_embeddings=True
    ).tolist()

    where = None
    if subject and chapter:
        where = {"$and": [{"subject": subject}, {"chapter": chapter}]}
    elif subject:
        where = {"subject": subject}
    elif chapter:
        where = {"chapter": chapter}

    kwargs: dict = dict(query_embeddings=q_emb, n_results=TOP_K)
    if where:
        kwargs["where"] = where  # type: ignore

    results = app.state.collection.query(**kwargs)

    if where and not results["documents"][0]:
        results = app.state.collection.query(query_embeddings=q_emb, n_results=TOP_K)

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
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
    history_text = ""
    if history:
        history_text = "Conversation so far:\n"
        for msg in history[-3:]:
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
questions the textbook doesn't state in exactly those words. Only say the content is not
covered if the underlying concepts genuinely aren't present in the context at all.

Write in the exact style of an SSC Board model answer:
- No greetings, no conversational filler, no meta-commentary.
- Start directly with the definition or the core answer.
- Use numbered or bulleted points for comparisons, differences, or multi-part answers.
- Use precise scientific terminology as it appears in the textbook.
- Include relevant examples only where the textbook itself gives them.
- Keep it exam-appropriate in length — complete, but no padding.

{history_text}Relevant textbook content:
{context_text}

Question: {question}"""


# ─── ROUTES ─────────────────────────────────────────────────────────────────
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request):
    app_state = request.app.state

    chunks = retrieve(request.app, req.question, req.subject, req.chapter, req.history)
    if not chunks:
        raise HTTPException(status_code=404, detail="No relevant content found.")

    seen, image_urls = set(), []
    for c in chunks:
        for img_id in c["image_ids"]:
            url = build_image_url(img_id)
            if url not in seen:
                seen.add(url)
                image_urls.append(url)

    prompt   = build_prompt(req.question, chunks, req.history)
    response = app_state.gemini.models.generate_content(
        model=GEMINI_MODEL, contents=prompt
    )
    answer = response.text.strip()

    sources = [
        {"subject": c["subject"], "chapter": c["chapter"], "page": c["page"], "score": c["score"]}
        for c in chunks
    ]
    return ChatResponse(answer=answer, images=image_urls, sources=sources)


@app.get("/health")
async def health(request: Request):
    count = request.app.state.collection.count()
    return {"status": "ok", "indexed_chunks": count, "model": GEMINI_MODEL}