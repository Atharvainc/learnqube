# LearnQube APIs (Science Textbook Scope)

Backend services and data-processing pipeline for **LearnQube**, currently scoped to the **Maharashtra SSC Board Science 1 textbook (`science1`, Chapters 1–10)**.

It consists of three independent **FastAPI** services:

| Service | File | Purpose | Data Required | Default Suggested Port |
| --- | --- | --- | --- | --- |
| **Textbook Data API** | `data_api.py` | Serves extracted textbook text chunks & diagram image URLs per chapter (for flashcards / study material) | `extracted_images/` | `8001` |
| **RAG Chatbot API** | `rag_api.py` | Answers student questions in SSC Board model-answer style with source citations & related diagram URLs | `chroma_db/`, `extracted_images/`, `GEMINI_API_KEY` | `8002` |
| **Exam Generator API** | `exam_api.py` | Generates Unit Test (20m), Mid-Semester (40m), or End-Semester (60m) exam papers in JSON or Markdown | `questions/` | `8003` |

> **Scope Note:** All scripts and endpoints currently target `science1` (`ch1`–`ch10`).

---

## 1. Getting the Code & Pre-Built Data (GitHub + Google Drive)

Because `.gitignore` excludes `.venv`, `.env`, `*.zip`, and all data folders (`txtbk/`, `question_bank/`, `extracted_images/`, `chroma_db/`, `questions/`), cloning the GitHub repo gives you the code only. The pre-built `science1` data bundle (`learnqube-science1-data.zip`, ~32.25 MB, 141 files) is shared separately via Google Drive.

### Download Links
- **GitHub Repository:** `https://github.com/Atharvainc/learnqube.git`
- **Pre-Built Data Zip (`learnqube-science1-data.zip`):** `https://drive.google.com/drive/folders/1FnjnZfd_Hvzuk00qLHsahvkeh1APQMTP?usp=sharing`  
  *(Contains `extracted_images/`, `chroma_db/`, and `questions/` for `science1` Chapters 1–10.)*

### Quick Start for Teammates
1. **Clone the repository:**
   ```bash
   git clone https://github.com/Atharvainc/learnqube.git
   cd learnqube
   ```
2. **Download `learnqube-science1-data.zip` from the Google Drive link above** and extract it directly into the `learnqube/` root folder:
   - **Windows (PowerShell):**
     ```powershell
     Expand-Archive -Path .\learnqube-science1-data.zip -DestinationPath . -Force
     ```
   - **macOS / Linux:**
     ```bash
     unzip -o learnqube-science1-data.zip -d .
     ```
   - *(Optional, via CLI if the link is public):* `pip install gdown && gdown --fuzzy "<PASTE_GDRIVE_LINK_HERE>" -O learnqube-science1-data.zip`
3. **Complete [Section 2 (Environment Setup)](#2-environment-setup)** and add your own `.env` with `GEMINI_API_KEY`.
4. **Start all 3 APIs** as shown in [Section 4 (Starting the APIs)](#4-starting-the-apis).

> **Note:** Never share or commit `.env` or `.venv/` — each teammate should create their own `.venv` and `.env`.

<details>
<summary>Alternative ways to share (if not using GitHub + Google Drive)</summary>

- **Single Zip Archive (No Git):** Zip the project excluding `.venv/`, `.env`, and `__pycache__/`, and include `extracted_images/`, `chroma_db/`, and `questions/`.
- **Code + Raw PDFs Only (~4.6 MB):** Share only `txtbk/` (~4.05 MB) and `question_bank/` (~0.51 MB) and run the pipeline scripts in [Section 3 (Method 2)](#method-2--build-everything-from-raw-pdfs) locally.
- **Host Locally & Expose Endpoints:** Run all 3 APIs with `--host 0.0.0.0` on ports `8001`, `8002`, `8003` and share your LAN IP, Tailscale IP, or a tunnel URL (Cloudflare Tunnel / ngrok).

</details>

---

## 2. Environment Setup

### Prerequisites
- **Python 3.12+** (see `.python-version`)
- A **Google Gemini API key** (`GEMINI_API_KEY`) — required for `rag_api.py` (and for `question_extract.py` / `batch_extract_questions.py` if re-extracting questions). `data_api.py` and `exam_api.py` do **not** call Gemini at runtime.

### Install Dependencies

> **Important:** `pyproject.toml` does not currently list `fastapi` or `pymupdf`, so use `requirements.txt` (with either `pip` or `uv pip`) rather than `uv sync` alone.

#### Method 1 — Standard `venv` + `pip`
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

#### Method 2 — Using `uv` (Faster)
**Windows (PowerShell):**
```powershell
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

**macOS / Linux:**
```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Configure `.env`
Create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```
*(Optional for `exam_api.py`: set `QUESTIONS_ROOT=./custom/path` if your question JSONs are stored outside `./questions`.)*

---

## 3. Loading the Data

Verify your project root looks like this before starting the APIs:
```text
learnqube/
├── data_api.py
├── rag_api.py
├── exam_api.py
├── extracted_images/
│   └── science1/
│       ├── ch1/ (chunks.json + page*.png)
│       └── ... ch10/
├── chroma_db/
├── questions/
│   └── science1/
│       ├── ch1.json
│       └── ... ch10.json
├── txtbk/              # (only needed if re-extracting textbook PDFs)
│   └── science1/ (s1c1.pdf ... s1c10.pdf)
└── question_bank/      # (only needed if re-extracting question PDFs)
    └── science1/ (ch1.pdf ... ch10.pdf)
```

### Method 1 — Use Pre-Built Data (Fastest)
If you received `extracted_images/`, `chroma_db/`, and `questions/`, place them directly in the project root. No data-loading scripts need to be run — skip straight to [Section 4](#4-starting-the-apis).

### Method 2 — Build Everything from Raw PDFs
Make sure your virtual environment is activated and the raw PDFs are placed at:
- Textbook chapters: `txtbk/science1/s1c1.pdf` … `s1c10.pdf`
- Question bank chapters: `question_bank/science1/ch1.pdf` … `ch10.pdf`

Run the three pipeline steps in order:

1. **Extract textbook text chunks & diagrams (`extracted_images/`):**
   ```bash
   python batch_extract.py
   ```
   - Reads `txtbk/science1/*.pdf` via `pdfextract.py`.
   - Writes `extracted_images/science1/ch<N>/chunks.json` and PNG images.
   - *(To test a single file, edit `PDF_PATH`/`OUTPUT_DIR` in `pdfextract.py` and run `python pdfextract.py`.)*

2. **Build the ChromaDB vector index (`chroma_db/`):**
   ```bash
   python build_chroma_index.py
   ```
   - Reads `extracted_images/*/*/chunks.json`, links same-page images to text chunks, embeds with `BAAI/bge-large-en-v1.5` (downloads the Hugging Face model on first run), and indexes into `./chroma_db` (collection `text_chunks`).
   - Also runs a built-in sanity query at the end.

3. **Extract structured question JSONs (`questions/`):**
   ```bash
   python batch_extract_questions.py
   ```
   - Reads `question_bank/science1/*.pdf` and uses Gemini (`GEMINI_API_KEY`) via `question_extract.py` to produce `questions/science1/ch1.json` … `ch10.json`.
   - `SKIP_EXISTING = True` skips chapters whose JSON already exists; re-run if any chapter fails.
   - *(To test a single chapter first, run `python question_extract.py`, which defaults to `./question_bank/science1/ch1.pdf`.)*

### Method 3 — Hybrid (Pre-Extracted JSONs, Rebuild Vector DB Locally)
If you shared `extracted_images/` and `questions/` (without the 14.4 MB `chroma_db/`), just run step 2:
```bash
python build_chroma_index.py
```

---

## 4. Starting the APIs

> **Important:** All three FastAPI apps default to port `8000` if `--port` is omitted. When running them together on the same machine, assign **separate ports** (e.g., `8001`, `8002`, `8003`).
>
> Also note: `data_api.py` docstring mentions `api:app`, but the actual module name is `data_api:app`.

### Run Individually
```bash
# 1. Textbook Data API
uvicorn data_api:app --host 0.0.0.0 --port 8001 --reload

# 2. RAG Chatbot API (first run downloads BAAI/bge-large-en-v1.5 if not cached)
uvicorn rag_api:app --host 0.0.0.0 --port 8002 --reload

# 3. Exam Generator API
uvicorn exam_api:app --host 0.0.0.0 --port 8003 --reload
```
*(Omit `--reload` in production or when running in background jobs. Use `--host 127.0.0.1` instead of `0.0.0.0` if only local backend access is needed.)*

### Run All Three Simultaneously

#### Option A — Three Separate Terminals (Recommended for Dev Logs)
Activate `.venv` in each terminal and run one of the three `uvicorn` commands above.

#### Option B — Single Windows PowerShell Session (Background Jobs)
```powershell
Start-Job -Name data_api -ScriptBlock { Set-Location $using:PWD; .\.venv\Scripts\uvicorn.exe data_api:app --host 0.0.0.0 --port 8001 }
Start-Job -Name rag_api  -ScriptBlock { Set-Location $using:PWD; .\.venv\Scripts\uvicorn.exe rag_api:app  --host 0.0.0.0 --port 8002 }
Start-Job -Name exam_api -ScriptBlock { Set-Location $using:PWD; .\.venv\Scripts\uvicorn.exe exam_api:app --host 0.0.0.0 --port 8003 }

# Check status / logs / stop all:
Get-Job
Receive-Job -Name rag_api -Keep
Stop-Job data_api, rag_api, exam_api; Remove-Job data_api, rag_api, exam_api
```

#### Option C — Single Bash Shell (macOS / Linux)
```bash
uvicorn data_api:app --host 0.0.0.0 --port 8001 &
uvicorn rag_api:app  --host 0.0.0.0 --port 8002 &
uvicorn exam_api:app --host 0.0.0.0 --port 8003 &
wait
```

### Verify Services Are Up
- Swagger Docs:
  - Data API: `http://127.0.0.1:8001/docs`
  - RAG API: `http://127.0.0.1:8002/docs`
  - Exam API: `http://127.0.0.1:8003/docs`
- Health / Quick Checks:
  ```bash
  curl http://127.0.0.1:8001/health
  curl http://127.0.0.1:8002/health
  curl http://127.0.0.1:8003/subjects/science1/chapters
  ```

---

## 5. Integrating in Your Backend

Configure three base URLs in your main backend's environment:
```env
DATA_API_URL=http://127.0.0.1:8001
RAG_API_URL=http://127.0.0.1:8002
EXAM_API_URL=http://127.0.0.1:8003
```

### API Reference

#### 1) Textbook Data API (`DATA_API_URL` — `:8001`)
Used for listing subjects/chapters and fetching textbook chunks + diagrams (e.g., flashcard generation).
- `GET /health` → `{"status": "ok", "subjects_available": ["science1"]}`
- `GET /subjects` → `{"subjects": ["science1"]}`
- `GET /subjects/{subject}/chapters` → `{"subject": "science1", "chapters": ["ch1", "ch10", "ch2", ...]}`
- `GET /subjects/{subject}/chapters/{chapter}` (e.g., `chapter = "ch1"`) →
  ```json
  {
    "subject": "science1",
    "chapter": "ch1",
    "text_count": 42,
    "image_count": 8,
    "text": [
      { "page": 1, "content": "...", "images": ["/images/science1/ch1/page1_img1.png"] }
    ],
    "images": [
      { "page": 1, "url": "/images/science1/ch1/page1_img1.png", "caption": "..." }
    ]
  }
  ```
- `GET /images/{subject}/{chapter}/{filename}` — Static image file server.

#### 2) RAG Chatbot API (`RAG_API_URL` — `:8002`)
Used for student Q&A grounded in ChromaDB textbook chunks.
- `GET /health` → `{"status": "ok", "indexed_chunks": <int>, "model": "gemini-flash-latest"}`
- `POST /chat`
  - **Request JSON:**
    ```json
    {
      "question": "What is total internal reflection?",
      "history": [
        { "role": "user", "content": "Explain refraction of light" },
        { "role": "assistant", "content": "..." }
      ],
      "subject": "science1",
      "chapter": "ch6"
    }
    ```
    *(Only `question` is required; `history` defaults to `[]`, and `subject`/`chapter` are optional string filters such as `"science1"` and `"ch1"`–`"ch10"`.)*
  - **Response JSON:**
    ```json
    {
      "answer": "...",
      "images": ["/images/science1/ch6/page5_img1.png"],
      "sources": [
        { "subject": "science1", "chapter": "ch6", "page": 5, "score": 0.8421 }
      ]
    }
    ```
- `GET /images/{subject}/{chapter}/{filename}` — Static image file server.

#### 3) Exam Generator API (`EXAM_API_URL` — `:8003`)
Used for generating practice exams from `questions/<subject>/ch<N>.json`.
- `GET /subjects/{subject}/chapters` →
  ```json
  [
    {
      "chapter": 1,
      "questions": 28,
      "by_type": { "mcq": 4, "give_reason": 5, "short_notes": 6 }
    }
  ]
  ```
- `POST /generate?format=json` (or `?format=markdown`)
  - **Request JSON:**
    ```json
    {
      "chapters": [1, 2, 3],
      "subject": "science1",
      "seed": 12345,
      "title": "Science 1 - Unit Test 1",
      "include_figure_questions": false
    }
    ```
    - `chapters` (required): **integer** list (`[1, 2, 3]`, unlike `"ch1"` in the other two APIs).
      - `1–3` chapters → **Unit Test** (20 marks)
      - `4–6` chapters → **Mid-Semester** (40 marks)
      - `7+` chapters → **End-Semester** (60 marks)
    - `seed` (optional): reuse a returned seed to deterministically regenerate the exact same paper.
  - **Response:**
    - When `format=json` (default): `{"title", "paper_type", "total_marks", "chapters", "seed", "warnings", "sections", "markdown"}`
    - When `format=markdown`: `text/markdown` plain text response.

---

### Important Integration Notes

1. **Resolve Relative `/images/...` URLs:**
   Both `data_api.py` and `rag_api.py` return relative image paths like `"/images/science1/ch1/page1_img1.png"`. Your backend should either:
   - Prefix them with your public base URL (or proxy route) before sending to the frontend, **or**
   - Expose a reverse-proxy route (e.g., `/api/images/*` → `http://127.0.0.1:8001/images/*`).
2. **Chapter ID Format Difference:**
   - `data_api.py` & `rag_api.py` use string folder IDs: `"ch1"`, `"ch2"`, …, `"ch10"`.
   - `exam_api.py` uses positive integers: `1`, `2`, …, `10`.
3. **CORS:**
   None of the three FastAPI apps currently enable `CORSMiddleware`. Calling them **server-to-server** from your backend works out of the box. If a browser frontend calls them directly, either route requests through your backend or add `CORSMiddleware` to each app.
4. **Startup Warmup on `rag_api.py`:**
   `rag_api.py` loads `BAAI/bge-large-en-v1.5` and ChromaDB in its `lifespan` hook (takes a few seconds; downloads the embedding model on first launch). Poll `GET /health` before routing user chat traffic.

---

### Backend Integration Examples

#### Node.js / Express (or Next.js / Fastify)
```js
const DATA_API = process.env.DATA_API_URL || "http://127.0.0.1:8001";
const RAG_API  = process.env.RAG_API_URL  || "http://127.0.0.1:8002";
const EXAM_API = process.env.EXAM_API_URL || "http://127.0.0.1:8003";

// 1. Fetch chapter content for flashcards
export async function getChapterContent(subject = "science1", chapter = "ch1") {
  const res = await fetch(`${DATA_API}/subjects/${subject}/chapters/${chapter}`);
  if (!res.ok) throw new Error(`Data API error: ${res.status}`);
  const data = await res.json();
  // Prefix image paths if your frontend fetches images through a backend proxy
  data.images = data.images.map((img) => ({ ...img, url: `${DATA_API}${img.url}` }));
  return data;
}

// 2. Ask the RAG chatbot
export async function askChatbot({ question, history = [], subject = "science1", chapter = null }) {
  const res = await fetch(`${RAG_API}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history, subject, chapter }),
  });
  if (!res.ok) throw new Error(`RAG API error: ${res.status}`);
  const data = await res.json();
  data.images = data.images.map((path) => `${RAG_API}${path}`);
  return data;
}

// 3. Generate an exam paper
export async function generateExam({ chapters, subject = "science1", seed = null, format = "json" }) {
  const res = await fetch(`${EXAM_API}/generate?format=${format}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ chapters, subject, seed }),
  });
  if (!res.ok) throw new Error(`Exam API error: ${res.status}`);
  return format === "markdown" ? res.text() : res.json();
}
```

#### Python Backend (`httpx`)
```python
import os
import httpx

DATA_API = os.getenv("DATA_API_URL", "http://127.0.0.1:8001")
RAG_API  = os.getenv("RAG_API_URL",  "http://127.0.0.1:8002")
EXAM_API = os.getenv("EXAM_API_URL", "http://127.0.0.1:8003")

async def ask_rag(question: str, subject: str = "science1", chapter: str | None = None):
    async with httpx.AsyncClient(timeout=60.0) as client:
        r = await client.post(
            f"{RAG_API}/chat",
            json={"question": question, "subject": subject, "chapter": chapter, "history": []},
        )
        r.raise_for_status()
        return r.json()

async def create_exam(chapters: list[int], subject: str = "science1"):
    async with httpx.AsyncClient(timeout=30.0) as client:
        r = await client.post(
            f"{EXAM_API}/generate",
            params={"format": "json"},
            json={"chapters": chapters, "subject": subject},
        )
        r.raise_for_status()
        return r.json()
```
