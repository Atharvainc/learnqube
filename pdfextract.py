import fitz  # PyMuPDF
import os
import io
import json
import re
from PIL import Image

# ─── CONFIG ───────────────────────────────────────────────────────────────────
PDF_PATH         = "./txtbk/science1/s1c6.pdf"
OUTPUT_DIR       = "./extracted_images/science1/ch6"
MIN_IMAGE_WIDTH  = 150    # minimum actual pixel width (after extraction)
MIN_IMAGE_HEIGHT = 100    # minimum actual pixel height (after extraction)
MIN_FONT_SIZE    = 7
MIN_WORD_COUNT   = 5      # blocks shorter than this are usually table cells/labels/fragments, not prose
CAPTION_COLOR    = 0xec008c   # Pink/magenta used for figure captions in SSC textbooks
CAPTION_MAX_DIST = 100        # Max PDF points below image to search for caption
CLUSTER_GAP    = 12   # max gap (pdf points) between image rects to treat as one figure
RENDER_ZOOM    = 3    # upscale factor when rendering the merged region (higher = sharper)
MIN_CLUSTER_W  = 30   # minimum merged-cluster width (pdf points) to keep
MIN_CLUSTER_H  = 20   # minimum merged-cluster height (pdf points) to keep
MAX_CLUSTER_WIDTH  = 280   # pdf points — refuse merges that would grow past this
MAX_CLUSTER_HEIGHT = 220  # pdf points

SIDEBAR_BLOCK_STARTS = [
    "can you recall", "do you know", "try this", "use your brain power",
    "think about it", "use of ict", "activity", "find out", "project:",
    "introduction to scientist", "an introduction to scientists",
    "search on the web", "collect information", "solved examples",
]

NOISE_PHRASES = [
    "can you recall", "do you know", "use your brain power",
    "always remember", "introduction to scientists", "use of ict",
    "try this", "think about it", "solved examples", "project:",
    "search on the web", "collect information",
]

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─── HELPERS ──────────────────────────────────────────────────────────────────

def get_sidebar_rects(page: fitz.Page) -> list[fitz.Rect]:
    """Detect colored sidebar boxes from drawing layer + first-line text match."""
    drawings = page.get_drawings()
    blocks   = page.get_text("dict")["blocks"]  # type: ignore
    seen_y, sidebar_rects = [], []

    for d in drawings:
        r, fill = d["rect"], d["fill"]
        if (r.x1 - r.x0) > 80 and (r.y1 - r.y0) > 20 and fill is not None:
            if not any(abs(r.y0 - sy) < 3 for sy in seen_y):
                seen_y.append(r.y0)
                for b in blocks:
                    if b["type"] != 0: continue  # type: ignore
                    if fitz.Rect(b["bbox"]).intersects(r):  # type: ignore
                        for line in b["lines"]:  # type: ignore
                            for span in line["spans"]:  # type: ignore
                                t = span["text"].strip().lower()  # type: ignore
                                if t:
                                    if any(t.startswith(kw) for kw in SIDEBAR_BLOCK_STARTS):
                                        sidebar_rects.append(r)
                                    break
                            break
                        break
    return sidebar_rects


def is_in_sidebar(rect, sidebar_rects: list[fitz.Rect]) -> bool:
    r = fitz.Rect(rect)
    for sb in sidebar_rects:
        inter = r & sb
        if not inter.is_empty:
            if (inter.width * inter.height) / max(r.width * r.height, 1) > 0.4:
                return True
    return False


def get_first_span(block) -> str:
    for line in block["lines"]:  # type: ignore
        for span in line["spans"]:  # type: ignore
            t = span["text"].strip()  # type: ignore
            if t:
                return t.lower()
    return ""


def is_question_heavy(text: str, ratio_threshold: float = 0.4) -> bool:
    """
    True if a block looks like a list of review/recall questions rather than
    body prose — e.g. "1. What are the types of matter? 2. What are the
    types of elements? ...". These slip past NOISE_PHRASES because they
    don't contain a trigger keyword, they're just bare numbered questions.
    """
    # Numbered items that each end in a question mark, e.g. "1. ...?" "2. ...?"
    numbered_questions = re.findall(r"\d+\.\s*[^.?!]{3,}\?", text)
    if len(numbered_questions) >= 2:
        return True

    # Fallback: split into sentences and check what fraction are questions.
    sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", text) if s.strip()]
    if not sentences:
        return False
    question_count = sum(1 for s in sentences if s.endswith("?"))
    return (question_count / len(sentences)) >= ratio_threshold


def find_caption(image_rect: fitz.Rect, blocks, sidebar_rects: list[fitz.Rect]) -> str:
    """
    Find figure caption: pink-colored text within CAPTION_MAX_DIST pts below
    the image that horizontally overlaps it.
    """
    candidates = []

    for b in blocks:
        if b["type"] != 0: continue  # type: ignore
        if is_in_sidebar(b["bbox"], sidebar_rects): continue  # type: ignore

        bx, by, bx2, by2 = b["bbox"]  # type: ignore

        if by < image_rect.y1 - 20: continue
        if by > image_rect.y1 + CAPTION_MAX_DIST: continue

        horiz_overlap = min(bx2, image_rect.x1) - max(bx, image_rect.x0)
        if horiz_overlap < 15: continue

        caption_text      = ""
        has_caption_color = False
        for line in b["lines"]:  # type: ignore
            for span in line["spans"]:  # type: ignore
                if span.get("color") == CAPTION_COLOR:  # type: ignore
                    has_caption_color = True
                caption_text += span["text"] + " "  # type: ignore

        caption_text = caption_text.strip()
        if has_caption_color and caption_text:
            candidates.append((by, caption_text))

    candidates.sort(key=lambda x: x[0])
    return " ".join(c[1] for c in candidates)

def cluster_rects(rects: list, max_gap: float,
                   max_width: float = MAX_CLUSTER_WIDTH,
                   max_height: float = MAX_CLUSTER_HEIGHT) -> list:
    """
    Merge image rects that are close together into unified bounding rects,
    but refuse any merge that would grow the cluster past max_width/max_height.
    This stops unrelated nearby icons from chaining into one giant region.
    """
    if not rects:
        return []
 
    clusters = [fitz.Rect(r) for r in rects]
 
    changed = True
    while changed:
        changed = False
        merged = []
        used = [False] * len(clusters)
 
        for i in range(len(clusters)):
            if used[i]:
                continue
            base = fitz.Rect(clusters[i])
            used[i] = True
 
            for j in range(i + 1, len(clusters)):
                if used[j]:
                    continue
 
                a = fitz.Rect(base.x0 - max_gap / 2, base.y0 - max_gap / 2,
                               base.x1 + max_gap / 2, base.y1 + max_gap / 2)
                b = clusters[j]
                b_exp = fitz.Rect(b.x0 - max_gap / 2, b.y0 - max_gap / 2,
                                    b.x1 + max_gap / 2, b.y1 + max_gap / 2)
 
                if not a.intersects(b_exp):
                    continue
 
                candidate = fitz.Rect(
                    min(base.x0, b.x0), min(base.y0, b.y0),
                    max(base.x1, b.x1), max(base.y1, b.y1),
                )
 
                # Refuse the merge if it would grow past the size cap —
                # this is what stops distant icons from chaining together.
                if candidate.width > max_width or candidate.height > max_height:
                    continue
 
                base = candidate
                used[j] = True
                changed = True
 
            merged.append(base)
 
        clusters = merged
 
    return clusters

# ─── MAIN EXTRACTOR ───────────────────────────────────────────────────────────

def extract_text_and_images(pdf_path: str) -> list[dict]:
    doc    = fitz.open(pdf_path)
    chunks = []

    print(f"Processing: {pdf_path} ({len(doc)} pages)\n")

    for page_num in range(len(doc)):
        page          = doc[page_num]
        sidebar_rects = get_sidebar_rects(page)
        raw_blocks    = page.get_text("dict")["blocks"]  # type: ignore

        # ── TEXT ─────────────────────────────────────────────────────────────
        for block in raw_blocks:
            if block["type"] != 0: continue  # type: ignore
            if is_in_sidebar(block["bbox"], sidebar_rects): continue  # type: ignore
            if any(get_first_span(block).startswith(kw) for kw in SIDEBAR_BLOCK_STARTS):
                continue

            full_text = ""
            for line in block["lines"]:  # type: ignore
                for span in line["spans"]:  # type: ignore
                    if span["size"] >= MIN_FONT_SIZE:  # type: ignore
                        full_text += span["text"] + " "  # type: ignore

            full_text = re.sub(r"\s+", " ", full_text).strip()
            if len(full_text) < 15 or full_text.isdigit():
                continue
            if len(full_text.split()) < MIN_WORD_COUNT:
                continue
            if any(p in full_text.lower() for p in NOISE_PHRASES):
                continue
            if is_question_heavy(full_text):
                continue

            chunks.append({
                "type":    "text",
                "page":    page_num + 1,
                "content": full_text,
            })

         # ── IMAGES ───────────────────────────────────────────────────────────
        raw_image_rects = []
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            for r in page.get_image_rects(xref):
                if not is_in_sidebar(r, sidebar_rects):
                    raw_image_rects.append(r)
 
        clustered_rects = cluster_rects(raw_image_rects, max_gap=CLUSTER_GAP)
 
        for img_index, rect in enumerate(clustered_rects):
            if rect.width < MIN_CLUSTER_W or rect.height < MIN_CLUSTER_H:
                continue
 
            pad = 5
            render_rect = fitz.Rect(rect.x0 - pad, rect.y0 - pad, rect.x1 + pad, rect.y1 + pad)
            render_rect = render_rect & page.rect  # clamp to page bounds
 
            pix = page.get_pixmap(clip=render_rect, matrix=fitz.Matrix(RENDER_ZOOM, RENDER_ZOOM))
 
            filename = f"page{page_num+1}_img{img_index+1}.png"
            filepath = os.path.join(OUTPUT_DIR, filename)

            caption = find_caption(render_rect, raw_blocks, sidebar_rects)
            if not caption:
                continue
            
            pix.save(filepath)
 
            print(f"  Saved: {filename} ({pix.width}x{pix.height})"
                  + (f"\\n    Caption: {caption}" if caption else ""))
 
            chunks.append({
                "type":    "image",
                "page":    page_num + 1,
                "path":    filepath,
                "caption": caption,
            })

    doc.close()
    text_count  = sum(1 for c in chunks if c["type"] == "text")
    image_count = sum(1 for c in chunks if c["type"] == "image")
    print(f"\nDone! {text_count} text chunks, {image_count} images.")
    return chunks


if __name__ == "__main__":
    chunks = extract_text_and_images(PDF_PATH)

    with open(f"{OUTPUT_DIR}/chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print("\n--- Sample Text ---")
    for c in [x for x in chunks if x["type"] == "text"][:3]:
        print(f"  P{c['page']}: {c['content'][:100]}")

    print("\n--- Images + Captions ---")
    for c in [x for x in chunks if x["type"] == "image"]:
        print(f"  P{c['page']}: {os.path.basename(c['path'])}")
        if c["caption"]:
            print(f"    Caption: {c['caption']}")