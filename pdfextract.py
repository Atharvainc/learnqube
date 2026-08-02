import fitz  # PyMuPDF
import os
import io
import json
from PIL import Image

# ─── CONFIG ───────────────────────────────────────────────────────────────────
PDF_PATH         = "./txtbk/science1/s1c1.pdf"
OUTPUT_DIR       = "./extracted_images/science1/ch1"
MIN_IMAGE_WIDTH  = 150    # minimum actual pixel width (after extraction)
MIN_IMAGE_HEIGHT = 100    # minimum actual pixel height (after extraction)
MIN_FONT_SIZE    = 7
CAPTION_COLOR    = 0xec008c   # Pink/magenta used for figure captions in SSC textbooks
CAPTION_MAX_DIST = 100        # Max PDF points below image to search for caption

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

            full_text = full_text.strip()
            if len(full_text) < 15 or full_text.isdigit():
                continue
            if any(p in full_text.lower() for p in NOISE_PHRASES):
                continue

            chunks.append({
                "type":    "text",
                "page":    page_num + 1,
                "content": full_text,
            })

        # ── IMAGES ───────────────────────────────────────────────────────────
        for img_index, img_info in enumerate(page.get_images(full=True)):
            xref  = img_info[0]
            rects = page.get_image_rects(xref)
            if not rects:
                continue
            img_rect = rects[0]  # PDF coordinate rect (used for position/sidebar checks)

            # Skip images inside sidebar boxes (using PDF rect for position)
            if is_in_sidebar(img_rect, sidebar_rects):
                continue

            # Extract the image to check actual pixel dimensions
            try:
                base_image  = doc.extract_image(xref)
                image_bytes = base_image["image"]
                image       = Image.open(io.BytesIO(image_bytes))
            except Exception as e:
                print(f"  Skipped unreadable image p{page_num+1} img{img_index+1}: {e}")
                continue

            # Filter by ACTUAL pixel size (not PDF rect size)
            if image.width < MIN_IMAGE_WIDTH or image.height < MIN_IMAGE_HEIGHT:
                continue

            if image.mode not in ("RGB", "RGBA"):
                image = image.convert("RGB")

            filename = f"page{page_num+1}_img{img_index+1}.png"
            filepath = os.path.join(OUTPUT_DIR, filename)
            image.save(filepath, "PNG")

            # Find caption using color-based text detection
            caption = find_caption(img_rect, raw_blocks, sidebar_rects)

            print(f"  Saved: {filename} ({image.width}x{image.height})"
                  + (f"\n    Caption: {caption}" if caption else ""))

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