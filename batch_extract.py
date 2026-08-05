"""
batch_extract.py
Runs extract_text_and_images() from pdfextract.py across every chapter PDF
in a textbook folder and writes per-chapter chunks.json files.

Directory contract:
  txtbk/science1/s1c1.pdf  →  extracted_images/science1/ch1/chunks.json + images
  txtbk/science1/s1c2.pdf  →  extracted_images/science1/ch2/chunks.json + images
  ...
"""

import glob
import json
import os
import re

import pdfextract

TEXTBOOK_DIR  = "./txtbk/science1"
EXTRACTED_DIR = "./extracted_images/science1"
PDF_GLOB      = os.path.join(TEXTBOOK_DIR, "*.pdf")


def chapter_folder(pdf_path: str) -> str:
    """s1c3.pdf → 'ch3'"""
    m = re.search(r"c(\d+)", os.path.basename(pdf_path))
    return f"ch{m.group(1)}" if m else os.path.splitext(os.path.basename(pdf_path))[0]


def main():
    pdf_paths = sorted(glob.glob(PDF_GLOB))
    if not pdf_paths:
        print(f"No PDFs found at {PDF_GLOB} — check TEXTBOOK_DIR.")
        return

    for pdf_path in pdf_paths:
        ch_folder  = chapter_folder(pdf_path)
        output_dir = os.path.join(EXTRACTED_DIR, ch_folder)
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n=== {ch_folder}: {pdf_path} ===")

        # Point pdfextract at this chapter's output folder before running
        pdfextract.OUTPUT_DIR = output_dir
        chunks = pdfextract.extract_text_and_images(pdf_path)

        # Tag every chunk with subject + chapter so the indexer knows where it came from
        for c in chunks:
            c["subject"] = "science1"
            c["chapter"] = ch_folder

        out_path = os.path.join(output_dir, "chunks.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)

        text_count  = sum(1 for c in chunks if c["type"] == "text")
        image_count = sum(1 for c in chunks if c["type"] == "image")
        print(f"  Written: {out_path} ({text_count} text, {image_count} images)")


if __name__ == "__main__":
    main()