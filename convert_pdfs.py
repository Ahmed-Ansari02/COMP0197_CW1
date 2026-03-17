"""Convert all lecture PDFs to text files."""
import os
from PyPDF2 import PdfReader

LECTURES_DIR = os.path.join(os.path.dirname(__file__), "LECTURES")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "LECTURES_TEXT")

os.makedirs(OUTPUT_DIR, exist_ok=True)

for filename in sorted(os.listdir(LECTURES_DIR)):
    if not filename.endswith(".pdf"):
        continue
    pdf_path = os.path.join(LECTURES_DIR, filename)
    txt_filename = filename.replace(".pdf", ".txt")
    txt_path = os.path.join(OUTPUT_DIR, txt_filename)

    reader = PdfReader(pdf_path)
    text_parts = []
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            text_parts.append(f"--- Page {i+1} ---\n{page_text}")

    with open(txt_path, "w") as f:
        f.write("\n\n".join(text_parts))

    print(f"Converted {filename} ({len(reader.pages)} pages) -> {txt_filename}")

print(f"\nAll files saved to {OUTPUT_DIR}")
