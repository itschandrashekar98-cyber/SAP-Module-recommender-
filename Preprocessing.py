import os
import json
import re
import textwrap

INPUT_BASE_DIR = "scraped_data"
OUTPUT_BASE_DIR = "final_text"

MAX_LINE_WIDTH = 100
SENTENCES_PER_PARAGRAPH = 4

# SAP header phrases to strip (SAFE, minimal)
HEADER_PHRASES = [
    "sap help portal home",
    "sap s/4hana",
    "sap s4hana",
    "s/4hana",
]

def normalize(text):
    return re.sub(r"\s+", " ", text.lower()).strip()

def split_sentences(text):
    return re.split(r'(?<=[.!?])\s+', text)

def strip_header(text):
    t = text
    t_norm = normalize(t)
    for h in HEADER_PHRASES:
        if t_norm.startswith(h):
            # remove first ~200 chars safely
            return t[200:].lstrip()
    return text

def format_text(text):
    sentences = split_sentences(text)
    paragraphs = []
    buf = []

    for s in sentences:
        if s.strip():
            buf.append(s.strip())
        if len(buf) >= SENTENCES_PER_PARAGRAPH:
            para = " ".join(buf)
            wrapped = "\n".join(textwrap.wrap(para, MAX_LINE_WIDTH))
            paragraphs.append(wrapped)
            buf = []

    if buf:
        para = " ".join(buf)
        wrapped = "\n".join(textwrap.wrap(para, MAX_LINE_WIDTH))
        paragraphs.append(wrapped)

    return "\n\n".join(paragraphs)

def main():
    print("\n🚀 FINAL PREPROCESSING STARTED")

    if not os.path.exists(INPUT_BASE_DIR):
        print("❌ scraped_data folder not found")
        return

    files_written = 0

    for component in os.listdir(INPUT_BASE_DIR):
        comp_dir = os.path.join(INPUT_BASE_DIR, component)
        if not os.path.isdir(comp_dir):
            continue

        print(f"\n🔹 Component: {component}")

        out_dir = os.path.join(OUTPUT_BASE_DIR, component)
        os.makedirs(out_dir, exist_ok=True)

        for fname in os.listdir(comp_dir):
            if not fname.lower().endswith(".json"):
                continue

            fpath = os.path.join(comp_dir, fname)
            print(f"   📄 Reading {fname}")

            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)

            texts = []

            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        texts.append(item.get("visible_text", ""))
            elif isinstance(data, dict):
                texts.append(data.get("visible_text", ""))

            raw_text = " ".join(t for t in texts if t.strip())

            if not raw_text.strip():
                print("      ⚠ No visible_text → skipped")
                continue

            # 🔥 KEY FIXES
            raw_text = strip_header(raw_text)
            formatted = format_text(raw_text)

            out_path = os.path.join(
                out_dir, fname.replace(".json", ".txt")
            )

            with open(out_path, "w", encoding="utf-8") as f:
                f.write(formatted)

            files_written += 1
            print(f"      ✔ Written {out_path}")

    print(f"\n✅ DONE — {files_written} text files created")
    print("📁 Output folder:", OUTPUT_BASE_DIR)

if __name__ == "__main__":
    main()
