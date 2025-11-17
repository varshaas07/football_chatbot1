from pathlib import Path
from PyPDF2 import PdfReader
from PIL import Image
import pytesseract
import re

try:
    import pandas as pd
except:
    pd = None


# -------------------------
# PDF / TEXT / IMAGE READERS
# -------------------------

def read_pdf_text(path: Path) -> str:
    try:
        reader = PdfReader(str(path))
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += "\n" + page_text
        return text
    except:
        return ""


def read_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except:
        return ""


def read_image_text(path: Path) -> str:
    try:
        img = Image.open(path)
        return pytesseract.image_to_string(img)
    except:
        return ""


# -------------------------
# CHUNKING
# -------------------------

def chunk_text(text: str, chunk_size=500, overlap=100):
    text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = max(end - overlap, end)
    return chunks


# -------------------------
# INGEST NON-EXCEL FILES
# -------------------------

def ingest_file(src_path, dest_docs_dir, chunk_size=500, overlap=100):
    src = Path(src_path)
    dest_docs_dir = Path(dest_docs_dir)
    dest_docs_dir.mkdir(parents=True, exist_ok=True)

    dest_file = dest_docs_dir / src.name
    with src.open("rb") as f_src, dest_file.open("wb") as f_dst:
        f_dst.write(f_src.read())

    ext = src.suffix.lower()

    if ext == ".pdf":
        text = read_pdf_text(dest_file)
    elif ext in (".txt", ".md"):
        text = read_text_file(dest_file)
    elif ext in (".png", ".jpg", ".jpeg"):
        text = read_image_text(dest_file)
    else:
        text = read_text_file(dest_file)

    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    return [{"doc_id": dest_file.name, "text": c} for c in chunks]


# -------------------------
# EXCEL READER (STRONG FIX)
# -------------------------

def read_events_from_excel(path: str):
    if pd is None:
        return []

    try:
        df = pd.read_excel(path, engine="openpyxl")
    except:
        return []

    cols_lower = {c.lower(): c for c in df.columns}

    event_col = None

    for c in ["event_name", "event", "events"]:
        if c in cols_lower:
            event_col = cols_lower[c]

    if not event_col:
        for col in df.columns:
            if str(col).lower().startswith("event"):
                event_col = col
                break

    if not event_col:
        event_col = df.columns[0]

    rows = []
    for _, r in df.iterrows():
        e = str(r.get(event_col, "")).strip().lower()
        rows.append({"event": e})

    return rows


# -------------------------
# EVENT KEYWORDS
# -------------------------

EVENT_KEYWORDS = {
    "pass_complete": [r"pass.*attempted.*complete", r"pass.*complete"],
    "pass_incomplete": [r"pass.*attempted.*incomplete", r"pass.*incomplete"],
    "shot_on_target": [r"shot.*on.*target"],
    "shot_off_target": [r"shot.*off.*target"],
    "tackle_complete": [r"tackle.*complete"],
    "tackle_incomplete": [r"tackle.*incomplete"],
    "dribble_complete": [r"dribble.*complete"],
    "dribble_incomplete": [r"dribble.*incomplete"],
    "interception": [r"interception"],
    "goal": [r"goal"],
    "foul": [r"foul"],
    "penalty": [r"penalty"],
}


# -------------------------
# EXTRACT EVENTS FROM EXCEL
# -------------------------

def extract_events_from_excel_rows(rows):
    counts = {k: 0 for k in EVENT_KEYWORDS}
    for r in rows:
        text = r["event"].lower()
        for event, patterns in EVENT_KEYWORDS.items():
            for pat in patterns:
                if re.search(pat, text):
                    counts[event] += 1
    return counts


# -------------------------
# EXTRACT EVENTS FROM TEXT (PDF)
# -------------------------

def extract_events_from_text(text: str):
    counts = {k: 0 for k in EVENT_KEYWORDS}
    lower = text.lower()
    for event, patterns in EVENT_KEYWORDS.items():
        for pat in patterns:
            matches = re.findall(pat, lower)
            counts[event] += len(matches)
    return counts


# -------------------------
# FOOTBALL KEYWORD CHECK
# -------------------------

def is_football_text(text: str):
    if not text:
        return False
    lower = text.lower()
    keywords = ["pass", "shot", "tackle", "interception", "dribble", "goal", "foul", "penalty"]
    return any(k in lower for k in keywords)
