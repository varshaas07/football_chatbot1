import streamlit as st
from pathlib import Path
import pandas as pd
from io import BytesIO

from config.config import (
    DATA_PATH, VECTORS_PATH, METADATA_PATH, DOCS_DIR,
    CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL
)

from utils.ingest import (
    ingest_file, extract_events_from_text,
    extract_events_from_excel_rows, is_football_text
)

from models.retriever_numpy import NumpyRetriever
from models.llm import answer_with_rag

st.set_page_config(page_title="Football Chatbot", page_icon="⚽")
st.title("⚽ Football Chatbot — Excel + PDF RAG Support")

Path("data").mkdir(exist_ok=True)
DOCS_DIR.mkdir(exist_ok=True)

retriever = NumpyRetriever(
    vectors_path=str(VECTORS_PATH),
    metadata_path=str(METADATA_PATH),
    model_name=EMBEDDING_MODEL
)

uploaded = st.sidebar.file_uploader(
    "Upload Excel for events + PDF/TXT/IMG for RAG",
    type=["xlsx", "pdf", "txt", "md", "jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if st.sidebar.button("📥 Ingest uploaded files"):

    for p in DOCS_DIR.glob("*"):
        p.unlink()

    for p in [VECTORS_PATH, METADATA_PATH]:
        try:
            p.unlink()
        except:
            pass

    all_chunks = []
    excel_rows = []
    full_text = ""

    for up in uploaded:

        # -----------------------
        # EXCEL LOADING FIXED!
        # -----------------------
        if up.name.lower().endswith(".xlsx"):
            try:
                df = pd.read_excel(BytesIO(up.getbuffer()), engine="openpyxl")
            except Exception as e:
                st.sidebar.error(f"❌ Excel read error: {e}")
                continue

            st.sidebar.write("DEBUG COLUMNS:", list(df.columns))

            event_col = None
            for c in df.columns:
                if "event" in str(c).lower():
                    event_col = c

            if not event_col:
                st.sidebar.error("❌ No event column found in Excel!")
                continue

            rows = [{"event": str(v).lower().strip()} for v in df[event_col].tolist()]

            st.sidebar.write("DEBUG EXCEL ROWS LOADED:", rows[:20])

            excel_rows.extend(rows)
            continue

        # -----------------------
        # PDF / TXT / IMG → RAG
        # -----------------------
        dest = DOCS_DIR / up.name
        with dest.open("wb") as f:
            f.write(up.getbuffer())

        chunks = ingest_file(str(dest), str(DOCS_DIR))
        combined = " ".join(chunk["text"] for chunk in chunks)

        if is_football_text(combined):
            all_chunks.extend(chunks)
            full_text += " " + combined

    # Build RAG index
    if all_chunks:
        retriever.build_index(all_chunks, rebuild=True)

    # Build Event Matrix
    if excel_rows:
        st.session_state["event_matrix"] = extract_events_from_excel_rows(excel_rows)
        st.session_state["event_source"] = "excel"
    else:
        st.session_state["event_matrix"] = extract_events_from_text(full_text)
        st.session_state["event_source"] = "pdf"

    st.sidebar.success("Ingestion Complete!")

# -----------------------
# Sidebar Event Matrix
# -----------------------
st.sidebar.header("Event Matrix")

if "event_matrix" in st.session_state:
    for k, v in st.session_state["event_matrix"].items():
        st.sidebar.write(f"{k}: {v}")
else:
    st.sidebar.write("No event data.")

# -----------------------
# Main Chatbot UI
# -----------------------
query = st.text_input("Ask a football question:")
mode = st.radio("Response Mode:", ["Concise", "Detailed"])

if st.button("Ask"):
    event_matrix = st.session_state.get("event_matrix", None)
    answer = answer_with_rag(query, retriever, str(DATA_PATH), mode, event_matrix)
    st.write(answer)
