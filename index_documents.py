#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
index_documents.py

1. Loads clean text from a PDF or DOCX file.
2. Splits the text into chunks according to a chosen strategy.
3. Creates an embedding vector for each chunk using Google Gemini.
4. Saves chunks + embeddings into PostgreSQL.
5. Prints small previews for debugging.
"""

import os
import re
import argparse
import json

from dotenv import load_dotenv
from PyPDF2 import PdfReader
from docx import Document
import google.generativeai as genai
import psycopg2
from psycopg2.extras import Json

# ---------- 0. Load environment (.env) ----------

# Path where .env, prompt.pdf and this script live
BASE_DIR = r"C:\Users\97254\Documents\macabi"
ENV_PATH = os.path.join(BASE_DIR, ".env")

# Load .env file (GEMINI_API_KEY, POSTGRES_URL)
load_dotenv(ENV_PATH)


# ---------- 1. Load text from file ----------

def load_text(file_path: str) -> str:
    """
    Load clean text from a .pdf or .docx file.
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        reader = PdfReader(file_path)
        pages_text = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            pages_text.append(page_text)
        text = "\n".join(pages_text)

    elif ext == ".docx":
        doc = Document(file_path)
        paragraphs = [p.text for p in doc.paragraphs]
        text = "\n".join(paragraphs)

    else:
        raise ValueError("Unsupported file type. Use .pdf or .docx")

    # Basic cleanup
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{2,}", "\n\n", text)  # collapse many blank lines
    return text.strip()


# ---------- 2. Chunking utilities ----------

def split_fixed(text: str, size: int = 500, overlap: int = 100):
    """
    Split text into fixed-size chunks with character overlap.
    """
    chunks = []
    start = 0
    length = len(text)

    while start < length:
        end = start + size
        chunk = text[start:end]
        chunks.append(chunk)
        # Move with overlap backwards
        start = end - overlap
        if start < 0:
            start = 0

    return chunks


def split_by_sentences(text: str, max_chars: int = 500):
    """
    Split text into chunks based on sentences.
    Several sentences are grouped until max_chars is reached.
    """
    # Very simple sentence splitter (no external libraries)
    sentences = re.split(r'(?<=[\.!?])\s+', text)
    chunks = []
    current = ""

    for sent in sentences:
        if not sent.strip():
            continue

        candidate = (current + " " + sent).strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sent

    if current:
        chunks.append(current)

    return chunks


def split_by_paragraphs(text: str, max_chars: int = 800):
    """
    Split text into chunks based on paragraphs.
    Several paragraphs are grouped until max_chars is reached.
    """
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks = []
    current = ""

    for para in paragraphs:
        candidate = (current + "\n\n" + para).strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = para

    if current:
        chunks.append(current)

    return chunks


def split_text(text: str, strategy: str):
    """
    Dispatch function that calls the right splitting strategy.
    """
    if strategy == "fixed":
        return split_fixed(text, size=500, overlap=100)
    elif strategy == "sentence":
        return split_by_sentences(text, max_chars=500)
    elif strategy == "paragraph":
        return split_by_paragraphs(text, max_chars=800)
    else:
        raise ValueError(f"Unknown split strategy: {strategy}")


# ---------- 3. Gemini embeddings ----------

def init_gemini():
    """
    Initialize Gemini client using GEMINI_API_KEY from .env.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found in .env file")

    genai.configure(api_key=api_key)
    model_name = "models/text-embedding-004"
    return model_name


def create_embeddings(chunks, model_name: str):
    """
    Create an embedding vector for each chunk using Gemini.
    """
    vectors = []

    for i, chunk in enumerate(chunks, start=1):
        chunk = chunk.strip()
        if not chunk:
            continue

        result = genai.embed_content(
            model=model_name,
            content=chunk,
            task_type="retrieval_document"
        )
        vec = result["embedding"]
        vectors.append(vec)
        print(f"  Created embedding #{i} (length {len(vec)})")

    return vectors


# ---------- 4. PostgreSQL helpers ----------

def get_db_connection():
    """
    Open a connection to PostgreSQL using POSTGRES_URL from .env.
    """
    db_url = os.getenv("POSTGRES_URL")
    if not db_url:
        raise RuntimeError("POSTGRES_URL not found in .env file")

    conn = psycopg2.connect(db_url)
    return conn


def ensure_table_exists(conn):
    """
    Create table document_chunks if it does not exist.
    embedding is stored as JSONB (using psycopg2.extras.Json).
    """
    create_sql = """
    CREATE TABLE IF NOT EXISTS document_chunks (
        id SERIAL PRIMARY KEY,
        chunk_text TEXT NOT NULL,
        embedding JSONB NOT NULL,
        filename TEXT NOT NULL,
        strategy_split TEXT NOT NULL,
        created_at TIMESTAMPTZ DEFAULT NOW()
    );
    """
    with conn.cursor() as cur:
        cur.execute(create_sql)
    conn.commit()


def save_chunks_to_db(chunks, vectors, filename, strategy):
    """
    Save chunks + embeddings into PostgreSQL.
    """
    if not vectors:
        print(" No embeddings to save.")
        return

    conn = get_db_connection()
    ensure_table_exists(conn)

    insert_sql = """
    INSERT INTO document_chunks (chunk_text, embedding, filename, strategy_split)
    VALUES (%s, %s, %s, %s);
    """

    with conn.cursor() as cur:
        for chunk, vec in zip(chunks, vectors):
            cur.execute(
                insert_sql,
                (chunk, Json(vec), os.path.basename(filename), strategy)
            )

    conn.commit()
    conn.close()
    print(f"Saved {len(vectors)} rows into PostgreSQL.")


# ---------- 5. Main script ----------

def main():
    """
    1. Parse CLI arguments (file + strategy).
    2. Load text.
    3. Split into chunks.
    4. Create embeddings with Gemini.
    5. Save into PostgreSQL.
    """

    parser = argparse.ArgumentParser(description="Index a document into vectors.")

    # File argument – default to prompt.pdf in BASE_DIR
    default_file = os.path.join(BASE_DIR, "prompt.pdf")

    parser.add_argument(
        "--file",
        "-f",
        required=False,
        default=default_file,
        help="Path to input .pdf or .docx file"
    )

    parser.add_argument(
        "--strategy",
        "-s",
        choices=["fixed", "sentence", "paragraph"],
        default="sentence",
        help="Text splitting strategy"
    )

    args = parser.parse_args()

    print("📄 Received file:", args.file)
    print("Split strategy:", args.strategy)

    # 1) Load text
    text = load_text(args.file)
    print(f"Loaded text with {len(text)} characters")
    print("—— Text preview (first 500 chars) ——")
    print(text[:500])
    print("\n—— End of preview ——")

    # 2) Split into chunks
    chunks = split_text(text, args.strategy)
    print(f"\n🧩 Created {len(chunks)} chunks using strategy '{args.strategy}'")

    # Show first 2 chunks
    for i, ch in enumerate(chunks[:2], start=1):
        print(f"\n—— Chunk #{i} ——")
        print(ch[:400])
        print("—— End of chunk ——")

    # 3) Create embeddings with Gemini
    print("\n Creating embeddings with   Gemini...")
    model_name = init_gemini()
    vectors = create_embeddings(chunks, model_name)

    # 4) Save into PostgreSQL
    print("\n Saving to PostgreSQL...")
    save_chunks_to_db(chunks, vectors, args.file, args.strategy)

    print(f"\n Finished! Created and saved {len(vectors)} embeddings.")
    if vectors:
        print("Example – first 5 numbers of the first embedding:")
        print(vectors[0][:5])


if __name__ == "__main__":
    main()
