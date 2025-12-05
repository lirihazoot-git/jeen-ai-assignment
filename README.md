# Jeen AI Home Assignment – Document Indexing with Gemini + PostgreSQL

This project indexes a document into textual chunks, creates embeddings using the Google Gemini API, and saves the chunks + vectors into a PostgreSQL database.

## What this script does
1. Loads text from a PDF or DOCX file.
2. Splits the text into chunks using one of the strategies:
   - `fixed`
   - `sentence`
   - `paragraph`
3. Creates an embedding for each chunk using Gemini .
4. Stores results in PostgreSQL with the following columns:
   - `id` (unique identifier)
   - `chunk_text`
   - `embedding`
   - `filename`
   - `strategy_split`
   - `at_created` (optional)

## Project structure
- `index_documents.py` – main script
- `prompt.pdf` – sample input from the assignment
- `.env` – API keys and DB connection (not committed)
- `README.md`

## Requirements
- Python 3.10+
- PostgreSQL (local)
- Python packages:
  - PyPDF2
  - python-docx
  - python-dotenv
  - google-generativeai
  - psycopg2-binary (or sqlalchemy, depending on your implementation)

## Installation
```bash
pip install -r requirements.txt
