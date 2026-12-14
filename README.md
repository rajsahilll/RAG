# Study Assistant (RAG)

Ask questions about your own notes and see which passages the answer came from.

## Run it
1. Install Python 3.10 or newer.
2. `pip install -r requirements.txt`
3. Get a free API key from Google AI Studio.
4. Copy `.env.example` to `.env` and paste your key.
5. `streamlit run app.py`

The first run downloads the embedding model.

## How it works
1. Text is pulled from each PDF or TXT file.
2. It is split into 150-word chunks with a 30-word overlap.
3. `all-MiniLM-L6-v2` turns each chunk into a vector.
4. The 4 chunks closest to your question (cosine similarity) are selected.
5. Gemini answers using only those chunks and cites them.

## Limitations
- Scanned or image-only PDFs are not read.
- Diagrams and complex tables are lost.
- Each question is answered on its own, with no chat memory.
- A wrong retrieval gives a weak answer, so check the passages.

## Interview questions to prepare
- Why chunk, and why overlap?
- What is an embedding? What is cosine similarity?
- Why no vector database? (Small data fits in memory.)
