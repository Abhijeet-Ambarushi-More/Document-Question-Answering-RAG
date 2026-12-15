# Document Question Answering System using RAG

A Streamlit application that lets a user upload a text-based PDF, retrieves relevant passages with sentence embeddings and FAISS, and generates a context-grounded answer using a locally running Ollama model.

> **Portfolio note:** This repository is an adapted and maintained version of an instructor-provided classroom project. It is presented as a learning and portfolio project, not as wholly original work. See [Credits](#credits).

## Features

- Upload a PDF through a Streamlit interface.
- Extract text from PDF pages.
- Split extracted text into overlapping chunks.
- Generate embeddings with Sentence Transformers (`all-MiniLM-L6-v2` by default).
- Index and retrieve relevant chunks using FAISS.
- Generate answers using a local LLM served by Ollama.
- Display retrieved context to make the answer-generation process easier to inspect.
- Cache the embedding model and retain the current document's FAISS index across Streamlit reruns.

## Technology stack

- Python
- Streamlit
- PyPDF2
- Sentence Transformers
- FAISS
- NumPy
- Requests
- Ollama

## Architecture

```text
PDF upload
   |
   v
Text extraction (PyPDF2)
   |
   v
Overlapping text chunks
   |
   v
Sentence embeddings (Sentence Transformers)
   |
   v
FAISS vector index

User question
   |
   v
Question embedding
   |
   v
Top-k relevant chunks
   |
   v
Context + question sent to Ollama
   |
   v
Generated answer shown in Streamlit
```

## Prerequisites

1. Python installed (Python 3.10–3.12 is a sensible starting point for compatibility with the ML dependencies; check package support for your OS/Python version).
2. Ollama installed and running locally: <https://ollama.com/>.
3. A model downloaded in Ollama. The default configured model is `llama3.2:1b`.

Pull the default model:

```bash
ollama pull llama3.2:1b
```

If you prefer another model, set the `OLLAMA_MODEL` environment variable to the exact model name available in your Ollama installation.

## Installation

Clone the repository and move into its directory:

```bash
git clone <your-repository-url>
cd <repository-folder>
```

Create and activate a virtual environment.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the application

Make sure Ollama is running and the selected model is available. Then start Streamlit:

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`) to open in your browser.

## Configuration

The application supports these optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence Transformers model used to embed text |
| `OLLAMA_MODEL` | `llama3.2:1b` | Model name available in Ollama |
| `OLLAMA_URL` | `http://localhost:11434/api/generate` | Ollama generation endpoint |

You can copy `.env.example` as a reference, but this application does not automatically load a `.env` file. Set environment variables in your terminal or configure a suitable environment-variable loader if you add one.

## Notes and limitations

- This version extracts selectable text. Scanned/image-only PDFs require an OCR step, which is not implemented here.
- Retrieval quality depends on the PDF text quality, chunk size, embedding model, and selected LLM.
- The application sends retrieved document text to the local Ollama service. The model runs locally when Ollama is configured locally; do not expose the Ollama endpoint publicly without appropriate security controls.
- Large PDFs and models may require substantial RAM and disk space.
- The project has not yet been validated on every operating system or Python version. Please test it in your own environment before relying on it.

## Credits

This project was developed as part of Python Automation and Machine Learning classroom training at Marvellous Infosystems. The initial classroom project materials and instructional guidance were provided by **Piyush Manohar Khairnar**. This repository contains subsequent cleanup, adaptation, documentation, and maintenance for a personal learning portfolio.

## Maintainer

Abhijeet More
