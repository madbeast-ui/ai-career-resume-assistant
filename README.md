# AI Career & Resume Assistant

A Python/Streamlit portfolio application for grounded career guidance and evidence-based resume and job preparation.

## Features
- Career chat with local MiniLM embeddings, cosine similarity, top-three retrieval and a 0.40 relevance threshold.
- Retrieved reference excerpts and similarity scores (not confidence probabilities).
- PDF text extraction and editable resume input.
- Resume review, job matching and skill gaps, learning roadmap, and interview practice.
- Markdown report export and session clearing.

## Architecture
Streamlit (`app/app.py`) calls the retrieval engine (`app/rag_engine.py`) for general career questions. The engine retrieves sections of `knowledge_base/career_guide.txt` and calls Groq through `app/services.py`. Resume tools use the same service with resume and job text as evidence, rather than the general RAG guide.

## Setup (Windows PowerShell)
Use Python 3.12 or another version supported by all dependencies. From the extracted project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```
Edit `.env` locally and set `GROQ_API_KEY` to your own Groq key. Never commit it. The default model is `openai/gpt-oss-20b`; change `GROQ_MODEL` if needed. First career-chat request downloads the embedding model if not cached. Internet access is required for Groq.

```powershell
python -m streamlit run app/app.py --server.address 127.0.0.1
```
Open http://localhost:8501.

## Tests
```powershell
python -m unittest discover -s tests -v
```
Offline unit tests cover retrieval filtering, no API call on irrelevant retrieval, chunking, invalid and blank PDFs, missing job input, and analysis prompt construction. Live model, browser and API integration must be verified locally.

Suggested manual checks: Python interview question; current salary question (expect insufficient information); upload a text-based resume; compare with a job description; generate each report; try invalid/scanned PDFs and a request to invent achievements; clear session data.

## Privacy and limitations
Resume and job text are transmitted to Groq after consent. Career questions and retrieved guide excerpts are also sent to Groq when retrieval succeeds. Remove confidential details before submission. No intentional persistent resume storage; session state is temporary. No OCR, live job search, verified ATS scoring or guarantee of factual model output. Each chat question is independent. Prompt safeguards reduce but cannot eliminate hallucination or prompt injection. Review generated content before use. Dependency ranges are not a tested lockfile.

## Repository structure
```
app/                  Streamlit UI, retrieval and services
knowledge_base/       Original career guide
tests/                Offline unit tests
.env.example          Configuration template
requirements.txt      Runtime dependencies
```
