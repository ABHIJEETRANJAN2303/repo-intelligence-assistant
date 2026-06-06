# Repository Intelligence Assistant

A lightweight Retrieval-Augmented Generation (RAG) system that indexes C++ repositories and answers natural-language questions about the codebase.

## Features

* Indexes local C++ repositories
* Generates embeddings for source code
* Stores embeddings in Chroma Vector Database
* Performs semantic retrieval
* Uses a local LLM through Ollama
* Answers architecture and code-level questions

## Example Questions

* Explain the architecture of this repository
* Explain the TcpServer class
* Which files handle networking?
* How does command dispatching work?
* Summarize the event loop

## Tech Stack

* Python
* LangChain
* Chroma
* Ollama
* llama3.2
* nomic-embed-text

## Project Structure

```text
repo-intelligence-assistant/

├── src/
│   ├── config.py
│   ├── ingest.py
│   └── query.py
│
├── data/
├── chroma_db/
├── requirements.txt
└── README.md
```

## Workflow

### Index Repository

```bash
python src/ingest.py
```

### Ask Questions

```bash
python src/query.py
```

## Architecture

Repository Files
→ Chunking
→ Embeddings
→ Chroma Vector DB
→ Similarity Search
→ Retrieved Context
→ Llama 3.2
→ Answer
