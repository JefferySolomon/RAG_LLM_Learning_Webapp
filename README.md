# GyanSync — Local Multimodal RAG & AI Learning Assistant

A privacy-focused web application built with **Python**, **Streamlit**, **LangChain**, and **Ollama** that turns your documents, audio lectures, and images into an interactive knowledge base. It runs 100% locally on your machine with multi-format OCR/transcription, source-filtered semantic search, and automated multiple-choice quiz generation.

---

## Key Features

* **Multi-Format Ingestion:** Supports batch uploading of `.pdf`, `.docx`, `.mp3`, `.jpg`, `.jpeg`, and `.png` files simultaneously.
* **Dual-Mode Image OCR:** Lets you choose per image between **Tesseract OCR** (for fast printed/typed text extraction) and **Qwen 2.5 VL (`qwen2.5vl:3b`)** via Ollama (for transcribing handwritten notes).
* **Local Audio Transcription:** Automatically transcribes `.mp3` voice notes and lectures into searchable text using **OpenAI Whisper (`tiny`)**.
* **Source-Filtered Vector Search:** Splits content into chunks, embeds them with Hugging Face `all-mpnet-base-v2`, and stores them in **ChromaDB**—allowing you to filter which files to search from the sidebar using Max Marginal Relevance (MMR).
* **Context-Grounded Q&A:** Answers questions using **Llama 3.2** strictly from retrieved document excerpts while citing source filenames.
* **One-Command Quiz Generator:** Generates 4-option multiple-choice quizzes on any topic from your files using the command format `quiz, <count>, <topic>`.
* **Custom Glassmorphism UI:** Styled with a dark translucent theme, neon accents, and custom background image support.

---

## AI Tools, Models & Libraries

* **LLM & Vision Runtime:** [Ollama](https://ollama.com) (`llama3.2` for Q&A and quiz generation, `qwen2.5vl:3b` for handwriting OCR)
* **Speech-to-Text:** OpenAI Whisper (`tiny`)
* **Embeddings & Vector Store:** Hugging Face `sentence-transformers/all-mpnet-base-v2` + ChromaDB
* **Orchestration & Loaders:** LangChain (`langchain-community`, `langchain-core`, `langchain-text-splitters`, `langchain-ollama`), `pypdf`, `docx2txt`, `pytesseract`, `Pillow`
* **Frontend:** Streamlit

---

## 📁 Project Structure

```text
GyanSync/
├── bg.jpg                # Custom background image for the glassmorphism UI theme
├── app.py                # Main Streamlit app: file ingestion, OCR/ASR, vector search, and UI
├── requirements.txt      # Python dependencies
├── .gitignore            # Excludes virtual environments, cache, and local model weights
└── README.md             # Project documentation
```

---

## How to Run Locally

### 1. Install System Prerequisites
* **Ollama:** Install from [ollama.com](https://ollama.com) and pull the required local models:
  ```bash
  ollama pull llama3.2
  ollama pull qwen2.5vl:3b
  ```
* **Tesseract OCR:** Install Tesseract on your system (Windows default path expected: `C:\Program Files\Tesseract-OCR\tesseract.exe`).
* **FFmpeg:** Required by Whisper for processing `.mp3` audio files (`winget install Gyan.FFmpeg` / `brew install ffmpeg` / `sudo apt install ffmpeg`).

### 2. Clone the repository
```bash
git clone https://github.com
cd GyanSync
```

### 3. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the application
Ensure `bg.jpg` is in the project root folder and Ollama is running, then launch:
```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## Usage Commands

* **Standard Q&A:** Type any question (e.g., `"Summarize the key concepts from the uploaded PDF"`) and click **Response**.
* **Generate a Quiz:** Use `quiz, <number>, <topic>` (e.g., `"quiz, 5, olympics"`) and click **Response**.

> **Note:** All document processing, transcription, embeddings, and LLM inference happen locally on your hardware—no files or queries are sent to external cloud APIs.
