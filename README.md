# ⚗️ ChemCopilot — AI Chemical Process Engineering Assistant

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-Inference-F55036?style=for-the-badge)
![NVIDIA NIM](https://img.shields.io/badge/NVIDIA_NIM-LLaMA_3.3_70B-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-0467DF?style=for-the-badge&logo=meta&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.2-1C3C3C?style=for-the-badge)
[![🤗 Live Demo](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo-FFD21E?style=for-the-badge)](https://huggingface.co/spaces/Chandrakant2121/ChemCopilot)

> **ChemCopilot** is a RAG-powered AI assistant for chemical process engineering. It retrieves 
> context from your textbooks (PDFs), augments queries with domain knowledge, and delivers 
> structured engineering solutions with LaTeX equations, unit tracking, and citation references.

## 🌐 Live Demo

🚀 **Try it now:** [https://huggingface.co/spaces/Chandrakant2121/ChemCopilot](https://huggingface.co/spaces/Chandrakant2121/ChemCopilot)

![ChemCopilot Screenshot](screenshot.jpeg)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📚 **RAG Pipeline** | Ingest ChemE textbooks as PDFs → chunk → embed → FAISS vector search |
| 🧮 **Built-in Calculators** | 3 interactive UI calculators: Fluidization (`Umf`, `Ut`), Heat Exchangers (`LMTD`, area), Reactor Design (`CSTR`/`PFR`), plus a `mass_balance.py` helper module |
| 💬 **Multi-turn Chat** | Persistent conversation history with context-aware follow-ups |
| 📐 **LaTeX Rendering** | Automatic rendering of equations in responses via `st.markdown()` |
| 🔍 **Topic Filtering** | Filter RAG retrieval by fluidization, heat transfer, reactor design, etc. |
| 📊 **Plotly Visualizations** | Interactive velocity comparison charts for fluidization calculations |
| 🏷️ **Source Citations** | Every response shows which textbook excerpts were used |
| 🌙 **Dark Engineering UI** | Clean, professional dark theme with custom CSS |

---

## 🚀 Setup Instructions

### Prerequisites
- Python 3.10+ (Docker uses Python 3.12)
- A [Groq API key](https://console.groq.com/) (primary, dynamic model resolution) **or** an [NVIDIA NIM API key](https://build.nvidia.com/) (fallback)

### 1. Clone the repository

```bash
git clone https://github.com/chandrakant1212/ChemCopilot.git
cd ChemCopilot
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY (recommended) or NVIDIA_NIM_API_KEY
```

### 4. Add your textbooks

Place your Chemical Engineering PDF textbooks in the `sample_docs/` folder. Recommended:
- Kunii & Levenspiel — *Fluidization Engineering*
- Fogler — *Elements of Chemical Reaction Engineering*
- Perry's Chemical Engineers' Handbook
- Coulson & Richardson — *Chemical Engineering* series

### 5. Build the knowledge base (one-time)

```bash
python -m ingest.build_index
```

This will:
1. Extract text from PDFs in `sample_docs/` (default: 5 core books; use `--all` for all PDFs or `--pdf <name>` for one)
2. Chunk text into `chunk_size=1200` character segments (`overlap=200`) with topic tagging
3. Embed chunks using `sentence-transformers/all-MiniLM-L6-v2` (~90 MB download on first run, 384-dim, CPU)
4. Incrementally merge batches and save checkpoints every 10 batches to `knowledge_base/`

The committed Git LFS knowledge base contains **54,514 vector chunks** (`IndexFlatL2`, 384-dim) indexed across **11 chemical engineering textbooks** (~83.7 MB `index.faiss` + ~48.5 MB `index.pkl` ≈ 132 MB total).

### 6. Run the application

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## 📝 Usage Examples

### Example 1: Fluidization Calculation
```
Calculate the minimum fluidization velocity for 300µm sand particles
(ρ_p = 2650 kg/m³) in air at 400°C (ρ_g = 0.524 kg/m³, µ = 3.3e-5 Pa·s)
```

### Example 2: Heat Exchanger Sizing
```
Size a counter-current shell-and-tube heat exchanger:
- Hot oil: 180°C → 120°C
- Cooling water: 30°C → 70°C  
- Q = 500 kW, U = 350 W/m²·K
```

### Example 3: Reactor Design
```
Calculate the CSTR volume required for 90% conversion of a second-order reaction.
k = 0.05 m³/(mol·s), F_A0 = 2 mol/s, C_A0 = 2 mol/m³
```

---

## 🏗️ Project Structure

```
chemcopilot/
├── app.py                          # Main Streamlit application
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── ingest/
│   ├── __init__.py
│   ├── pdf_extractor.py            # PDF text extraction
│   ├── chunker.py                  # Smart text chunking with topic detection
│   └── build_index.py              # FAISS index builder (run once)
├── rag/
│   ├── __init__.py
│   ├── retriever.py                # Vector search logic (MMR + topic filter)
│   └── pipeline.py                 # Full RAG + LLM pipeline (NVIDIA NIM)
├── calculations/
│   ├── __init__.py
│   ├── fluidization.py             # Umf, Ut, bubble velocity, bed regime
│   ├── heat_exchanger.py           # LMTD, NTU, area sizing
│   ├── reactor_design.py           # CSTR, PFR volume sizing
│   └── mass_balance.py             # General mass/energy balance helpers
├── knowledge_base/
│   └── .gitkeep                    # FAISS index saved here after ingest
└── sample_docs/
    └── .gitkeep                    # Place PDF textbooks here
```

---

## 🧠 Tech Stack

| Component | Technology |
|-----------|-----------|
| **LLM** | Groq API (primary, dynamic model selection including `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`) with NVIDIA NIM fallback (`meta/llama-3.3-70b-instruct`) via `openai` SDK |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, CPU) |
| **Vector Store** | FAISS (`IndexFlatL2`, 54,514 chunks, ~132 MB across `index.faiss` + `index.pkl`) |
| **Retrieval & Chunking** | LangChain (`RecursiveCharacterTextSplitter`, `HuggingFaceEmbeddings`, `FAISS` MMR search `fetch_k=20, k=6`) |
| **Frontend** | Streamlit 1.35 |
| **Visualization** | Plotly 5.22 |
| **PDF Parsing** | pypdf 4.2 |

---

---

## ⚠️ Important Notes

- The app works **without** a knowledge base — it will use general LLM knowledge and show a setup banner.
- Temperature is set to **0.2** for deterministic, precise engineering answers.
- Chat history is capped at the **last 6 messages** to stay within context limits.
- All calculation functions return **dicts** for easy display as `st.metric()` cards.
- The `.env` file is in `.gitignore` — **never commit your API keys**.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
