# GraphRAG (HF Inference API + LangGraph) — README

A lightweight Graph-RAG demo that lets you upload plain-text files, builds a FAISS vector index, extracts entities/relations with an LLM to form a knowledge graph (NetworkX), and answers questions by combining vector retrieval with a graph-aware prompt—wrapped in a simple Streamlit UI.

---

## Features

- 📄 **Document ingestion**: `.txt` files → chunked → embedded with `sentence-transformers/all-MiniLM-L6-v2`
- 🔎 **Vector search**: FAISS similarity search for top-K context
- 🧠 **Graph building**: LLM-extracted entities & (entity, relation, entity) triples stored in NetworkX
- 🗺️ **Graph-aware QA**: detects entities in your question, expands a small subgraph, and blends it into the prompt
- 🧵 **LangGraph workflow**: tiny state machine for retrieval → synthesis
- 🖥️ **Streamlit UI**: upload files, ask questions, view conversation & graph stats
- 🧰 **HF InferenceClient**: supports either a public model repo ID or a private dedicated endpoint

---

## Architecture at a Glance

```
[.txt files] -> TextLoader -> RecursiveCharacterTextSplitter -> FAISS (embeddings)
                                 |                                         |
                                 v                                         v
                       _extract_entities/_extract_relations --> NetworkX Graph

Query -> Similarity Search (K docs) + Query Entities -> Subgraph (hops) -> Prompt -> LLM -> Answer
```

- **Core engine**: `DynamicGraphRAG`
- **Workflow**: `create_graph_rag_workflow()` (LangGraph state machine)
- **App façade**: `GraphRAGApplication`
- **UI**: `main()` (Streamlit)

---

## Requirements

- Python 3.10+
- Hugging Face Inference API access token

### Python packages (key)
- `streamlit`
- `networkx`
- `python-dotenv`
- `langchain-huggingface`
- `langchain-community`
- `langchain-text-splitters`
- `langchain-core`
- `faiss-cpu` (or `faiss-gpu` if you know what you’re doing)
- `huggingface_hub`

> Tip: Use a fresh virtual environment.

---

## Installation

```bash
# 1) Create & activate a virtualenv
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2) Upgrade pip
python -m pip install --upgrade pip

# 3) Install dependencies
pip install streamlit networkx python-dotenv langchain-huggingface \
            langchain-community langchain-text-splitters langchain-core \
            faiss-cpu huggingface_hub
```

If your platform wheels for FAISS fail, try:
- macOS (Apple Silicon): `pip install faiss-cpu` (works on recent versions)
- Linux: ensure `glibc`/`libstdc++` are compatible; otherwise use conda

---

## Configuration

Create a `.env` file in the project root:

```ini
# Required
HUGGINGFACEHUB_API_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# Optional: choose one of the two options below

# Option A: Use a public model repo id (default shown)
HF_MODEL_ID=HuggingFaceH4/zephyr-7b-beta

# Option B: Use your dedicated Inference Endpoint instead of model id
# HF_ENDPOINT_URL=https://xxxx-xxxx.hf.space/proxy/openai
```

**Debug logging** (optional):

```ini
DEBUG_GRAPH_RAG=1
```

---

## Running the App

```bash
streamlit run app.py
```

Then open the local URL that Streamlit prints (usually http://localhost:8501).

---

## Using the App

1. **Upload documents**: In the sidebar, add one or more `.txt` files and click **Process Files**.
   - The app will:
     - Load & chunk (`chunk_size=5000`, `chunk_overlap=200`)
     - Build/update a FAISS index
     - Run a lightweight IE pass to populate the graph
2. **Ask a question**: In the main panel, type a query and hit **Submit**.
   - The app will:
     - Retrieve top-K similar chunks
     - Extract entities from your question and expand a small subgraph around them (default `hops=2`)
     - Build a prompt with **Context** + **Entities** and call the LLM
3. **Inspect results**:
   - Conversation history appears in collapsible panels
   - **Status** column shows processed files, graph node/edge counts, and sample entities

---

## Code Structure

- **Core engine** — `DynamicGraphRAG`
  - `process_document(path)`: loads → splits → embeds → indexes → extracts entities/relations → updates graph
  - `_extract_entities(text)`: LLM prompt → comma-separated entities
  - `_extract_relations(text)`: LLM prompt → lines of `(e1, rel, e2)`
  - `_update_graph(entities, relations)`: maintains NetworkX graph
  - `query_graph(query, k_docs=3, hops=2)`: vector retrieval + subgraph expansion
  - `_get_relevant_subgraph(entities, hops)`: BFS-like neighborhood
  - `_llm_text(prompt)`: tries `chat_completion`, falls back to `text_generation`
- **Workflow** — `create_graph_rag_workflow()`
  - LangGraph with nodes: `process_input` → `retrieve_and_answer` → `END`
  - Uses `ChatPromptTemplate` to synthesize answer from context & entities
- **App façade** — `GraphRAGApplication`
  - `upload_document`, `query`, and chat history handling
- **UI** — `main()`
  - Streamlit scaffolding, file uploads, progress, spinners, and status panes

---

## Environment Variables Summary

| Variable                    | Required | Description                                                                 |
|----------------------------|----------|-----------------------------------------------------------------------------|
| `HUGGINGFACEHUB_API_TOKEN` | ✅       | HF Inference API token (or `HF_TOKEN`)                                      |
| `HF_MODEL_ID`              | ❌       | Repo ID for a chat-capable model (default `HuggingFaceH4/zephyr-7b-beta`)   |
| `HF_ENDPOINT_URL`          | ❌       | Dedicated endpoint (use this **instead** of `HF_MODEL_ID` when provided)    |
| `DEBUG_GRAPH_RAG`          | ❌       | `1` to enable debug prints                                                  |

---

## Customization

- **Chunking**: change `chunk_size` and `chunk_overlap` in `DynamicGraphRAG.__init__`.
- **Embeddings**: set a different `model_name` for `HuggingFaceEmbeddings`.
- **Retrieval depth**: adjust `k_docs` (top-K) and `hops` (graph expansion) in `query_graph` or call sites.
- **Graph directionality**: swap `nx.Graph()` for `nx.DiGraph()` if you care about relation direction.
- **Prompting**: edit `answer_prompt` in `create_graph_rag_workflow()` and IE prompts in `_extract_entities/_extract_relations`.
- **Model**: change `HF_MODEL_ID` or point to your private `HF_ENDPOINT_URL`.

---

## Troubleshooting

- **“Token not found” warning in UI**  
  Ensure `.env` exists and contains a valid `HUGGINGFACEHUB_API_TOKEN`. Restart the app after changes.
- **FAISS installation errors**  
  Try `pip install faiss-cpu` (or use Conda). On some Linux distros you may need system libs updated.
- **Empty answers / poor extraction**  
  - Confirm docs were processed (see **Processed Files** and graph node counts).
  - Increase `k_docs` or reduce `temperature`.
  - Provide a more capable chat model via `HF_MODEL_ID`/endpoint.
- **Weird entities/relations**  
  LLM IE is heuristic. You can add post-filters or constraints to prompts, or validate outputs before graph insertion.
- **Log mismatch**  
  The debug string says `chunk_size=1000` but code uses `5000`. Update the log line for clarity.

---

## Security Notes

- Do not commit `.env` to source control.
- If using a private Inference Endpoint, keep the URL and token secret.
- Uploaded files are written to temp files during processing and then removed, but consider sanitizing inputs if you expose the app.

---

## Roadmap Ideas

- Persist FAISS + graph to disk and reload on startup
- Visualize the NetworkX graph in the UI
- Switch to `DiGraph` with directional relation semantics
- Batch IE prompts to reduce LLM calls on large corpora
- Add RAG evaluation (e.g., simple faithfulness/groundedness checks)
- Add support for PDFs (loader + text extraction) and other formats

---

## License

MIT (or your preferred license). Add a `LICENSE` file if you plan to publish.

---

## Acknowledgements

- Hugging Face Inference API & `huggingface_hub`
- LangChain / LangGraph ecosystem
- FAISS by Facebook/Meta AI
- Streamlit for the rapid UI

---

## Quickstart (TL;DR)

```bash
git clone <this-repo>
cd <this-repo>
python -m venv .venv && source .venv/bin/activate
pip install -U pip && pip install streamlit networkx python-dotenv \
  langchain-huggingface langchain-community langchain-text-splitters \
  langchain-core faiss-cpu huggingface_hub
echo "HUGGINGFACEHUB_API_TOKEN=hf_..." > .env
streamlit run app.py
# Upload .txt files in the sidebar, then ask questions.
```

# Preview
<img width="2550" height="1402" alt="image" src="https://github.com/user-attachments/assets/e67a53f5-9440-4a34-a892-97864ccc7bec" />
<img width="2516" height="1390" alt="image" src="https://github.com/user-attachments/assets/9b666996-6d46-4d86-895c-63d40bfe7e1e" />
<img width="2516" height="1408" alt="image" src="https://github.com/user-attachments/assets/b8fe5e20-f2ae-4398-9157-5758fbdf29e0" />







