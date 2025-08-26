import os
import tempfile
import traceback
from typing import Dict, Any, List, Optional, Tuple

import streamlit as st
import networkx as nx
from dotenv import load_dotenv

# ---- LangChain / LangGraph (current package layout) ----
# Removed: from langchain_huggingface.llms import HuggingFaceEndpoint
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate

from langgraph.graph import END, StateGraph

# NEW: Hugging Face Inference client
from huggingface_hub import InferenceClient


# =========================
# Debug helper
# =========================
DEBUG = os.getenv("DEBUG_GRAPH_RAG", "1") == "1"

def dprint(msg: str):
    if DEBUG:
        print(f"[GraphRAG DEBUG] {msg}", flush=True)


# =========================
# Environment / Config
# =========================
load_dotenv()
HUGGINGFACEHUB_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN")
HF_MODEL_ID = os.getenv("HF_MODEL_ID", "HuggingFaceH4/zephyr-7b-beta")  # chat-capable default
HF_ENDPOINT_URL = os.getenv("HF_ENDPOINT_URL")  # set this if you have a dedicated endpoint

# Safety check
if not HUGGINGFACEHUB_API_TOKEN:
    st.warning("HUGGINGFACEHUB_API_TOKEN (or HF_TOKEN) not found in environment. "
               "Set it in your .env for Hugging Face Inference API to work.")
    dprint("HUGGINGFACEHUB_API_TOKEN: MISSING")
else:
    tail = HUGGINGFACEHUB_API_TOKEN[-6:] if len(HUGGINGFACEHUB_API_TOKEN) >= 6 else "******"
    dprint(f"Hugging Face token present (len={len(HUGGINGFACEHUB_API_TOKEN)}; masked tail=***{tail})")


# =========================
# Core Graph RAG Engine
# =========================
class DynamicGraphRAG:
    def __init__(self):
        dprint("Initializing DynamicGraphRAG...")
        self.graph = nx.Graph()
        dprint("NetworkX Graph created.")
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        dprint("HuggingFaceEmbeddings initialized: sentence-transformers/all-MiniLM-L6-v2")
        self.vector_store: Optional[FAISS] = None
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=200)
        dprint("Text splitter configured: chunk_size=5000, chunk_overlap=200")

        # Create HF Inference client: prefer dedicated endpoint if provided, else use repo id.
        if HF_ENDPOINT_URL:
            self.hf = InferenceClient(endpoint_url=HF_ENDPOINT_URL, token=HUGGINGFACEHUB_API_TOKEN)
            dprint(f"InferenceClient initialized with endpoint_url={HF_ENDPOINT_URL}")
        else:
            # Basic sanity: repo id must NOT contain ':' etc.
            if ":" in HF_MODEL_ID:
                raise ValueError(f"Invalid HF model id: {HF_MODEL_ID!r} (':' not allowed). "
                                 "Use HF_ENDPOINT_URL for dedicated endpoints.")
            self.hf = InferenceClient(model=HF_MODEL_ID, token=HUGGINGFACEHUB_API_TOKEN)
            dprint(f"InferenceClient initialized with model={HF_MODEL_ID}")

        # Generation params
        self.temperature = 0.2
        self.max_new_tokens = 512  # for text_generation
        self.max_tokens = 512      # for chat_completion

    # --------- Ingestion ---------
    def process_document(self, file_path: str) -> None:
        """Process uploaded document(s) and update the KG + vector store."""
        dprint(f"process_document: start file_path={file_path}")
        try:
            loader = TextLoader(file_path, autodetect_encoding=True)
            documents = loader.load()
            dprint(f"Loaded documents: count={len(documents)}")
            if len(documents) > 0:
                preview = documents[0].page_content[:120].replace("\n", " ")
                dprint(f"First doc preview (120 chars): {preview!r}")

            chunks = self.text_splitter.split_documents(documents)
            dprint(f"Split into chunks: count={len(chunks)}")

            if self.vector_store is None:
                dprint("Creating FAISS index from documents...")
                self.vector_store = FAISS.from_documents(chunks, self.embeddings)
                dprint("FAISS index created.")
            else:
                dprint("Adding documents to existing FAISS index...")
                self.vector_store.add_documents(chunks)
                dprint("Added documents to FAISS index.")

            # Lightweight IE pass (LLM prompts) to populate entities/relations
            for idx, doc in enumerate(chunks):
                snippet = (doc.page_content[:100] + "...") if len(doc.page_content) > 100 else doc.page_content
                dprint(f"IE pass chunk {idx+1}/{len(chunks)}: snippet={snippet!r}")
                entities = self._extract_entities(doc.page_content)
                dprint(f"Extracted entities ({len(entities)}): {entities}")
                relations = self._extract_relations(doc.page_content)
                dprint(f"Extracted relations ({len(relations)}): {relations}")
                self._update_graph(entities, relations)
                dprint(f"Graph stats after update: nodes={self.graph.number_of_nodes()}, edges={self.graph.number_of_edges()}")

        except Exception as e:
            dprint(f"process_document: ERROR {e}")
            traceback.print_exc()

    # --------- IE Helpers ---------
    def _extract_entities(self, text: str) -> List[str]:
        """Extract entities using LLM; returns a list of strings."""
        dprint(f"_extract_entities: input length={len(text)}")
        prompt = (
            "Extract key entities (proper nouns, concepts, organizations) from the text below. "
            "Return them as a comma-separated list. Keep it concise.\n\n"
            f"Text:\n{text}\n\nEntities:"
        )
        response = self._llm_text(prompt)
        dprint(f"_extract_entities: raw response length={len(response)}; preview={response[:120]!r}")
        entities = [e.strip() for e in response.split(",") if e.strip()]
        dprint(f"_extract_entities: parsed count={len(entities)}; entities={entities}")
        return entities

    def _extract_relations(self, text: str) -> List[Tuple[str, str, str]]:
        """Extract (entity1, relation, entity2) triples from text."""
        dprint(f"_extract_relations: input length={len(text)}")
        prompt = (
            "From the text below, extract relationships as tuples in the format "
            "(entity1, relation, entity2). One tuple per line. Keep entities concise.\n\n"
            f"Text:\n{text}\n\nRelationships:"
        )
        raw = self._llm_text(prompt)
        dprint(f"_extract_relations: raw response length={len(raw)}; preview={raw[:160]!r}")
        triples: List[Tuple[str, str, str]] = []
        for line in raw.splitlines():
            if "(" in line and ")" in line:
                inner = line.strip().strip("()")
                parts = [p.strip() for p in inner.split(",")]
                if len(parts) == 3 and all(parts):
                    triples.append((parts[0], parts[1], parts[2]))
        dprint(f"_extract_relations: parsed triples count={len(triples)}; triples={triples}")
        return triples

    def _update_graph(self, entities: List[str], relations: List[Tuple[str, str, str]]) -> None:
        dprint(f"_update_graph: entities={len(entities)}, relations={len(relations)}")
        for ent in entities:
            if ent:
                self.graph.add_node(ent)
        for src, rel, dst in relations:
            if src and dst:
                self.graph.add_edge(src, dst, relation=rel or "related_to")
        dprint(f"_update_graph: done. nodes={self.graph.number_of_nodes()}, edges={self.graph.number_of_edges()}")

    # --------- Querying ---------
    def query_graph(self, query: str, k_docs: int = 3, hops: int = 2) -> Dict[str, Any]:
        """Query both the vector store and a subgraph around query entities."""
        dprint(f"query_graph: query={query!r}, k_docs={k_docs}, hops={hops}")
        # Retrieve docs
        context = ""
        docs = []
        if self.vector_store is not None:
            try:
                docs = self.vector_store.similarity_search(query, k=k_docs)
                dprint(f"query_graph: similarity_search returned {len(docs)} docs")
                if docs:
                    prev = docs[0].page_content[:120].replace("\n", " ")
                    dprint(f"query_graph: first doc preview={prev!r}")
                context = "\n\n".join(d.page_content for d in docs)
                dprint(f"query_graph: aggregated context length={len(context)}")
            except Exception as e:
                dprint(f"query_graph: similarity_search ERROR {e}")
                traceback.print_exc()
        else:
            dprint("query_graph: vector_store is None (no documents ingested yet)")

        # Entities from the query
        q_entities = self._extract_entities(query)
        dprint(f"query_graph: query entities ({len(q_entities)}): {q_entities}")

        # Expand neighborhood
        subgraph = self._get_relevant_subgraph(q_entities, hops=hops)
        dprint(f"query_graph: subgraph nodes={subgraph.number_of_nodes()}, edges={subgraph.number_of_edges()}")

        return {"context": context, "subgraph": subgraph, "query_entities": q_entities, "docs": docs}

    def _get_relevant_subgraph(self, entities: List[str], hops: int = 2) -> nx.Graph:
        dprint(f"_get_relevant_subgraph: start with entities={entities}, hops={hops}")
        nodes = set(entities)
        frontier = set(entities)

        for h in range(hops):
            new_frontier = set()
            for n in frontier:
                if n in self.graph:
                    new_frontier.update(self.graph.neighbors(n))
            nodes.update(new_frontier)
            frontier = new_frontier
            dprint(f"_get_relevant_subgraph: hop {h+1}, new_frontier_size={len(new_frontier)}, total_nodes={len(nodes)}")

        sg = self.graph.subgraph(nodes).copy()
        dprint(f"_get_relevant_subgraph: result nodes={sg.number_of_nodes()}, edges={sg.number_of_edges()}")
        return sg

    # --------- LLM utility ---------
    def _llm_text(self, prompt: str) -> str:
        """
        Call Hugging Face Inference API safely; prefer chat (conversational), fallback to text-generation.
        """
        dprint(f"_llm_text: prompt length={len(prompt)}; trying chat_completion first")
        # Try chat/completion (conversational providers)
        try:
            resp = self.hf.chat_completion(
                messages=[
                    {"role": "system", "content": "You are a concise information extraction assistant."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            # Extract content robustly (object or dict)
            choice = resp.choices[0]
            msg = getattr(choice, "message", None)
            if isinstance(msg, dict):
                text = (msg.get("content") or "").strip()
            else:
                text = (getattr(msg, "content", "") or "").strip()
            dprint(f"_llm_text(chat): response length={len(text)}; preview={text[:160]!r}")
            return text
        except Exception as e:
            dprint(f"_llm_text(chat) ERROR: {e}; falling back to text_generation")

        # Fallback: text_generation
        try:
            text = self.hf.text_generation(
                prompt,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                return_full_text=False,
            )
            text = (text or "").strip()
            dprint(f"_llm_text(gen): response length={len(text)}; preview={text[:160]!r}")
            return text
        except Exception as e2:
            dprint(f"_llm_text(gen) ERROR: {e2}")
            traceback.print_exc()
            return ""


# =========================
# LangGraph Workflow
# =========================
class GraphRAGState(dict):
    """Typed-ish state for LangGraph."""
    input: str
    chat_history: List[HumanMessage | AIMessage]
    output: str


def create_graph_rag_workflow() -> Tuple[Any, DynamicGraphRAG]:
    dprint("create_graph_rag_workflow: building workflow...")
    graph_rag = DynamicGraphRAG()

    # Simple answer synthesis prompt
    answer_prompt = ChatPromptTemplate.from_template(
        "You are a helpful assistant that answers using the provided context and graph entities.\n"
        "Question:\n{question}\n\n"
        "Context (top docs):\n{context}\n\n"
        "Entities in focus: {entities}\n\n"
        "If context is empty, say you have limited context and answer cautiously."
    )
    dprint("create_graph_rag_workflow: prompt template compiled.")

    def process_input(state: GraphRAGState) -> GraphRAGState:
        dprint(f"process_input node: state keys={list(state.keys())}")
        return state

    def retrieve_and_answer(state: GraphRAGState) -> GraphRAGState:
        q = state["input"]
        dprint(f"retrieve_and_answer node: input={q!r}")
        bundle = graph_rag.query_graph(q)
        rendered = answer_prompt.format(
            question=q,
            context=bundle.get("context", ""),
            entities=", ".join(bundle.get("query_entities", [])[:10]) or "N/A",
        )
        dprint(f"retrieve_and_answer: rendered prompt length={len(rendered)}")
        answer = graph_rag._llm_text(rendered)
        state["output"] = answer or "I couldn't generate an answer from the current context."
        dprint(f"retrieve_and_answer: output length={len(state['output'])}")
        return state

    workflow = StateGraph(GraphRAGState)
    workflow.add_node("process_input", process_input)
    workflow.add_node("retrieve_and_answer", retrieve_and_answer)

    workflow.set_entry_point("process_input")
    workflow.add_edge("process_input", "retrieve_and_answer")
    workflow.add_edge("retrieve_and_answer", END)

    dprint("create_graph_rag_workflow: workflow compiled.")
    return workflow.compile(), graph_rag


# =========================
# App Facade
# =========================
class GraphRAGApplication:
    def __init__(self):
        dprint("GraphRAGApplication: initializing...")
        self.workflow, self.graph_rag = create_graph_rag_workflow()
        self.chat_history: List[HumanMessage | AIMessage] = []
        dprint("GraphRAGApplication: initialized.")

    def upload_document(self, file_path: str) -> str:
        dprint(f"upload_document: {file_path}")
        try:
            self.graph_rag.process_document(file_path)
            msg = f"Successfully processed {os.path.basename(file_path)}"
            dprint(f"upload_document: {msg}")
            return msg
        except Exception as e:
            dprint(f"upload_document ERROR: {e}")
            traceback.print_exc()
            return f"Error processing file: {e}"

    def query(self, question: str) -> str:
        dprint(f"query: question={question!r}")
        try:
            result = self.workflow.invoke(
                {"input": question, "chat_history": self.chat_history}
            )
            # Update chat history
            self.chat_history.append(HumanMessage(content=question))
            self.chat_history.append(AIMessage(content=result.get("output", "")))
            ans = result.get("output", "")
            dprint(f"query: answer length={len(ans)}; preview={ans[:160]!r}")
            return ans
        except Exception as e:
            dprint(f"query ERROR: {e}")
            traceback.print_exc()
            return f"Error processing query: {e}"


# =========================
# Streamlit UI
# =========================
def main():
    dprint("Streamlit main(): start")
    st.set_page_config(page_title="GraphRAG (HF Inference API + LangGraph)", layout="wide")
    st.title("GraphRAG with HF Inference API and LangGraph")
    st.markdown("Upload text files and query them using a lightweight knowledge graph.")

    # Session state
    if "graph_rag_app" not in st.session_state:
        dprint("Session: creating GraphRAGApplication instance")
        st.session_state.graph_rag_app = GraphRAGApplication()
        st.session_state.processed_files: List[str] = []
        st.session_state.chat_pairs: List[Tuple[str, str]] = []
    else:
        dprint("Session: GraphRAGApplication already exists")

    app: GraphRAGApplication = st.session_state.graph_rag_app

    # Sidebar: upload
    with st.sidebar:
        st.header("Upload Documents")
        uploaded_files = st.file_uploader(
            "Upload .txt files", type=["txt"], accept_multiple_files=True
        )
        if st.button("Process Files"):
            dprint(f"UI: Process Files clicked; uploaded_files_count={len(uploaded_files) if uploaded_files else 0}")
            if uploaded_files:
                progress = st.progress(0)
                status = st.empty()
                for i, f in enumerate(uploaded_files, 1):
                    dprint(f"Processing file {i}/{len(uploaded_files)}: {f.name}")
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as tmp:
                        tmp.write(f.getvalue())
                        tmp_path = tmp.name
                    msg = app.upload_document(tmp_path)
                    status.write(f"Processing {f.name}: {msg}")
                    progress.progress(i / len(uploaded_files))
                    if "Successfully processed" in msg:
                        st.session_state.processed_files.append(f.name)
                    try:
                        os.unlink(tmp_path)
                        dprint(f"Temp file removed: {tmp_path}")
                    except Exception as e:
                        dprint(f"Temp file cleanup ERROR: {e}")
                        traceback.print_exc()
                status.write("Done.")
                st.success(f"Processed {len(uploaded_files)} file(s).")
            else:
                st.warning("Please upload at least one file.")

    # Main: query area
    col1, col2 = st.columns([3, 1])

    with col1:
        st.header("Ask a question")
        user_q = st.text_input("Your question")
        if st.button("Submit"):
            dprint(f"UI: Submit clicked; user_q_present={bool(user_q.strip())}, files_processed={len(st.session_state.processed_files)}")
            if not user_q.strip():
                st.warning("Please enter a question.")
            elif not st.session_state.processed_files:
                st.warning("Upload and process at least one document first.")
            else:
                with st.spinner("Thinking..."):
                    ans = app.query(user_q.strip())
                    st.session_state.chat_pairs.append((user_q.strip(), ans))

        if st.session_state.chat_pairs:
            st.subheader("Conversation")
            for i, (q, a) in enumerate(st.session_state.chat_pairs, 1):
                with st.expander(f"Q&A {i}"):
                    st.markdown(f"**Q:** {q}")
                    st.markdown(f"**A:** {a}")

    with col2:
        st.header("Status")
        st.subheader("Processed Files")
        if st.session_state.processed_files:
            for name in st.session_state.processed_files:
                st.text(f"✓ {name}")
        else:
            st.text("No files yet.")

        st.subheader("Knowledge Graph")
        g = app.graph_rag.graph
        st.text(f"Nodes: {g.number_of_nodes()}")
        st.text(f"Edges: {g.number_of_edges()}")
        dprint(f"UI Status: graph nodes={g.number_of_nodes()}, edges={g.number_of_edges()}")

        if g.number_of_nodes() > 0:
            st.subheader("Sample Entities")
            for n in list(g.nodes())[:10]:
                st.text(f"• {n}")

    dprint("Streamlit main(): end")


if __name__ == "__main__":
    main()
