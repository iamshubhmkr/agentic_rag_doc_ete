import streamlit as st
import os
from src.components.data_ingestion import DataIngestion
from src.components.vector_store import HybridVectorStore
from src.components.rag_graph import AgenticRAG

st.set_page_config(page_title="Agentic RAG System", layout="wide")
st.title("🤖 Advanced Agentic RAG (Fixed & Ready)")

# Sidebar for Setup
with st.sidebar:
    st.header("Data Sources")
    
    # File Uploader
    uploaded_files = st.file_uploader("Upload PDF/Text", type=["pdf", "txt"], accept_multiple_files=True)
    if uploaded_files:
        if not os.path.exists("data"):
            os.makedirs("data")
        for file in uploaded_files:
            with open(os.path.join("data", file.name), "wb") as f:
                f.write(file.getbuffer())
        st.success(f"Saved {len(uploaded_files)} files to data/")

    # URL Input
    url_input = st.text_area("Enter URLs (one per line)")
    urls = url_input.split("\n") if url_input else []
    
    # Build Button
    if st.button("Build Knowledge Base"):
        with st.spinner("Ingesting & Indexing..."):
            try:
                # 1. Ingest
                ingestion = DataIngestion()
                chunks = ingestion.initiate(urls=urls)
                
                # 2. Vector Store (Hybrid)
                store = HybridVectorStore()
                st.session_state.retriever = store.create_pipeline(chunks)
                
                st.success("Knowledge Base Built Successfully!")
            except Exception as e:
                st.error(f"Error building knowledge base: {e}")

# Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your docs..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if "retriever" in st.session_state:
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            try:
                # Initialize Agent
                agent = AgenticRAG(st.session_state.retriever).build()
                inputs = {"question": prompt, "search_count": 0}
                
                # Run Agent Stream
                with st.status("Agent Reasoning...", expanded=True) as status:
                    for output in agent.stream(inputs):
                        for key in output:
                            status.write(f"Executed Step: {key}")
                    
                    final_ans = output["generate"]["generation"]
                    status.update(label="Complete!", state="complete", expanded=False)
                
                message_placeholder.markdown(final_ans)
                st.session_state.messages.append({"role": "assistant", "content": final_ans})
            except Exception as e:
                st.error(f"Error during generation: {str(e)}")
    else:
        st.error("⚠️ Please upload documents and click 'Build Knowledge Base' first!")