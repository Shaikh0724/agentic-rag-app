import streamlit as st
import os
import shutil
import hashlib  # Need this for content_hash
import trafilatura
from agno.agent import Agent
from agno.knowledge.embedder.openai import OpenAIEmbedder
from agno.knowledge.knowledge import Knowledge
from agno.models.openai import OpenAIChat
from agno.vectordb.lancedb import LanceDb, SearchType
from agno.knowledge.document import Document
from dotenv import load_dotenv

# 1. Load Environment Variables
load_dotenv()

# 2. Page Configuration
st.set_page_config(
    page_title="Agentic RAG Assistant",
    page_icon="🧠",
    layout="wide"
)

# Constants
DB_PATH = "tmp/lancedb"
api_key = os.getenv("OPENAI_API_KEY")

# 3. Initialize Session State
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'urls_processed' not in st.session_state:
    st.session_state.urls_processed = set()

# --- SIDEBAR ---
with st.sidebar:
    st.header("🔧 Configuration")

    if api_key:
        st.success("✅ API Key Loaded")
    else:
        st.error("❌ API Key Missing. Check .env file.")
        st.stop()

    st.divider()

    # Add Knowledge Section
    st.subheader("🌐 Knowledge Base")
    url_input = st.text_input("Enter URL:", placeholder="https://example.com/article")
    
    if st.button("➕ Add URL", type="primary"):
        if url_input:
            st.session_state.url_to_add = url_input
        else:
            st.warning("Please enter a valid URL.")

    # Reset Database Section
    if st.button("🗑️ Reset Database", type="secondary"):
        if os.path.exists(DB_PATH):
            shutil.rmtree(DB_PATH)
            st.session_state.chat_history = []
            st.session_state.urls_processed = set()
            st.success("Database cleared!")
            st.rerun()

    # Chat History Section
    st.divider()
    st.subheader("📜 Chat History")
    if st.session_state.chat_history:
        for chat in reversed(st.session_state.chat_history):
            with st.expander(f"Q: {chat['question'][:25]}..."):
                st.markdown(f"**Answer:**\n{chat['answer']}")
    else:
        st.caption("No history yet.")

# --- MAIN APP LOGIC ---
st.title("🧠 Agentic RAG Assistant")

# Initialize Resources
@st.cache_resource(show_spinner="Loading Knowledge Base...")
def load_knowledge_base():
    return Knowledge(
        vector_db=LanceDb(
            uri=DB_PATH,
            table_name="agentic_rag_docs",
            search_type=SearchType.vector,
            embedder=OpenAIEmbedder(api_key=api_key),
        ),
    )

@st.cache_resource(show_spinner="Initializing Agent...")
def load_agent(_kb):
    return Agent(
        model=OpenAIChat(id="gpt-4o", api_key=api_key),
        knowledge=_kb,
        search_knowledge=True,
        instructions=[
            "Always search the knowledge base first.",
            "If the answer is not in the knowledge base, state that you do not have that information.",
            "Provide clear and concise answers in Markdown.",
        ],
        markdown=True,
    )

try:
    knowledge_base = load_knowledge_base()
    agent = load_agent(knowledge_base)
except Exception as e:
    st.error(f"Error initializing app: {e}")
    st.stop()

# --- URL PROCESSING LOGIC (FIXED) ---
if 'url_to_add' in st.session_state:
    target_url = st.session_state.url_to_add
    if target_url not in st.session_state.urls_processed:
        try:
            with st.spinner(f"Extracting text from {target_url}..."):
                # 1. Fetch text using Trafilatura
                downloaded = trafilatura.fetch_url(target_url)
                if downloaded:
                    text_content = trafilatura.extract(downloaded)
                    
                    if text_content:
                        # 2. Calculate content hash for LanceDb
                        content_hash = hashlib.md5(text_content.encode("utf-8")).hexdigest()
                        
                        # 3. Create Document object (without content_hash parameter)
                        doc = Document(
                            content=text_content,
                            meta_data={"source": target_url}
                        )

                        # 4. Insert with content_hash as separate parameter
                        knowledge_base.vector_db.insert(
                            documents=[doc],
                            content_hash=content_hash
                        )

                        st.session_state.urls_processed.add(target_url)
                        st.toast(f"✅ Successfully indexed: {target_url}", icon="✅")
                    else:
                        st.error("Website found, but no text could be extracted.")
                else:
                    st.error("Could not fetch the website. Please check the URL.")
                    
        except Exception as e:
            st.error(f"Error adding URL: {e}")
            
    del st.session_state.url_to_add

# --- CHAT INTERFACE ---
user_query = st.chat_input("Ask a question about the content...")

if user_query:
    # Show User Message
    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate Assistant Response
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""
        
        with st.spinner("Thinking..."):
            try:
                for chunk in agent.run(user_query, stream=True):
                    # Check if chunk has content
                    if hasattr(chunk, 'content') and chunk.content:
                        full_response += chunk.content
                        response_placeholder.markdown(full_response + "▌")
                
                response_placeholder.markdown(full_response)
                
                # Save to History
                st.session_state.chat_history.append({
                    "question": user_query,
                    "answer": full_response
                })
                # Rerun to update sidebar
                st.rerun()
                
            except Exception as e:
                st.error(f"An error occurred: {e}")

# Footer
st.markdown("---")
st.caption("Agentic RAG • Powered by Agno, LanceDB & Trafilatura")