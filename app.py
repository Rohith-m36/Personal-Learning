import streamlit as st
import os, time, tempfile
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain.memory import ConversationBufferMemory

# ======================
# 🔑 Load API Keys
# ======================
load_dotenv()
os.environ['HF_TOKEN'] = os.getenv("HF_TOKEN")
os.environ['GROQ_API_KEY'] = os.getenv("GROQ_API_KEY")

# ======================
# ⚡ Setup LLM
# ======================
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant"
)

# ======================
# 📚 Vector Store Builder
# ======================
def create_vector_embedding(uploaded_files, chunk_size=1000, overlap=200):
    docs = []
    for file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(file.read())
            tmp_path = tmp_file.name
        loader = PyPDFLoader(tmp_path)
        docs.extend(loader.load())

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap
    )
    final_docs = text_splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )
    vectors = FAISS.from_documents(final_docs, embeddings)
    return vectors

# ======================
# 🎨 Streamlit UI Setup
# ======================
st.set_page_config(page_title="RAG Chat with Groq + Llama3", layout="wide")
st.title("💬Personal Learning Assistant(ChatGPT-style)")
st.caption("Upload PDFs and chat naturally. Powered by Groq + Llama3 + FAISS RAG.")

# Sidebar
with st.sidebar:
    st.header("📂 Upload PDFs")
    uploaded_files = st.file_uploader(
        "Upload your PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )
    lang = st.selectbox("🌐 Response Language", ["English", "Telugu", "Hindi", "French", "Spanish"])
    st.info("✅ Upload once, embeddings will be created and reused.")

# ======================
# 📥 Handle PDF Upload
# ======================
if uploaded_files and "vectors" not in st.session_state:
    with st.spinner("📑 Processing and creating embeddings..."):
        # Default fixed values (no sliders anymore)
        st.session_state.vectors = create_vector_embedding(uploaded_files, chunk_size=1000, overlap=200)
    st.success("✅ Embeddings created and stored!")

# ======================
# 🧠 Conversation Memory
# ======================
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

if "chat_history_ui" not in st.session_state:
    st.session_state.chat_history_ui = []

# ======================
# 📝 Prompt (with language)
# ======================
prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant that answers strictly based on the provided context.
Respond in **{language}** with clear, detailed, and structured explanations.
Do not mention sources or context explicitly.

<context>
{context}
</context>

Conversation so far:
{chat_history}

Question: {input}
""")

# ======================
# 💬 Chat System
# ======================
user_prompt = st.chat_input("Ask a question from your uploaded PDFs...")

if user_prompt and "vectors" in st.session_state:
    # Save user question
    st.session_state.chat_history_ui.append({"role": "user", "content": user_prompt})

    # Build RAG chain
    document_chain = create_stuff_documents_chain(llm, prompt)
    retriever = st.session_state.vectors.as_retriever()
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    # Run query
    with st.spinner("🤔 Thinking..."):
        response = retrieval_chain.invoke({
            'input': user_prompt,
            'chat_history': st.session_state.memory.load_memory_variables({})["chat_history"],
            'language': lang
        })

    answer = response['answer']

    # Save to memory for continuity
    st.session_state.memory.chat_memory.add_user_message(user_prompt)
    st.session_state.memory.chat_memory.add_ai_message(answer)

    # Save assistant reply to UI history
    st.session_state.chat_history_ui.append({"role": "assistant", "content": answer})

# ======================
# 📜 Display Chat History in Order (with typing animation for last answer)
# ======================
for i, chat in enumerate(st.session_state.chat_history_ui):
    with st.chat_message(chat["role"]):
        # Typing animation only for the last assistant message
        if i == len(st.session_state.chat_history_ui) - 1 and chat["role"] == "assistant":
            typed_answer = ""
            placeholder = st.empty()
            for char in chat["content"]:
                typed_answer += char
                placeholder.markdown(typed_answer)
                time.sleep(0.01)
        else:
            st.markdown(chat["content"])
