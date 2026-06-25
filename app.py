import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_google_genai import ChatGoogleGenerativeAI


# -----------------------------
# Load Environment Variables
# -----------------------------
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    st.error("GOOGLE_API_KEY not found in .env file")
    st.stop()


# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="wide"
)

st.markdown("""
# 📚 PDF RAG Chatbot

### Chat with any PDF using Gemini AI

Upload a document and ask questions in natural language.
""")


# -----------------------------
# Embedding Model
# -----------------------------
@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# -----------------------------
# Gemini Model
# -----------------------------
@st.cache_resource
def load_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=GOOGLE_API_KEY,
        temperature=0.3
    )


# -----------------------------
# Process PDF
# -----------------------------
def create_vector_store(uploaded_pdf):

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as tmp_file:

        tmp_file.write(uploaded_pdf.read())
        pdf_path = tmp_file.name

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(documents)

    embeddings = load_embedding_model()

    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    return vector_store, chunks


# -----------------------------
# RAG Function
# -----------------------------
def ask_question(question, vector_store):

    retrieved_docs = vector_store.similarity_search(
        question,
        k=3
    )

    context = "\n\n".join(
        [doc.page_content for doc in retrieved_docs]
    )

    prompt = f"""

You are a helpful AI assistant.

Use the PDF context as the primary source of information.

If the context contains relevant information, answer based on it.

You may also use your general knowledge to provide additional explanation, examples, and clarity, but clearly prioritize the document's information.

If the document does not contain any relevant information, then answer using your general knowledge.

====================================

Document Context:

{context}

====================================

User Question:

{question}

Provide a clear and detailed answer.

"""

    llm = load_llm()

    response = llm.invoke(prompt)

    return response.content, retrieved_docs


# -----------------------------
# Session State
# -----------------------------
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None


# -----------------------------
# Sidebar (PDF Upload)
# -----------------------------
with st.sidebar:

    st.header("📄 Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF",
        type=["pdf"]
    )

    process = st.button("🚀 Process PDF")

# -----------------------------
# PDF Processing
# -----------------------------
if uploaded_file is not None:

    if process:

        with st.spinner("Processing PDF..."):

            vector_store, chunks = create_vector_store(
                uploaded_file
            )

            st.session_state.vector_store = vector_store

        st.success(
            f"✅ PDF Processed Successfully! {len(chunks)} chunks created"
        )


# -----------------------------
# Ask Questions
# -----------------------------
if st.session_state.vector_store is not None:

    st.subheader("Ask Questions")

    question = st.text_input(
        "Enter your question"
    )

    if st.button("Get Answer"):

        if question.strip():

            with st.spinner("Generating Answer..."):

                answer, sources = ask_question(
                    question,
                    st.session_state.vector_store
                )

            st.chat_message("assistant").write(answer)

            st.subheader("Source Chunks")

            for i, doc in enumerate(sources, start=1):

                with st.expander(
                    f"📄 Source Chunk {i}"
                ):
                    st.write(doc.page_content)

else:

    st.info(
        "Upload and process a PDF first."
    )


st.markdown("---")

st.caption(
    "Built using LangChain • FAISS • Gemini • Streamlit"
)