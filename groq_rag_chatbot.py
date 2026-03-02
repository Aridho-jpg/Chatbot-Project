   # Phase 1 libraries
import os
import warnings
import logging

import streamlit as st

# Phase 2 libraries
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# Phase 3 libraries
import os
from dotenv import load_dotenv
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
from langchain.indexes import VectorstoreIndexCreator



load_dotenv()
# Disable warnings and info logs
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

st.set_page_config(
    page_title="Chatbot Konsultasi Akademik",
    page_icon="🎓",
    layout="centered"
)

#Title
st.title("🎓 Chatbot Konsultasi Akademik")
st.subheader("Mahasiswa Teknik Informatika")

#Panduan Pengguna
st.info("""
📘 **Panduan Penggunaan Sistem Chatbot**

- Chatbot ini **dirancang khusus untuk memberikan layanan konsultasi
  akademik kepada mahasiswa berdasarkan Pedoman Akademik Universitas
  Malikussaleh.**
- Pengguna diharapkan mengajukan pertanyaan yang berkaitan dengan aspek
  akademik, seperti **ketentuan skripsi**, **sistem perkuliahan**, **beban studi**,
  **penilaian**, **serta kegiatan akademik lainnya.**
- Sumber jawaban berasal dari **Pedoman Akademik Universitas Malikussaleh.**
- Pertanyaan di luar konteks akademik **tidak akan dijawab.**
- Jika jawaban tidak ditemukan dalam dokumen, sistem akan
  menyarankan pengguna untuk menghubungi pihak akademik terkait.
""")

st.divider()

# Setup a session state variable to hold all the old messages
if 'messages' not in st.session_state:
    st.session_state.messages = []

# Tampilkan semua pesan historis
for message in st.session_state.messages:
    st.chat_message(message['role']).markdown(message['content'])

# Vector Database
@st.cache_resource
def get_vectorstore():
    pdf_name = "./Pedoman_akademik.pdf"
    loaders = [PyPDFLoader(pdf_name)]
    # Create chunks, aka vector database–Chromadb
    index = VectorstoreIndexCreator(
        embedding=HuggingFaceEmbeddings(model_name='all-MiniLM-L12-v2'),
        text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    ).from_loaders(loaders)
    return index.vectorstore

def is_academic_query(query: str) -> bool:
    academic_keywords = [
        "skripsi", "tugas akhir", "semester", "sks", "ips", "ipk",
        "krs", "khs", "cuti", "akademik", "nilai", "ujian",
        "wisuda", "yudisium", "dosen", "pembimbing",
        "universitas", "fakultas", "program studi", "unimal"
    ]

    query_lower = query.lower()
    return any(keyword in query_lower for keyword in academic_keywords)

def answer_question_rag(query, vectorstore, llm):
    UNKNOWN_ANSWER = (
        "Maaf, informasi terkait pertanyaan tersebut tidak tercantum "
        "dalam pedoman akademik Universitas Malikussaleh. "
        "Untuk informasi lebih lanjut, silakan menghubungi pihak akademik "
        "atau program studi terkait."
    )

    docs = vectorstore.similarity_search(query, k=6)

    if not docs:
        return UNKNOWN_ANSWER

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
Anda adalah asisten akademik Universitas Malikussaleh.

ATURAN WAJIB:
- Jawab HANYA berdasarkan konteks di bawah.
- Jika jawaban tidak ditemukan secara eksplisit dalam konteks, jawab:
  "{UNKNOWN_ANSWER}"
- DILARANG menambah pengetahuan dari luar.

KONTEKS:
{context}

PERTANYAAN:
{query}

JAWABAN:
"""

    response = llm.invoke(prompt)
    return response.content if hasattr(response, "content") else str(response)

prompt = st.chat_input('Pass your prompt here')

if prompt:
    st.chat_message('user').markdown(prompt)
    # Store the user prompt in state
    st.session_state.messages.append({'role':'user', 'content': prompt})
    
    model="llama-3.1-8b-instant"

    groq_chat = ChatGroq(
            groq_api_key=os.environ.get("GROQ_API_KEY"), 
            model_name=model
    )

    # Phase 3
    try:
        vectorstore = get_vectorstore()
        if vectorstore is None:
            st.error("Failed to load document")
       
        response = answer_question_rag(
            query=prompt,
            vectorstore=vectorstore,
            llm=groq_chat
        )
        #response = get_response_from_groq(prompt)
        st.chat_message('assistant').markdown(response)
        st.session_state.messages.append(
            {'role':'assistant', 'content':response})
    except Exception as e:
        st.error(f"Error: {str(e)}")

