import streamlit as st
import os

GEMINI_API_KEY = st.secrets["GOOGLE_API_KEY"]


# --- LANGCHAIN VE GOOGLE MODÜL İTHALATLARI (EN SON VE DOĞRU ADRESLER) ---
# Pylance hala uyarı verebilir, ancak bu satırlar çalışmalıdır.
from langchain_community.document_loaders import PyPDFLoader # pyright: ignore[reportMissingImports]
from langchain_community.vectorstores import Chroma # pyright: ignore[reportMissingImports]
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI # pyright: ignore[reportMissingImports]
from langchain_text_splitters import RecursiveCharacterTextSplitter # pyright: ignore[reportMissingImports]
from langchain.chains.retrieval_qa.base import RetrievalQA# pyright: ignore[reportMissingImports]

# --- 1. AYARLAR VE GÜVENLİK ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") 

if not GEMINI_API_KEY:
    st.error("HATA: GEMINI_API_KEY ortam değişkeni ayarlanmadı!")
    st.stop()


# --- 2. RAG KURULUMU VE İNDEKSLENMESİ ---
@st.cache_resource
def setup_rag_pipeline():
    # A. Belge Yükleme
    all_loaders = [
        PyPDFLoader("data/SPK_YatirimRehberi.pdf"), 
        PyPDFLoader("data/Temel_Butceleme.pdf"),   
    ]
    documents = []
    try:
        for loader in all_loaders:
            documents.extend(loader.load())
    except FileNotFoundError:
        st.error("Veri Seti Hatası: data/ klasöründeki PDF dosyaları bulunamadı!")
        st.stop()


    # B. Metin Parçalama (Text Splitter)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)

    # C. Vektörleştirme (Embedding) ve Veritabanı Oluşturma
    embedding_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001", api_key=GEMINI_API_KEY)
    vector_db = Chroma.from_documents(documents=texts, embedding=embedding_model)

    # D. RAG Zincirini Kurma
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=GEMINI_API_KEY)
    retriever = vector_db.as_retriever(search_kwargs={"k": 3}) 
    
    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever
    )
    st.success(f"RAG zinciri hazır. {len(texts)} parça indekslendi.")
    return rag_chain

rag_pipeline = setup_rag_pipeline()


# --- 3. WEB ARAYÜZÜ (STREAMLIT) ---
st.title("💰 Finansal Asistan Chatbot (LangChain RAG)")
st.caption("Proje Çalışıyor. Sorularınızı sorabilirsiniz.")

# Kullanıcıdan giriş alma
user_query = st.text_input("Bütçe, tasarruf veya yatırım hakkında bir soru sorun:")

if user_query:
    with st.spinner("Finansal Asistan yanıtı hazırlıyor..."):
        try:
            # Pipeline'ı çalıştırma
            response = rag_pipeline.invoke({"query": user_query})
            st.info(response['result'])
        except Exception as e:
            st.error(f"Sorgulama Hatası: Lütfen API anahtarınızın doğru olduğundan emin olun.")