import streamlit as st
import os
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains.question_answering import load_qa_chain
from langchain.docstore.document import Document

# 1. Ayarlar
load_dotenv()
st.set_page_config(page_title="📄 Chat with PDF (RAG)", layout="wide")

# Kenar Çubuğu (Sidebar)
with st.sidebar:
    st.title("📂 Doküman Yükle")
    uploaded_file = st.file_uploader("PDF dosyanı buraya bırak", type="pdf")
    
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error("⚠️ .env dosyasında GROQ_API_KEY bulunamadı!")

# 2. Fonksiyonlar (Ajanın Yetenekleri)

def get_pdf_text(pdf_file):
    """PDF'ten ham metni çıkarır"""
    text = ""
    pdf_reader = PdfReader(pdf_file)
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

def get_text_chunks(text):
    """Metni küçük parçalara (chunk) böler"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, # Her parça 1000 karakter
        chunk_overlap=200, # Parçalar birbirine biraz binmeli (bağlam kopmasın diye)
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    return chunks

def get_vector_store(text_chunks):
    """Parçaları vektöre çevirip FAISS veritabanına kaydeder"""
    # Hugging Face'in en hafif ve hızlı modeli (CPU dostu)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    return vectorstore

def get_conversation_chain():
    """Groq ile konuşma zincirini kurar"""
    llm = ChatGroq(
        temperature=0, 
        model_name="llama-3.3-70b-versatile",
        groq_api_key=os.getenv("GROQ_API_KEY")
    )
    chain = load_qa_chain(llm, chain_type="stuff")
    return chain

# 3. Ana Uygulama Akışı
st.title("🤖 Belge Analiz Asistanı (RAG)")
st.markdown("Bu asistan, yüklediğiniz PDF içindeki bilgileri okur ve sorularınızı **kaynak göstererek** cevaplar.")

if uploaded_file is not None:
    # Kullanıcı dosyayı yüklediğinde işlem başlar
    with st.spinner("Belge işleniyor, vektör veritabanı oluşturuluyor..."):
        
        # A. Metni Oku
        raw_text = get_pdf_text(uploaded_file)
        
        # B. Parçala
        text_chunks = get_text_chunks(raw_text)
        
        # C. Vektöre Çevir ve Kaydet (En önemli kısım)
        vectorstore = get_vector_store(text_chunks)
        
        st.success(f"✅ Belge tarandı! Toplam {len(text_chunks)} bilgi parçası hafızaya alındı.")

    # 4. Soru-Cevap Kısmı
    query = st.text_input("Belge hakkında bir soru sor:")
    
    if query:
        with st.spinner("Cevap aranıyor..."):
            # Soruyu vektöre çevir ve en alakalı parçaları bul (Similarity Search)
            docs = vectorstore.similarity_search(query)
            
            # Groq'a gönder
            chain = get_conversation_chain()
            response = chain.run(input_documents=docs, question=query)
            
            st.write("### 💡 Cevap:")
            st.write(response)
            
            # Kanıt Göster (Hangi parçadan buldu?)
            with st.expander("🔍 Kaynak Metin (Hangi sayfadan okudu?)"):
                for doc in docs:
                    st.info(doc.page_content[:300] + "...") # İlk 300 karakteri göster

else:
    st.info("Lütfen sol taraftan bir PDF dosyası yükleyin.")