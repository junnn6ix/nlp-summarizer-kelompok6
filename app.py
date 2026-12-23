import gc
import re
import joblib
import nltk
import numpy as np
import streamlit as st
import torch
from nltk.tokenize import sent_tokenize, word_tokenize
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Konfigurasi halaman Streamlit
st.set_page_config(
    page_title="Peringkasan Berita Politik Indonesia",
    page_icon="📰",
    layout="wide",
)

# Pastikan resource NLTK tersedia
@st.cache_resource
def download_nltk():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

download_nltk()

# Ganti USERNAME_HF_KAMU dengan username Hugging Face yang dipakai saat push_to_hub
MODEL_NAME = "USERNAME_HF_KAMU/t5-base-politik-indonesia-finetuned"
# Jika belum push ke Hugging Face, sementara bisa pakai model awal:
# MODEL_NAME = "cahya/t5-base-indonesian-summarization-cased"

@st.cache_resource
def load_nlp_tools():
    stemmer = StemmerFactory().create_stemmer()
    stopwords_id = set(StopWordRemoverFactory().get_stop_words())
    stopwords_id.update({"ujar", "kata", "katanya", "menurut", "dilansir", "simak", "baca"})
    vectorizer = joblib.load("tfidf_vectorizer_politik.joblib")
    return stemmer, stopwords_id, vectorizer

@st.cache_resource
def load_t5_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return tokenizer, model

def bersihkan_teks_dasar(teks):
    teks = re.sub(r"http\S+|www\.\S+", "", str(teks))
    teks = re.sub(r"Simak juga\s*:", "", teks, flags=re.IGNORECASE)
    teks = re.sub(r"Baca juga\s*:[^\n]+", "", teks, flags=re.IGNORECASE)
    teks = re.sub(r"\s+", " ", teks).strip()
    return teks

def preprocess_kalimat_klasik(kalimat, stemmer, stopwords_id):
    kalimat = kalimat.lower()
    kalimat = re.sub(r"[^a-z\s]", " ", kalimat)
    tokens = word_tokenize(kalimat)
    tokens_bersih = [
        stemmer.stem(token) for token in tokens
        if token not in stopwords_id and len(token) > 2
    ]
    return " ".join(tokens_bersih)

def ringkas_ekstraktif_tfidf(teks_clean, stemmer, stopwords_id, vectorizer, jumlah_kalimat=1):
    kalimat_asli = sent_tokenize(teks_clean)
    if len(kalimat_asli) <= jumlah_kalimat:
        return " ".join(kalimat_asli)

    kalimat_bersih = [
        preprocess_kalimat_klasik(k, stemmer, stopwords_id) for k in kalimat_asli
    ]
    tfidf_kalimat = vectorizer.transform(kalimat_bersih)
    dokumen_utuh = " ".join(kalimat_bersih)
    tfidf_dokumen = vectorizer.transform([dokumen_utuh])
    skor_kemiripan = cosine_similarity(tfidf_kalimat, tfidf_dokumen).flatten()

    indeks_terbaik = np.argsort(skor_kemiripan)[-jumlah_kalimat:]
    indeks_terurut = sorted(indeks_terbaik)
    return " ".join([kalimat_asli[i] for i in indeks_terurut])

def ringkas_t5_finetuned(teks_clean, tokenizer, model, max_input=512, max_output=48):
    inputs = tokenizer(
        teks_clean,
        max_length=max_input,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        summary_ids = model.generate(
            inputs["input_ids"],
            max_length=max_output,
            min_length=15,
            num_beams=4,
            length_penalty=0.8,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    ringkasan = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    del inputs, summary_ids
    gc.collect()
    return ringkasan

# Sidebar pengaturan
st.sidebar.header("Pengaturan Ringkasan")
jumlah_kalimat = st.sidebar.slider(
    "Jumlah Kalimat Ekstraktif (Model 1)",
    min_value=1,
    max_value=4,
    value=1,
)
max_output = st.sidebar.slider(
    "Batas Maksimum Token Abstraktif (Model 2)",
    min_value=32,
    max_value=96,
    value=48,
    step=8,
)

st.title("Sistem Peringkasan Otomatis Berita Politik Indonesia")
st.caption("Perbandingan Model Ekstraktif (TF-IDF + Cosine Similarity) dan Abstraktif (T5 Fine-Tuned).")

CONTOH_BERITA = (
    "Pemerintah Provinsi DKI Jakarta mengklaim telah menurunkan lebih dari 100 spanduk yang isinya "
    "provokatif di sejumlah wilayah ibu kota menjelang pelaksanaan pemilihan kepala daerah. "
    "Langkah penertiban tersebut dilakukan oleh Satuan Polisi Pamong Praja bersama unsur kelurahan "
    "dan kecamatan untuk menjaga ketertiban umum serta mencegah konflik horizontal di masyarakat. "
    "Kepala Satpol PP menegaskan bahwa seluruh spanduk yang melanggar aturan ketertiban dan memuat "
    "ujaran kebencian akan langsung dicopot tanpa pandang bulu demi menjaga suasana kondusif."
)

if "input_teks" not in st.session_state:
    st.session_state["input_teks"] = ""

col_btn1, col_btn2, _ = st.columns([1.2, 1.2, 4])
with col_btn1:
    if st.button("Muat Contoh Berita"):
        st.session_state["input_teks"] = CONTOH_BERITA
with col_btn2:
    if st.button("Bersihkan Teks"):
        st.session_state["input_teks"] = ""

teks_input = st.text_area(
    "Masukkan Teks Artikel Berita Politik (Minimal 30 kata):",
    key="input_teks",
    height=220,
    placeholder="Tempelkan isi berita politik dari portal berita daring di sini...",
)

if st.button("Ringkas Berita Sekarang", type="primary"):
    teks_clean = bersihkan_teks_dasar(teks_input)
    panjang_awal = len(teks_clean.split())

    if panjang_awal < 30:
        st.warning("Mohon masukkan artikel berita minimal 30 kata agar ringkasan lebih bermakna.")
    else:
        st.success(f"Artikel sepanjang {panjang_awal} kata berhasil diproses!")

        with st.spinner("Memuat model dan menghasilkan ringkasan..."):
            stemmer, stopwords_id, vectorizer = load_nlp_tools()
            tokenizer, model = load_t5_model()

            hasil_tfidf = ringkas_ekstraktif_tfidf(
                teks_clean, stemmer, stopwords_id, vectorizer, jumlah_kalimat=jumlah_kalimat
            )
            hasil_t5 = ringkas_t5_finetuned(
                teks_clean, tokenizer, model, max_input=512, max_output=max_output
            )

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Model 1: Ekstraktif (TF-IDF)")
            st.info(hasil_tfidf)
            kata_1 = len(hasil_tfidf.split())
            reduksi_1 = (1 - kata_1 / panjang_awal) * 100
            st.caption(f"Panjang: {kata_1} kata | Reduksi teks: {reduksi_1:.1f}%")

        with col2:
            st.subheader("Model 2: Abstraktif (T5 Fine-Tuned)")
            st.success(hasil_t5)
            kata_2 = len(hasil_t5.split())
            reduksi_2 = (1 - kata_2 / panjang_awal) * 100
            st.caption(f"Panjang: {kata_2} kata | Reduksi teks: {reduksi_2:.1f}%")