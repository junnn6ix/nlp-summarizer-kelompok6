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

# Konfigurasi Halaman
st.set_page_config(
    page_title="Peringkasan Berita Politik Indonesia",
    page_icon="📰",
    layout="wide",
)

# Unduh resource NLTK sekali saja
@st.cache_resource
def download_nltk():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

download_nltk()

# Muat aset Model 1 (TF-IDF + Sastrawi)
@st.cache_resource
def load_nlp_tools():
    stemmer = StemmerFactory().create_stemmer()
    stopwords_id = set(StopWordRemoverFactory().get_stop_words())
    stopwords_id.update({"ujar", "kata", "katanya", "menurut", "dilansir", "simak", "baca"})
    vectorizer = joblib.load("tfidf_vectorizer_politik.joblib")
    return stemmer, stopwords_id, vectorizer

@st.cache_resource
def load_transformer_assets():
    model_name = "cahya/t5-base-indonesian-summarization-cased"
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.eval()
    gc.collect()
    return tokenizer, model

vectorizer, stemmer, stopwords_id = load_ekstraktif_assets()
tokenizer, model_t5 = load_transformer_assets()

def bersihkan_teks_dasar(teks):
    teks = re.sub(r'http\S+|www\.\S+', '', str(teks))
    teks = re.sub(r'Simak juga\s*:', '', teks, flags=re.IGNORECASE)
    teks = re.sub(r'\s+', ' ', teks).strip()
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

def ringkas_transformer(teks_clean, max_output=64):
    inputs = tokenizer(teks_clean, max_length=512, truncation=True, return_tensors="pt")
    with torch.no_grad():
        summary_ids = model_t5.generate(
            inputs["input_ids"],
            max_length=max_output,
            min_length=15,
            num_beams=4,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

# ================= ANTARMUKA PENGGUNA (UI) =================
st.title("📰 Sistem Peringkasan Otomatis Berita Politik Indonesia")
st.markdown(
    "Aplikasi perbandingan peringkasan teks **Ekstraktif (TF-IDF + Cosine Similarity)** "
    "dan **Abstraktif (Pretrained T5 Indonesian)** untuk artikel berita politik dan pemerintahan."
)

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

teks_artikel = st.text_area(
    "Masukkan Teks Artikel Berita Politik (Minimal 3 kalimat disarankan):",
    value=st.session_state.input_teks,
    height=220,
    placeholder="Tempelkan isi berita politik dari portal berita daring di sini..."
)

jumlah_kalimat_ekstraktif = st.slider(
    "Jumlah Kalimat untuk Ringkasan Ekstraktif (Model 1):",
    min_value=1, max_value=4, value=2
)

if st.button("✨ Ringkas Berita Sekarang", type="primary"):
    if len(teks_artikel.strip().split()) < 30:
        st.warning("Teks terlalu pendek. Masukkan artikel berita minimal 30 kata agar ringkasan bermakna.")
    else:
        st.success(f"Artikel sepanjang {panjang_awal} kata berhasil diproses!")

        with st.spinner("Memproses ringkasan dengan kedua model..."):
            hasil_m1 = ringkas_tfidf(teks_bersih, jumlah_kalimat=jumlah_kalimat_ekstraktif)
            hasil_m2 = ringkas_transformer(teks_bersih)

        st.success(f"Berhasil meringkas artikel sepanjang **{jumlah_kata_awal} kata**!")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Model 1: Ekstraktif (TF-IDF)")
            st.info(hasil_tfidf)
            kata_1 = len(hasil_tfidf.split())
            reduksi_1 = (1 - kata_1 / panjang_awal) * 100
            st.caption(f"Panjang: {kata_1} kata | Reduksi teks: {reduksi_1:.1f}%")

        with col2:
            st.subheader("2️⃣ Model Abstraktif (T5 Transformer)")
            st.success(hasil_m2)
            kata_m2 = len(hasil_m2.split())
            reduksi_m2 = max(0.0, (1 - kata_m2 / jumlah_kata_awal) * 100)
            st.caption(f"Panjang: {kata_m2} kata | Reduksi teks: {reduksi_m2:.1f}%")