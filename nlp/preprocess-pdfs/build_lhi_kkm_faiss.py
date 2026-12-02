"""
Skrip Pembina Indeks Vektor FAISS Rasmi KKM & LHI Malaysia 2025–2030
==================================================================
Menggantikan korpus lama (terjemahan Sepanyol CDC/WHO) dengan sumber sahih:
  1. Pelan Strategik Kebangsaan Lung Health Initiative (LHI) Malaysia 2025–2030
     (Bahagian Kawalan Penyakit, KKM · MOH/K/EPI/88.26(BP)-e · WHA78.5)
  2. Ringkasan Protokol Klinikal Piawai KKM (CPG TB, CPG COPD/Asthma, Akta 852,
     Rujukan LDCT Kanser Paru, Program OTA/PFET, Had Skop AI & Pematuhan MDA).
"""

import os
import re
import pickle
import shutil
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
DEFAULT_LHI_PDF = os.path.join(SCRIPT_DIR, "pdfs", "LHI_Malaysia_2025_2030.pdf")

TARGET_OUTPUTS = [
    (
        os.path.join(REPO_ROOT, "app-movil", "backend-chat", "resources", "faiss_chunks.pkl"),
        os.path.join(REPO_ROOT, "app-movil", "backend-chat", "resources", "faiss_index.bin"),
    ),
    (
        os.path.join(SCRIPT_DIR, "faiss_chunks.pkl"),
        os.path.join(SCRIPT_DIR, "faiss_index.bin"),
    ),
    (
        None,
        os.path.join(REPO_ROOT, "nlp", "indexes", "faiss_index.bin"),
    ),
]

KKM_REFERENCE_MODULES = [
    (
        "[KKM CPG Management of Tuberculosis & Tier 3 Molecular Workup] "
        "Dalam garis panduan Clinical Practice Guidelines (CPG) Management of Tuberculosis KKM dan "
        "Pelan Strategik LHI Malaysia 2025–2030, mana-mana kes saringan Chest X-Ray (CXR) yang menunjukkan "
        "kebarangkalian tinggi TB aktif, kaviti apikal, konsolidasi atau corakan miliary mesti dirujuk segera "
        "kepada Pegawai Perubatan (MO) untuk penilaian klinikal dan pengesahan mikrobiologi Tier 3: "
        "Sputum AFB x3, ujian molekul pantas GeneXpert MTB/RIF atau TB-LAMP (di fasiliti primer tanpa GeneXpert), "
        "serta kultur Mycobacterium tuberculosis (MTB C&S). Pesakit yang sah menghidap TB pulmonari rentan ubat "
        "menerima regimen standard 2HRZE/4HR (atau Newer/Shorter Regimen mengikut kesesuaian klinikal) di bawah "
        "pemantauan Directly Observed Therapy (DOT) atau Video Observed Therapy (VOT) dengan sasaran >90% kejayaan "
        "rawatan dan notifikasi mandatori melalui MyTB/TBIS (Akta 342)."
    ),
    (
        "[LHI Malaysia 2025–2030: Latent TB Infection (LTBI), Contact Tracing & Tempat Kerja Berisiko] "
        "Di bawah Integrated Approach LHI 2025–2030, penyiasatan kontak rapat (Contact Tracing) dan saringan "
        "kumpulan berisiko tinggi (pesakit DM, imunokompromi, warga emas, serta pekerja industri berisiko seperti "
        "kuari silika, pembinaan, simen, asbestos dan kimia di >80 program tempat kerja swasta) menggunakan AI-Assisted CXR "
        "bersama ujian imunologi Tier 3 iaitu Interferon Gamma Release Assay (IGRA) atau ujian Mantoux untuk mengesan "
        "Latent TB Infection (LTBI). Parut fibrotik lama tanpa aktiviti TB aktif perlu disahkan kestabilannya melalui "
        "perbandingan CXR terdahulu untuk mengelakkan rawatan berlebihan dan pembaziran kartrij GeneXpert."
    ),
    (
        "[LHI Malaysia 2025–2030: Saringan Awal Kanser Paru-Paru & Laluan Rujukan LDCT Stage 1–2] "
        "Kanser paru-paru merupakan penyumbang utama kematian kanser di Malaysia dengan 95% kes pada garis dasar "
        "2017–2021 didiagnosis lewat pada Stage 3 dan 4. LHI Malaysia 2025–2030 menyasarkan 20% pengurangan diagnosis "
        "peringkat lewat (downstaging Stage 3 & 4 ke Stage 1 & 2) dan pengurangan 30% mortaliti kanser paru. "
        "Penemuan Pulmonary Nodule soliter (6–30 mm bukan kalsifikasi), massa paru-paru (>30 mm), pembesaran hilus unilateral, "
        "atau atelektasis obstruktif pada individu berisiko tinggi (perokok/bekas perokok Akta 852, umur >=45–50 tahun, "
        "atau pendedahan asbestos/arsenik/diesel) mencetuskan rujukan berkeutamaan kepada Tier 2 Low-Dose CT (LDCT) di "
        "sekurang-kurangnya 1 pusat radiologi bertauliah setiap negeri, diikuti Bronchoscopy/EBUS serta Multigene PCR/NGS "
        "dan akses kewangan On-Time Access (OTA) Program bersama Patient Financial Eligibility Tool (PFET)."
    ),
    (
        "[LHI Malaysia 2025–2030: COPD, Asthma, Tier 1 Spirometry, Zero SABA Monotherapy & Akta 852] "
        "Penyakit saluran pernafasan kronik iaitu COPD (purata prevalens 9.1%) dan Asthma (>1.4 juta dewasa dan hampir "
        "500,000 kanak-kanak berumur 6–17 tahun) tidak boleh didiagnosis dengan CXR normal semata-mata. LHI 2025–2030 "
        "mewajibkan 100% pesakit COPD dan Asthma menjalani pengesahan Spirometry (Tier 1 Functional bersama FeNO/CPET) "
        "merentasi >250 Klinik Kesihatan dilengkapi AI-CXR dan spirometri, mencapai sifar (0) preskripsi short-acting beta-agonist "
        "(SABA) monotherapy dalam tempoh setahun mengikut kemas kini CPG/GINA, penguatkuasaan penuh Akta 852 "
        "(Control of Smoking Products for Public Health Act 2024) bersama servis berhenti merokok mQuit, rujukan "
        "Pulmonary Rehabilitation, serta sasaran 95% liputan vaksinasi Influenza, Pneumococcal dan RSV."
    ),
    (
        "[Efusi Pleura (Pleural Effusion), Konsolidasi Bukan-TB & Had Skop AI Saringan SPECTRA] "
        "Kelegapan basal yang menumpulkan sudut kostofrenik dan menunjukkan tanda meniskus konsisten dengan Efusi Pleura. "
        "Diagnosis pembezaan utama merangkumi Parapneumonic Effusion / Pneumonia bakteria (LRTI), Tuberculous Pleurisy, "
        "keganasan/malignansi pleura, atau kegagalan jantung (terutamanya jika bilateral). Penilaian klinikal segera MO, "
        "ultrasound pleura, dan thoracentesis diagnostik (ADA pleura, AFB, kultur, sitologi) adalah disyorkan. "
        "Had Skop Semasa AI: Model DenseNet-121 saringan asas TIDAK menilai atau mengecualikan Kardiomegali (CTR > 0.50), "
        "pneumothorax halus, diseksi/pelebaran aorta mediastinum, atau kepatahan tulang toraks — semakan visual penuh "
        "Pegawai Perubatan (MO) kekal mandatori terutama apabila terdapat artifak wayar ECG atau foto skrin monitor CR tanpa PACS."
    ),
    (
        "[Tadbir Urus Pelaksanaan LHI Malaysia 2025–2030: Fasa 1–3, CR Tanpa PACS & MDA Akta 737] "
        "Pelan pelaksanaan berperingkat LHI merangkumi Fasa 1 (2025: 7 Klinik Kesihatan di 6 negeri — Kedah, Pulau Pinang, "
        "Selangor, Kelantan, Pahang, Sabah disokong 6 hospital rujukan utama, tapak kerja swasta & outreach), "
        "Fasa 2 (2026: 150 klinik; 2027: 250 klinik ber-spirometri dan AI-CXR dengan sasaran rangkaian 902 klinik TB, "
        "termasuk fasiliti Computed Radiography [CR] dengan atau tanpa PACS), dan Fasa 3 (2028–2030: liputan kebangsaan menyeluruh). "
        "Sistem Digital Integration Engine mesti melindungi privasi pesakit (PDPA 2010), mematuhi piawaian Software as a Medical "
        "Device (SaMD) di bawah Pihak Berkuasa Peranti Perubatan (MDA Akta 737), dan menghantar rekod terpiawai ke National Lung Health Registry."
    ),
]


def clean_pdf_page_text(text: str) -> str:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    # Bersihkan ruang pelik akibat pengekstrakan PDF seperti "a nd", "i s" yang kerap tetapi kekalkan isi teks
    text = re.sub(r"LUNG HEALTH INITIATIVES MALAYSIA 2025\s*[-–]\s*2030 Ministry of Health, Malaysia \d*", "", text, flags=re.I)
    return text.strip()


def chunk_text(text: str, page_num: int, max_chars: int = 900, overlap: int = 160) -> list[str]:
    if not text or len(text) < 60:
        return []
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            last_dot = text.rfind(".", start + max_chars // 2, end)
            if last_dot > start + 120:
                end = last_dot + 1
        seg = text[start:end].strip()
        if len(seg) >= 60:
            chunks.append(f"[LHI Malaysia 2025–2030 | Halaman {page_num}] {seg}")
        if end >= n:
            break
        start = max(start + 1, end - overlap)
    return chunks


def extract_lhi_chunks(pdf_path: str) -> list[str]:
    reader = PdfReader(pdf_path)
    all_chunks = []
    for idx, page in enumerate(reader.pages, start=1):
        # Langkau halaman kosong atau senarai kredit nama sahaja jika terlalu pendek
        cleaned = clean_pdf_page_text(page.extract_text() or "")
        if idx in (1, 2, 4, 6, 7, 8, 9, 10) and len(cleaned) < 250:
            continue
        all_chunks.extend(chunk_text(cleaned, idx))
    return all_chunks


def build_and_save(pdf_path: str = DEFAULT_LHI_PDF) -> tuple[int, int]:
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"Fail LHI PDF tidak ditemui di: {pdf_path}")

    pdf_chunks = extract_lhi_chunks(pdf_path)
    chunks = KKM_REFERENCE_MODULES + pdf_chunks
    print(f"Jumlah serpihan teks sahih dijana: {len(chunks)} (KKM modules={len(KKM_REFERENCE_MODULES)}, PDF={len(pdf_chunks)})")

    try:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        model = SentenceTransformer("distiluse-base-multilingual-cased", local_files_only=True)
    except Exception:
        os.environ["HF_HUB_OFFLINE"] = "0"
        model = SentenceTransformer("distiluse-base-multilingual-cased")

    embeddings = model.encode(chunks, show_progress_bar=False, convert_to_numpy=True).astype("float32")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    for chunks_out, index_out in TARGET_OUTPUTS:
        if chunks_out:
            os.makedirs(os.path.dirname(chunks_out), exist_ok=True)
            with open(chunks_out, "wb") as f:
                pickle.dump(chunks, f)
        if index_out:
            os.makedirs(os.path.dirname(index_out), exist_ok=True)
            faiss.write_index(index, index_out)

    print(f"Indeks FAISS (dim={dim}, ntotal={index.ntotal}) berjaya disimpan ke backend-chat & nlp.")
    return len(chunks), index.ntotal


if __name__ == "__main__":
    build_and_save()

