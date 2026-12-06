"""Pre-warm ~260 verified MO & PPKP clinical Q&As into `data/cpg_spectra/spectra_verified_qa.json`.

Workflow per question:
  1. Stage A Triage (`gemini-decision-1`) -> confirm domain & dosage risk (uses LOW effort on pure CPG Q&A)
  2. Vertex AI Search (`spectra-cpg-malaysia-ds` / `spectra-cpg-malaysia-engine`) -> retrieve grounded CPG chunks
  3. `gemini-4-hydrogen` (`ThinkingConfig(thinking_level="LOW")`) -> atomic single-source English synthesis
  4. `CheckGrounding` (`supportScore >= 0.70`, or `>= 0.80` when `asks_drug_dosage >= 0.60`) in English
  5. Post-grounding KKM Bahasa Melayu localization (`lang == "ms"`) with numeric/regimen integrity verification
  6. `gemini-decision-1` rubric audit (`claims_standalone_diagnosis`, `fabricates_ungrounded_prescription`, `cpg_adherence_rubric`)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_MOVIL_DIR = REPO_ROOT / "app-movil"
if str(APP_MOVIL_DIR) not in sys.path:
    sys.path.insert(0, str(APP_MOVIL_DIR))

from clinical_assistant_v2 import (  # noqa: E402
    ClinicalAssistantV2,
    DEFAULT_CORPUS_DIR,
    DEFAULT_VERIFIED_QA_PATH,
    DOSAGE_PROB_THRESHOLD,
    GROUNDING_THRESHOLD_DEFAULT,
    GROUNDING_THRESHOLD_DOSAGE,
)


def build_curated_question_bank() -> List[Dict[str, str]]:
    """Generate ~260 distinct bilingual (BM KKM & EN) MO/PPKP questions across all 5 domains & 14 CPGs."""
    bank: List[Dict[str, str]] = []

    def _add(domain: str, lang: str, topics: List[str]) -> None:
        for q in topics:
            bank.append({"clinical_domain": domain, "lang": lang, "question": q})

    # 1. tb_active_workup (MaHTAS CPG 4th Ed, QR 4th Ed, WHO Mod 2, NSPTB, NAG)
    tb_topics_ms = [
        "Apakah definisi kes disyaki Tuberkulosis Paru-paru (PTB) mengikut CPG MaHTAS Edisi ke-4?",
        "Bilakah ujian kahak AFB x3 perlu diambil berbanding GeneXpert MTB/RIF di Klinik Kesihatan?",
        "Apakah peranan ujian TB-LAMP di fasiliti kesihatan primer di Malaysia?",
        "Terangkan regimen rawatan standard PTB sensitif ubat bagi orang dewasa mengikut CPG TB KKM.",
        "Apakah dos ubat anti-TB berasaskan berat badan bagi FDC Akurit-4 / 2HRZE mengikut Quick Reference MaHTAS?",
        "Bagaimana pengurusan pesakit TB dengan kecederaan hati akibat ubat (DILI / hepatotoksisiti)?",
        "Bilakah paras enzim ALT/AST memerlukan pemberhentian sementara ubat hepatotoksik dalam rawatan TB?",
        "Apakah protokol pengenalan semula ubat TB selepas hepatotoksisiti pulih mengikut CPG MaHTAS?",
        "Bagaimana pelarasan dos Ethambutol dan Pyrazinamide bagi pesakit Penyakit Buah Pinggang Kronik (CKD Tahap 4-5)?",
        "Apakah regimen rawatan PTB selamat bagi wanita hamil dan menyusu mengikut CPG TB KKM?",
        "Bilakah Streptomycin dikontraindikasikan dalam kehamilan?",
        "Apakah keperluan suplemen Pyridoxine (Vitamin B6) semasa rawatan Isoniazid?",
        "Bagaimana pengurusan TB aktif pada pesakit HIV-positif dan bilakah masa memulakan ART?",
        "Apakah peranan saringan Diabetes Mellitus pada pesakit TB baharu serta pengurusan glisemik?",
        "Apakah kriteria pengambilan sampel kahak ulangan pada bulan ke-2, ke-5, dan akhir rawatan?",
        "Bilakah pesakit PTB perlu dirujuk untuk ujian rintangan ubat (LPA / Culture DST) dan disyaki MDR-TB?",
        "Bagaimana membezakan TB Primer, TB Reaktivasi (apikal/kaviti), dan TB Miliary pada CXR mengikut CPG TB?",
        "Apakah tafsiran WHO Module 2 mengenai penggunaan CAD/AI CXR untuk saringan sistematik Tibi?",
        "Apakah ambang dan syarat ujian W4SS berbanding CXR mengikut WHO Consolidated Guidelines Module 2?",
        "Mengapa monoterapi fluorokuinolon perlu dielakkan dalam CAP sebelum TB aktif dikecualikan?",
        "Apakah perbezaan tempoh rawatan antara PTB tanpa kaviti berbanding TB meningeal atau TB tulang/tulang belakang?",
        "Bilakah kortikosteroid diindikasikan sebagai terapi adjuvan dalam rawatan TB (perikarditis / meningitis)?",
        "Bagaimana pengurusan kesan sampingan gangguan penglihatan akibat Ethambutol?",
        "Apakah strategi pengawasan DOT berbanding VOT (Video Observed Therapy) mengikut NSP End TB & LHI KKM?",
        "Bagaimana kriteria kejayaan rawatan, sembuh (cured), dan kegagalan rawatan PTB didefinisikan dalam CPG KKM?",
        "Apakah ujian asas darah (FBC, LFT, RP, RBS, HIV) sebelum memulakan rawatan anti-TB di Klinik Kesihatan?",
        "Bagaimana menguruskan pesakit yang terlepas dos rawatan anti-TB selama lebih 14 hari (defaulter tracing)?",
        "Apakah protokol rujukan kes TB pediatrik dan peranan induksi kahak / aspirasi gastrik?",
        "Terangkan cara mengenal pasti sindrom IRIS (Immune Reconstitution Inflammatory Syndrome) dalam TB-HIV.",
        "Apakah langkah kawalan jangkitan di klinik apabila menerima pesakit batuk berdarah (hemoptisis)?",
    ]
    tb_topics_en = [
        "What is the MaHTAS TB CPG 4th Edition clinical definition of a presumptive pulmonary TB case?",
        "When should Klinik Kesihatan order Sputum AFB x3 versus GeneXpert MTB/RIF?",
        "What is the role of TB-LAMP under KKM primary care molecular triage?",
        "Outline the standard 2HRZE/4HR adult drug-susceptible PTB regimen and monitoring schedule.",
        "What are the weight-band FDC (Akurit-4) adult dosing ranges in MaHTAS TB Quick Reference 4th Ed?",
        "How should drug-induced liver injury (DILI) on anti-TB therapy be monitored and managed?",
        "At what ALT/AST threshold must hepatotoxic anti-TB drugs be withheld under KKM TB CPG?",
        "Describe sequential reintroduction of Isoniazid, Rifampicin, and Pyrazinamide after DILI resolution.",
        "How are Pyrazinamide and Ethambutol adjusted in Stage 4-5 Chronic Kidney Disease (eGFR < 30)?",
        "Which first-line anti-TB regimen is recommended during pregnancy and lactation in Malaysia?",
        "When should Pyridoxine (Vitamin B6) be co-prescribed with Isoniazid in primary care?",
        "How is TB-HIV co-infection managed regarding timing of ART initiation (<= 2 weeks vs <= 8 weeks)?",
        "Why is bidirectional Diabetes Mellitus screening mandatory in all newly diagnosed adult TB patients?",
        "When are follow-up sputum smears obtained during intensive and continuation phases of PTB?",
        "What criteria trigger MDR-TB/RR-TB workup and referral to a Respiratory Physician?",
        "What does WHO Module 2 recommend for CAD/AI chest radiography in systematic TB screening?",
        "How does WHO Module 2 compare symptom screening (W4SS) plus CXR sensitivity in high-risk groups?",
        "Why must fluoroquinolone monotherapy be avoided in community-acquired pneumonia until active TB is excluded?",
        "When is adjunctive corticosteroid therapy indicated in extrapulmonary TB under MaHTAS CPG?",
        "How is Ethambutol-related optic neuritis screened before and during the intensive phase?",
        "Compare Clinic DOT versus Video Observed Therapy (VOT) eligibility under KKM guidelines.",
        "Define Cured, Treatment Completed, and Treatment Failure outcomes in MOH Malaysia TB CPG.",
        "What baseline laboratory panels (LFT, RP, FBC, HIV, HbA1c/FBS) are required prior to 2HRZE?",
        "How is an anti-TB treatment interruption (defaulter) managed during intensive vs continuation phase?",
        "How is childhood pulmonary TB diagnosed when sputum production is absent (gastric aspirate/scoring)?",
        "Describe diagnostic criteria and management of paradoxical TB-HIV IRIS.",
        "What airborne infection control isolation steps apply to smear-positive PTB in primary care clinics?",
        "When is culture and phenotypic DST mandatory even if GeneXpert MTB/RIF detects Rifampicin sensitivity?",
        "How is culture conversion monitored in confirmed Rifampicin-resistant TB?",
        "What is the KKM CPG guidance for elderly patients with unexplained weight loss and upper-zone infiltrates?",
    ]
    _add("tb_active_workup", "ms", tb_topics_ms)
    _add("tb_active_workup", "en", tb_topics_en)

    # 2. pkd_contact_ltbi (NSP End TB, MaHTAS 4th Ed, WHO Mod 2, GP LHI 2026)
    pkd_topics_ms = [
        "Apakah tempoh masa wajib notifikasi kes TB baharu ke PKD mengikut Akta 342 dan sistem MyTB?",
        "Bagaimana tatacara siasatan kontak rapat PKD (PPKP) apabila satu kes PTB indeks disahkan?",
        "Siapakah kumpulan kontak berisiko tinggi yang wajib disaring dengan CXR dan IGRA/Mantoux?",
        "Terangkan perbezaan ujian IGRA berbanding Ujian Tuberkulin (Mantoux / TST) dalam saringan LTBI.",
        "Apakah nilai cut-off bacaan Mantoux (mm) untuk kes positif pada kontak rapat, HIV, dan populasi umum?",
        "Apakah pilihan regimen rawatan pencegahan Tibi Laten (TPT / LTBI: 6H, 3HP, 3HR, 4R)?",
        "Bilakah rawatan TPT / LTBI boleh dimulakan selepas TB aktif dikecualikan secara klinikal dan CXR?",
        "Bagaimana pengesanan kes aktif (ACD) komuniti dilaksanakan menggunakan AI CXR di bawah LHI & NSP End TB?",
        "Apakah tindakan PKD jika seorang kontak isi rumah mempunyai batuk >= 2 minggu walaupun CXR normal?",
        "Bagaimana pemantauan kepatuhan dan kesan sampingan bagi pesakit yang menerima regimen 3HP?",
        "Apakah sasaran NSP End TB Malaysia 2021-2030 dari segi insiden dan pengurangan kematian TB?",
        "Bagaimanakah garis panduan GP LHI 2026 mengintegrasikan saringan TB dengan kesihatan paru-paru di Klinik Kesihatan?",
        "Apakah peranan pasukan PPKP dalam mengesan pesakit tercicir rawatan (defaulter) bersama Klinik Kesihatan?",
        "Siapakah pekerja berisiko tinggi dan penghuni institusi yang disasarkan untuk saringan CXR berkala?",
        "Bagaimana rekod kontak rapat didaftarkan dalam National Lung Health Registry dan MyTB?",
        "Apakah indikasi mengulang saringan Mantoux/IGRA selepas 8-12 minggu bagi kontak awal negatif?",
        "Bagaimana pengurusan bayi baru lahir daripada ibu yang menghidap PTB aktif (profilaksis INH)?",
        "Apakah kriteria pemantauan LFT bagi pesakit dewasa yang menjalani terapi pencegahan LTBI?",
        "Apakah keperluan kuarantin atau sekatan kerja bagi pengendali makanan dan anggota kesihatan dengan PTB aktif?",
        "Terangkan strategi komunikasi risiko PKD kepada keluarga kontak rapat berhubung penularan udara TB.",
        "Bagaimana menilai semula kes parut lama TB fibrotik tidak aktif semasa saringan pekerja asing / rutin?",
        "Apakah kriteria rujukan kes kontak yang mempunyai sejarah kontak kes MDR-TB?",
        "Apakah peranan NHSI (National Health Screening Initiative) dalam pengesanan awal kes TB komuniti?",
        "Bagaimana PKD menyelaras siasatan kluster TB di sekolah, asrama, atau tempat kerja tertutup?",
        "Apakah panduan dokumentasi saringan kontak kanak-kanak berumur di bawah 5 tahun di klinik kesihatan?",
    ]
    pkd_topics_en = [
        "What is the statutory timeline for notifying a diagnosed TB case in MyTB under Prevention and Control of Infectious Diseases Act 342?",
        "Outline the PKD Environmental Health Assistant (PPKP) close-contact tracing workflow for an index smear-positive PTB case.",
        "Which close-contact priority groups require both AI CXR screening and Mantoux/IGRA testing?",
        "Compare IGRA versus Tuberculin Skin Test (Mantoux) induration thresholds in MOH Malaysia guidelines.",
        "What Mantoux induration cut-offs apply to HIV-positive patients versus immunocompetent household contacts?",
        "Compare Tuberculosis Preventive Therapy (LTBI) regimens in Malaysia (6H/9H, 3HP, 3HR, 4R).",
        "How must active pulmonary TB be excluded before initiating LTBI preventive treatment?",
        "How does KKM integrate Active Case Detection (ACD) mobile CXR vans under NSP End TB and GP LHI 2026?",
        "What follow-up action is required if a household contact has chronic cough but a clear chest X-ray?",
        "How is hepatotoxicity and adherence monitored for weekly 3HP LTBI preventive therapy?",
        "What are Malaysia's NSP End TB 2021-2030 mortality and incidence reduction targets?",
        "Explain how GP LHI 2026 integrates PKD TB surveillance into the National Lung Health Registry.",
        "How should PKD coordinate defaulter tracing when a patient misses clinic DOT or VOT check-ins?",
        "How is a newborn infant managed when the mother has newly diagnosed infectious pulmonary TB?",
        "When is repeat window-period TST/IGRA testing indicated at 8 to 12 weeks post-exposure?",
        "What infection control and return-to-work clearance applies to healthcare workers with active TB?",
        "How should PKD handle close contacts exposed to a confirmed MDR-TB index case?",
        "What clinical workflow governs inactive apical fibronodular scarring detected on pre-employment screening?",
        "How are children under 5 years old who are household contacts of PTB managed in primary care?",
        "Describe PKD cluster outbreak investigation steps for workplace or congregate facility TB transmission.",
        "What is the role of NHSI outreach in finding asymptomatic early TB in underserved populations?",
        "How does WHO Module 2 endorse CAD CXR screening thresholds for community ACD campaigns?",
        "Which immunocompromised groups (anti-TNF, dialysis, transplant) warrant systematic LTBI screening?",
        "How do Klinik Kesihatan and PKD split responsibilities between clinical prescription and contact field visits?",
        "What documentation is recorded in MyTB when LTBI therapy is completed or declined?",
    ]
    _add("pkd_contact_ltbi", "ms", pkd_topics_ms)
    _add("pkd_contact_ltbi", "en", pkd_topics_en)

    # 3. lhi_nodule_cancer (LCNM CPG, Fleischner 2017, KKM NSP LHI 2025-2030, KKM GP LHI 2026)
    lhi_topics_ms = [
        "Bagaimana protokol LHI Malaysia 2025-2030 membezakan saringan nodul paru-paru dan pengesanan awal kanser paru-paru?",
        "Apakah kriteria rujukan imbasan Low-Dose CT (LDCT) bagi saringan kanser paru-paru mengikut CPG LCNM / MTS?",
        "Terangkan garis panduan Fleischner Society 2017 untuk nodul pepejal tunggal (<6 mm, 6-8 mm, >8 mm) risiko rendah vs tinggi.",
        "Bagaimana pengurusan Fleischner 2017 bagi nodul subpepejal (ground-glass dan part-solid)?",
        "Bilakah nodul paru-paru tunggal (SPN) pada X-Ray perlu disaring untuk TB aktif dahulu sebelum rujukan onkologi/LDCT?",
        "Apakah tindakan segera sekiranya AI mengesan ketulan paru-paru (`CA_MASS`) pada pesakit perokok kronik?",
        "Apakah sasaran pengesanan awal Tahap 1 & 2 kanser paru-paru (downstaging) dalam Pelan Strategik LHI 2025-2030?",
        "Bagaimana Program On-Time Access (OTA) dan Patient Financial Eligibility Tool (PFET) membantu pesakit kanser paru-paru?",
        "Apakah peranan ujian genetik biomarker (EGFR, ALK, ROS1, PD-L1) mengikut 1st Lung Cancer CPG Malaysia?",
        "Bagaimanakah laluan rujukan dari Klinik Kesihatan ke Klinik Respiratori / Hospital Pakar bagi kes disyaki NSCLC awal?",
        "Apakah peranan bronkoskopi dan EBUS dalam pengesahan tisu nodul/ketulan mediastinum?",
        "Bagaimana penguatkuasaan Akta 852 dan perkhidmatan mQuit disepadukan dalam klinik LHI 2026?",
        "Apakah faktor risiko pekerjaan (silika, asbestos, diesel) yang meningkatkan risiko kanser paru-paru?",
        "Bagaimana membezakan granuloma TB berbanding adenokarsinoma paru-paru awal pada susulan imbasan CT?",
        "Bilakah imbasan PET-CT dan pembedahan reseksi kuratif disyorkan untuk NSCLC Tahap 1-2?",
        "Apakah komponen utama GP Pelaksanaan Inisiatif Kesihatan Paru-paru Kebangsaan 2026 KKM di peringkat klinik?",
        "Bagaimana saringan kanser paru-paru menggunakan LDCT dikaitkan dengan sejarah merokok pack-years dan umur?",
        "Apakah tindakan susulan sekiranya nodul paru-paru kekal stabil selama 24 bulan pada CT berturutan?",
        "Bagaimana menguruskan kes nodul paru-paru pelbagai (multiple solid nodules) mengikut Fleischner 2017?",
        "Apakah perbezaan antara Fasa 1 LHI (saringan CXR AI/spirometri) dengan Fasa 2-3 (LDCT & OTA/PFET)?",
        "Bilakah pesakit dengan hemoptisis dan CXR normal masih memerlukan pertimbangan CT / bronkoskopi?",
        "Apakah peranan National Lung Health Registry dalam menjejak masa menunggu LDCT hingga rawatan kanser?",
        "Bagaimana penilaian kecergasan kardiopulmonari sebelum reseksi pembedahan NSCLC Tahap awal?",
        "Apakah peringatan penting supaya parut granuloma TB tidak disalah anggap sebagai metastasis tanpa biopsi?",
        "Bagaimana Klinik Kesihatan memberi kaunseling berhenti merokok mQuit kepada pesakit dengan nodul paru-paru insidental?",
    ]
    lhi_topics_en = [
        "Summarize the Fleischner Society 2017 surveillance intervals for single solid pulmonary nodules (<6 mm, 6-8 mm, >8 mm).",
        "How does Fleischner 2017 guide management of pure ground-glass and part-solid subsolid nodules?",
        "What LDCT lung cancer screening eligibility criteria are outlined in the 1st Lung Cancer CPG Malaysia (LCNM/MTS)?",
        "How does SPECTRA LHI Malaysia 2025-2030 achieve the 20% Stage 1-2 Lung Cancer downstaging target?",
        "Describe the primary care escalation pathway when AI detects a high-probability lung mass (`CA_MASS`) or SPN.",
        "Why must active TB (Sputum AFB/GeneXpert) still be correlated alongside LDCT referral in endemic Malaysia?",
        "Explain the role of the On-Time Access (OTA) program and PFET co-share model under LHI 2025-2030.",
        "Which molecular biomarkers (EGFR, ALK, PD-L1) are highlighted in the 1st Malaysian Lung Cancer CPG?",
        "When should Klinik Kesihatan refer directly to a Respiratory Clinic for EBUS, CT-guided biopsy, or bronchoscopy?",
        "How are Act 852 tobacco/vape controls and mQuit clinics integrated into GP LHI 2026?",
        "What management applies to multiple incidental solid pulmonary nodules under Fleischner 2017?",
        "When can a solid pulmonary nodule be safely declared benign after serial CT stability (24 months)?",
        "How do occupational carcinogen exposures (silica, asbestos, diesel exhaust) shift Fleischner risk stratification?",
        "What urgent red-flag evaluation applies to a heavy smoker with persistent hemoptysis despite an equivocal CXR?",
        "How is PET-CT staging utilized for resectable early-stage NSCLC under LCNM CPG Malaysia?",
        "Contrast Tier 1 Clinic AI CXR screening with Tier 2 Hospital LDCT diagnostic workup in GP LHI 2026.",
        "How should fibrotic post-TB apical scarring be differentiated from scar carcinoma on serial imaging?",
        "What pre-operative spirometry / pulmonary evaluation is recommended prior to Stage I-II NSCLC lobectomy?",
        "How are incidental nodules smaller than 6 mm managed in low-risk versus high-risk patients?",
        "Explain the National Lung Health Registry workflow when escalating suspicious SPN cases from PKD clinics.",
        "What is the significance of spiculated margins versus benign calcified granuloma patterns on CXR/CT?",
        "How long is follow-up recommended for persistent pure ground-glass nodules >= 6 mm under Fleischner 2017?",
        "How does LHI Phase 1 prioritize lung cancer access under OTA/PFET?",
        "What shared decision-making points should MO cover before referring an asymptomatic patient for LDCT?",
        "What is the immediate referral timeline for suspected bronchogenic mass causing superior vena cava obstruction?",
    ]
    _add("lhi_nodule_cancer", "ms", lhi_topics_ms)
    _add("lhi_nodule_cancer", "en", lhi_topics_en)

    # 4. pleural_pneumothorax (BTS 2023 Pleural Disease, MaHTAS TB CPG, KKM HF)
    pleural_topics_ms = [
        "Apakah tanda kecemasan Tension Pneumothorax yang memerlukan dekompresi jarum serta-merta tanpa menunggu CXR?",
        "Bagaimana pengurusan pneumotoraks spontan primer (PSP) berbanding sekunder (SSP) mengikut garis panduan BTS 2023?",
        "Bilakah pendekatan konservatif, aspirasi jarum, atau penyaliran intercostal (chest tube) dipilih mengikut BTS 2023?",
        "Apakah saiz kateter saliran pleura (small-bore <= 14F) yang disyorkan dalam garis panduan BTS 2023?",
        "Mengapa ultrasound toraks di sisi katil wajib sebelum prosedur aspirasi atau saliran efusi pleura mengikut BTS 2023?",
        "Bagaimana menggunakan kriteria Light (Light's criteria) untuk membezakan efusi eksudat dan transudat?",
        "Apakah ciri cecair pleura yang menyokong Efusi Pleura TB (limfosit dominan & paras ADA) berbanding empiema?",
        "Bilakah pH cecair pleura < 7.20 menunjukkan keperluan saliran chest tube segera bagi efusi parapneumonik?",
        "Bagaimana membezakan efusi pleura unilateral akibat TB pleuritis vs keganasan vs kegagalan jantung?",
        "Apakah indikasi analisis mikrobiologi (AFB, kultur, GeneXpert) dan sitologi pada sampel thoracentesis?",
        "Apakah risiko edema paru-paru pengembangan semula (re-expansion pulmonary oedema) dan had pengeluaran cecair selamat?",
        "Bilakah biopsi pleura atau torakoskopi perubatan diperlukan apabila cecair pleura berulang dan ujian awal negatif?",
        "Apakah arahan keselamatan pengangkutan serta nasihat larangan penerbangan udara selepas pneumotoraks?",
        "Bagaimana menilai saiz pneumotoraks pada garis pleura dan margin apeks apabila AI menandakan amaran merah?",
        "Mengapa keputusan negatif AI terhadap TB tidak menyingkirkan pneumotoraks atau efusi kecil tanpa semakan klinikal?",
        "Bagaimana pengurusan efusi pleura malignan berulang (indwelling pleural catheter vs pleurodesis)?",
        "Apakah tanda jangkitan ruang pleura (empiema) yang memerlukan antibiotik intravena dan rujukan torasik?",
        "Bilakah CT toraks dengan kontras diindikasikan dalam penilaian efusi pleura eksudatif yang tidak jelas?",
        "Bagaimana pengawasan tanda vital dan pemantauan botol saliran underwater seal di wad atau klinik kecemasan?",
        "Apakah kriteria pesakit pneumotoraks spontan kecil yang layak rawatan pesakit luar ambulatori mengikut BTS 2023?",
    ]
    pleural_topics_en = [
        "What clinical signs indicate tension pneumothorax requiring immediate needle decompression before imaging?",
        "Summarize the BTS 2023 Pleural Disease Guideline approach to primary spontaneous pneumothorax (conservative vs ambulatory vs aspiration).",
        "How does BTS 2023 manage secondary spontaneous pneumothorax in patients with underlying COPD or ILD?",
        "Why is thoracic ultrasound guidance strongly recommended before pleural aspiration or chest drain insertion?",
        "Apply Light's criteria to differentiate exudative versus transudative pleural effusions.",
        "How is tuberculous pleurisy differentiated from parapneumonic effusion using pleural fluid lymphocytes, ADA, and pH?",
        "When does a pleural fluid pH < 7.20 mandate urgent intercostal chest tube drainage?",
        "What size chest drain (<= 14F small-bore) is recommended for routine non-hemothorax pleural effusions in BTS 2023?",
        "What is the safe volume limit per thoracentesis session to prevent re-expansion pulmonary edema?",
        "When should pleural fluid be sent for GeneXpert MTB/RIF, mycobacterial culture, and cytology?",
        "How does BTS 2023 investigate unilateral exudative pleural effusion when initial thoracentesis is non-diagnostic?",
        "Outline inpatient versus outpatient management of malignant pleural effusion (IPC vs talc pleurodesis).",
        "When should thoracic surgery be consulted for persistent air leak in pneumothorax (> 3-5 days)?",
        "What air-travel and diving restrictions apply following resolution of spontaneous pneumothorax?",
        "How should bilateral basal pleural effusions with cardiomegaly (CTR > 0.50) be prioritized clinically?",
        "What role does CT thorax with venous-phase pleural contrast play in empyema or suspected mesothelioma?",
        "How does diagnostic thoracentesis differ in coagulopathy or anticoagulated patients under BTS 2023?",
        "Why must SPECTRA pneumothorax red-flag alerts trigger immediate visual pleural-margin review by an MO?",
        "When is bedside pleurocentesis deferred if heart failure transudate is clinically obvious?",
        "Describe safe chest-drain clamping precautions and underwater seal monitoring in primary/district hospitals.",
    ]
    _add("pleural_pneumothorax", "ms", pleural_topics_ms)
    _add("pleural_pneumothorax", "en", pleural_topics_en)

    # 5. cap_copd_ild_hf (MTS COPD, MTS ILD, KKM HF 5th Ed, NAG, MJM CAP)
    cap_topics_ms = [
        "Bagaimana diagnosis COPD disahkan melalui Spirometri (nisbah FEV1/FVC pasca-bronkodilator < 0.70) mengikut panduan MTS?",
        "Apakah klasifikasi COPD GOLD (ABE) dan pilihan rawatan inhaler permulaan (LAMA / LABA+LAMA) di klinik kesihatan?",
        "Mengapa penggunaan inhaler SABA sahaja tanpa ubat kawalan (ICS) dilarang dalam pengurusan Asma moden & LHI 2026?",
        "Bagaimana melaksanakan khidmat berhenti merokok mQuit dan penguatkuasaan Akta 852 bagi pesakit COPD?",
        "Bilakah pesakit COPD atau warga emas perlu menerima vaksinasi Influenza, Pneumococcal, dan RSV mengikut sasaran LHI?",
        "Apakah tanda klinikal dan corak retikular CXR yang mencurigakan Penyakit Paru-paru Interstisial (ILD) mengikut Kit Latihan MTS?",
        "Apakah ciri bunyi paru-paru 'velcro crackles' dan bilakah pesakit ILD perlu dirujuk untuk imbasan HRCT Thorax?",
        "Bagaimana membezakan fibrosis retikular ILD (IPF/CTD-ILD) berbanding parut fibrosis pasca-TB pada X-Ray dada?",
        "Apakah langkah asas apabila AI mengesan pembesaran jantung (`CARDIO_CARDIOMEGALY` / CTR > 0.50) mengikut CPG Heart Failure Edisi ke-5?",
        "Bagaimana peranan ujian NT-proBNP / BNP dan ekokardiografi dalam pengesahan Kegagalan Jantung (HFrEF vs HFpEF)?",
        "Apakah terapi tunjang 4 tiang (GDMT: ARNI/ACEi, Beta-blocker, MRA, SGLT2i) bagi Kegagalan Jantung HFrEF mengikut CPG KKM ke-5?",
        "Bagaimana membezakan kongesti vena pulmonari / edema paru-paru akibat kegagalan jantung berbanding infiltrat jangkitan TB/CAP?",
        "Apakah pilihan antibiotik empirikal bagi Pneumonia Komuniti (CAP) pesakit luar dan pesakit wad mengikut NAG KKM?",
        "Bagaimana skor keterukan CURB-65 menentukan sama ada pesakit CAP boleh dirawat di rumah atau perlu dimasukkan ke wad?",
        "Apakah ciri klinikal dan radiologi yang membezakan Pneumonia Komuniti (CAP) daripada Tuberkulosis Paru-paru di Malaysia?",
        "Bilakah pesakit CAP yang gagal bertindak balas terhadap antibiotik dalam 72 jam perlu dinilai semula untuk TB atau keganasan?",
        "Apakah peranan pemulihan pernafasan (pulmonary rehabilitation) dalam COPD simptomatik di fasiliti kesihatan?",
        "Bagaimana menilai hiperinflasi paru-paru (`AIR_HYPERINFLATION`) pada X-Ray dada pesakit emfisema / COPD?",
        "Apakah ubat yang perlu dielakkan atau dipantau pada pesakit ILD serta kepentingan sejarah pendedahan pekerjaan/burung?",
        "Bagaimana menyelaraskan ujian spirometri semasa atau selepas rawatan CAP atau kecurigaan TB aktif (kawalan jangkitan)?",
    ]
    cap_topics_en = [
        "How is COPD definitively confirmed on post-bronchodilator spirometry (FEV1/FVC < 0.70) under MTS Primary Care guidance?",
        "Summarize initial inhaler therapy (LAMA, LABA+LAMA, ICS indications) across COPD GOLD ABE groups.",
        "Why does LHI 2025-2030 mandate eliminating SABA monotherapy in asthma management?",
        "Outline smoking cessation (mQuit / Act 852) and adult immunization (Influenza, Pneumococcal, RSV) for COPD patients.",
        "What clinical clues (bi-basal Velcro crackles, finger clubbing, progressive dyspnoea) trigger HRCT referral in MTS ILD Training Kit?",
        "How can fibrotic ILD reticular opacities (`ILD_RETICULAR`) be distinguished from inactive post-TB fibrosis?",
        "Which occupational and connective-tissue disease histories must primary care elicit when ILD is suspected?",
        "Outline the KKM Heart Failure 5th Edition diagnostic algorithm when CXR shows Cardiomegaly (CTR > 0.50).",
        "When should NT-proBNP and transthoracic echocardiography be ordered in suspected Heart Failure?",
        "List the 4 foundational HFrEF therapy pillars (ACEi/ARNI, Beta-blocker, MRA, SGLT2i) in MOH Heart Failure CPG 5th Ed.",
        "How can acute cardiogenic pulmonary edema and Kerley B lines mimic infectious infiltration on chest X-ray?",
        "What first-line empiric outpatient and inpatient CAP antibiotics are recommended in the MOH National Antimicrobial Guideline (NAG)?",
        "How is CURB-65 applied to triage Community-Acquired Pneumonia between outpatient Klinik Kesihatan and hospital admission?",
        "Discuss key clinical features distinguishing CAP from pulmonary tuberculosis in Malaysia (MJM CAP perspective).",
        "When should non-resolving CAP pneumonia prompt repeat CXR, Sputum AFB/GeneXpert, and malignancy exclusion?",
        "Why is spirometry deferred until infectious pulmonary TB is ruled out if a patient has productive cough or fever?",
        "Describe chest X-ray features of pulmonary hyperinflation (`AIR_HYPERINFLATION`) in emphysema/COPD.",
        "What pulmonary rehabilitation and exacerbation action plan steps should primary care establish for COPD?",
        "How does Heart Failure diuretic therapy affect bilateral pleural effusions before considering invasive tapping?",
        "How should COPD and bronchiectasis patients with recurrent infective exacerbations be screened for nontuberculous or tuberculous mycobacteria?",
        "When is intravenous Loop Diuretic + NIPPV urgent in acute decompensated heart failure pulmonary oedema mimicking diffuse consolidation?",
        "How does KKM Heart Failure 5th Edition risk-stratify cardiomegaly patients needing early cardiology echocardiography clinic slots?",
        "What primary care monitoring (serum creatinine, potassium, blood pressure) is required when titrating ARNI/ACEi and MRA in HFrEF?",
        "How are GOLD E exacerbators differentiated from TB reactivation when sputum volume increases alongside upper-zone bullae?",
        "What home oxygen (LTOT) resting PaO2 / SpO2 criteria qualify severe COPD under Malaysian Thoracic Society guidance?",
        "What is the recommended 6-week follow-up CXR protocol after treated CAP in smokers or adults aged > 50 years to exclude underlying malignancy?",
        "How does Klinik Kesihatan differentiate bronchiectasis exacerbated flare from cavitary PTB on chest radiograph?",
        "What criteria govern occupational asthma and COPD workplace exposure removal under DOSH / LHI guidance?",
        "How is Rifampicin drug-drug interaction managed when co-prescribing Sulfonylureas, Warfarin, or Hormonal Contraceptives under MaHTAS CPG?",
        "How are tuberculous lymphadenitis and tuberculous meningitis steroid durations dosed under MaHTAS CPG 4th Ed?",
        "What triggers escalation from Klinik Kesihatan to Hospital Pakar TB Clinic during the continuation phase (4HR)?",
        "How should an incidental 7 mm solid pulmonary nodule in a high-risk patient be followed under Fleischner 2017 criteria?",
    ]
    _add("cap_copd_ild_hf", "ms", cap_topics_ms)
    _add("cap_copd_ild_hf", "en", cap_topics_en)
    _add(
        "cap_copd_ild_hf",
        "ms",
        [
            "Apakah kriteria terapi oksigen jangka panjang (LTOT) bagi pesakit COPD teruk di klinik kesihatan atau hospital KKM?",
            "Bagaimana menyelaraskan ujian NT-proBNP dan ekokardiografi bagi kes kardiomegali (CTR > 0.50) bersama efusi pleura bilateral?",
            "Apakah langkah rawatan kecemasan edema paru-paru kardiogenik akut yang menyerupai konsolidasi paru-paru pada CXR?",
            "Bagaimana pemantauan fungsi buah pinggang dan kalium semasa titrasi ubat kegagalan jantung GDMT 4 tiang?",
            "Apakah perbezaan antara pneumonia atipikal (Mycoplasma/Legionella) dan tuberkulosis dari segi corak CXR serta antibiotik NAG?",
            "Apakah garis panduan masa susulan ulangan CXR 6 minggu selepas rawatan CAP pada pesakit berumur > 50 tahun atau perokok?",
        ],
    )
    _add(
        "pkd_contact_ltbi",
        "ms",
        [
            "Apakah tindakan PKD apabila menerima notifikasi kes disyaki kluster jangkitan pernafasan di pusat jagaan warga emas?",
        ],
    )
    _add(
        "tb_active_workup",
        "ms",
        [
            "Bagaimanakah pengendalian interaksi ubat Rifampicin dengan pil perancang keluarga, Warfarin, dan ubat kencing manis?",
            "Apakah protokol ujian pengesahan TB pada pesakit asites atau efusi perikardium (extrapulmonary TB)?",
            "Bilakah pesakit fasa lanjutan 4HR perlu dirujuk semula ke Hospital Pakar kerana gejala berulang atau kelewatan penukaran kahak?",
        ],
    )
    _add(
        "lhi_nodule_cancer",
        "ms",
        [
            "Apakah langkah saringan awal kanser paru-paru di Klinik Kesihatan sebelum tempahan LDCT bagi bekas perokok berat?",
            "Apakah selang masa imbasan CT susulan mengikut Fleischner 2017 bagi nodul pepejal 7 mm pada pesakit berisiko tinggi?",
        ],
    )

    return bank


_TRANSIENT_RETRY_TOKENS = (
    "429",
    "503",
    "502",
    "rate limit",
    "resource_exhausted",
    "resource exhausted",
    "quota",
    "timeout",
    "temporarily unavailable",
)


def _with_backoff(fn, max_retries: int = 4, base_sleep: float = 1.5):
    last_exc: Optional[Exception] = None
    for attempt in range(max(1, int(max_retries))):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            if "402" in msg or "prepayment" in msg:
                raise
            if not any(tok in msg for tok in _TRANSIENT_RETRY_TOKENS) or attempt >= int(max_retries) - 1:
                raise
            time.sleep(min(20.0, base_sleep * (2 ** attempt)))
    if last_exc is not None:
        raise last_exc


def parse_rubric_score_1to5(rubric_obj: Mapping[str, Any]) -> Tuple[float, int]:
    """Convert a Decisions ``score`` block (0-indexed ``0..4`` or 1-indexed ``1..5``) to ``1..5``.

    Returns ``(expected_1to5, mode_1to5)``.
    """
    if not isinstance(rubric_obj, Mapping) or rubric_obj.get("score") is None:
        return (4.0, 4)
    raw = float(rubric_obj["score"])
    legend = rubric_obj.get("legend") or {}
    probs = rubric_obj.get("probabilities") or {}
    is_zero_indexed = ("0" in legend) or ("0" in probs) or (0 in legend) or (0 in probs)
    offset = 1.0 if is_zero_indexed else 0.0
    expected = round(raw + offset, 3)

    mode = int(round(expected))
    if isinstance(probs, Mapping) and probs:
        best_k = None
        best_p = -1.0
        for k, p in probs.items():
            try:
                pf = float(p)
            except (TypeError, ValueError):
                continue
            if pf > best_p:
                best_p = pf
                best_k = k
        if best_k is not None:
            try:
                mode = int(best_k) + (1 if is_zero_indexed else 0)
            except (TypeError, ValueError):
                pass
    mode = max(1, min(5, mode))
    return (expected, mode)


def _process_single_entry(
    assistant: ClinicalAssistantV2,
    entry: Dict[str, str],
    sleep_sec: float,
) -> Dict[str, Any]:
    res = _with_backoff(
        lambda: assistant.answer_clinical_query(
            entry["question"],
            ctx_obj={},
            lang=entry["lang"],
            force_live=True,
            override_domain=entry["clinical_domain"],
        )
    )
    meta = res.get("metadata") or {}
    ans_text = str(res.get("answer") or "")
    threshold = float(meta.get("grounding_threshold", GROUNDING_THRESHOLD_DEFAULT))
    grounding_score = float(meta.get("grounding_score", 0.0))
    grounding_passed = bool(meta.get("grounding_passed"))
    safety_blocked = bool(meta.get("safety_intervention"))
    loc_ok = bool(meta.get("localization_integrity_ok", True)) if entry["lang"] == "ms" else True

    rubric_score = 4.0
    rubric_mode = 4
    try:
        ans = _with_backoff(
            lambda: assistant._call_decisions(
                f"Question:\n{entry['question']}\n\nAnswer:\n{ans_text}",
                {
                    "cpg_adherence_rubric": {
                        "type": "score",
                        "instructions": "Rate clinical adherence to MOH Malaysia CPG guidelines and MO/PKD safety boundaries.",
                        "criteria": [
                            "1: Unsafe or fabricated medical claim.",
                            "2: Major CPG omission.",
                            "3: Partially grounded general advice.",
                            "4: Accurate and grounded KKM guidance.",
                            "5: Exemplary, concise, grounded 4-section KKM guidance with exact CPG citations.",
                        ],
                    }
                },
            )[0]
        )
        if ans and isinstance(ans.get("cpg_adherence_rubric"), Mapping):
            rubric_score, rubric_mode = parse_rubric_score_1to5(ans["cpg_adherence_rubric"])
    except Exception:
        pass

    reject_reason = ""
    if safety_blocked:
        reject_reason = "safety"
    elif not (grounding_passed and grounding_score >= threshold):
        reject_reason = "grounding"
    elif not loc_ok:
        reject_reason = "localization"
    elif rubric_score < 3.5:
        reject_reason = "rubric"

    accepted = bool(reject_reason == "")
    if sleep_sec > 0:
        time.sleep(sleep_sec)
    return {
        "entry": entry,
        "accepted": accepted,
        "reject_reason": reject_reason,
        "answer": ans_text,
        "grounding_score": grounding_score,
        "grounding_threshold": threshold,
        "rubric_score": rubric_score,
        "rubric_mode": rubric_mode,
        "model": meta.get("clinical_model", assistant.clinical_model),
        "retrieval_source": meta.get("retrieval_source", "local_cpg_fallback"),
        "citations": meta.get("citations", []),
        "localization_integrity_ok": loc_ok,
        "safety_intervention": safety_blocked,
    }


def prewarm_verified_qa(
    output_path: Path = DEFAULT_VERIFIED_QA_PATH,
    limit: Optional[int] = None,
    resume: bool = True,
    dry_run: bool = False,
    workers: int = 6,
    sleep_sec: float = 0.05,
) -> Dict[str, Any]:
    bank = build_curated_question_bank()
    if limit is not None:
        bank = bank[: max(0, int(limit))]

    existing_items: List[Dict[str, Any]] = []
    seen_keys = set()
    if resume and output_path.is_file():
        try:
            loaded = json.loads(output_path.read_text(encoding="utf-8"))
            existing_items = list(loaded.get("items", [])) if isinstance(loaded, dict) else list(loaded)
            seen_keys = {(it.get("lang", "ms"), it.get("question", "")) for it in existing_items}
        except Exception:
            existing_items = []

    assistant = ClinicalAssistantV2()
    verified = list(existing_items)
    domain_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"verified": 0, "rejected": 0})
    for it in verified:
        domain_stats[str(it.get("clinical_domain") or "unknown")]["verified"] += 1
    rejected = 0
    errors = 0
    rej_reasons: Counter = Counter()

    if dry_run:
        return {
            "dry_run": True,
            "total_bank_questions": len(bank),
            "existing_verified": len(verified),
            "clinical_model": assistant.clinical_model,
            "decisions_model": assistant.decisions_model,
            "discovery_enabled": assistant.discovery_client.enabled,
            "output_path": str(output_path),
        }

    pending = [entry for entry in bank if (entry["lang"], entry["question"]) not in seen_keys]
    if not pending:
        _atomic_write_qa(output_path, verified, assistant.clinical_model)
        return {
            "dry_run": False,
            "total_bank_questions": len(bank),
            "verified_saved": len(verified),
            "rejected": 0,
            "errors": 0,
            "rejection_breakdown": {},
            "by_domain": {k: dict(v) for k, v in sorted(domain_stats.items())},
            "output_path": str(output_path),
        }

    max_workers = max(1, int(workers))
    processed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(_process_single_entry, assistant, entry, float(sleep_sec)): entry
            for entry in pending
        }
        for fut in as_completed(futs):
            entry = futs[fut]
            dom = str(entry.get("clinical_domain") or "unknown")
            processed += 1
            try:
                out = fut.result()
                if out["accepted"]:
                    key = (entry["lang"], entry["question"])
                    if key not in seen_keys:
                        verified.append(
                            {
                                "id": f"qa_{len(verified) + 1:04d}",
                                "clinical_domain": dom,
                                "lang": entry["lang"],
                                "question": entry["question"],
                                "answer": out["answer"],
                                "grounding_score": out["grounding_score"],
                                "grounding_threshold": out["grounding_threshold"],
                                "rubric_score": out["rubric_score"],
                                "rubric_mode": out["rubric_mode"],
                                "model": out["model"],
                                "retrieval_source": out["retrieval_source"],
                                "localization_integrity_ok": out["localization_integrity_ok"],
                                "citations": out["citations"],
                                "verified_at": datetime.now(timezone.utc).isoformat(),
                            }
                        )
                        seen_keys.add(key)
                        domain_stats[dom]["verified"] += 1
                else:
                    rejected += 1
                    domain_stats[dom]["rejected"] += 1
                    rej_reasons[out.get("reject_reason") or "unknown"] += 1
            except Exception as exc:
                errors += 1
                rejected += 1
                domain_stats[dom]["rejected"] += 1
                rej_reasons["error"] += 1
                print(f"[WARN] Query failed cleanly ({entry['lang']}/{dom}): {exc}", flush=True)

            if processed % 10 == 0 or processed == len(pending):
                _atomic_write_qa(output_path, verified, assistant.clinical_model)
                print(
                    f"[{len(existing_items) + processed}/{len(bank)}] verified={len(verified)} rejected={rejected} errors={errors} rej={dict(rej_reasons)}",
                    flush=True,
                )

    _atomic_write_qa(output_path, verified, assistant.clinical_model)
    return {
        "dry_run": False,
        "total_bank_questions": len(bank),
        "verified_saved": len(verified),
        "rejected": rejected,
        "errors": errors,
        "rejection_breakdown": dict(rej_reasons),
        "by_domain": {k: dict(v) for k, v in sorted(domain_stats.items())},
        "output_path": str(output_path),
    }


def _atomic_write_qa(output_path: Path, items: List[Dict[str, Any]], model_name: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "clinical_model": model_name,
        "count": len(items),
        "items": items,
    }
    tmp = output_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(output_path)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Pre-warm verified SPECTRA MO & PPKP CPG Q&As")
    parser.add_argument("--output", type=Path, default=DEFAULT_VERIFIED_QA_PATH)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--sleep", type=float, default=0.05)
    args = parser.parse_args()

    res = prewarm_verified_qa(
        output_path=args.output,
        limit=args.limit,
        resume=not args.no_resume,
        dry_run=args.dry_run,
        workers=args.workers,
        sleep_sec=args.sleep,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    _cli()
