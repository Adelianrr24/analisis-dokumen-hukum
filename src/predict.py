"""
predict_pdf.py
==============
Menguji dokumen Perda baru (format PDF) menggunakan model IndoBERT
yang telah di-fine-tune. Pipeline lengkap:

  PDF → Tahap 1 Ekstraksi → Tahap 2 Cleaning → Tahap 3 Normalisasi
      → Tahap 4 Segmentasi → Tahap 5 Chunking → Inferensi NER
      → Tampilkan & simpan entitas terdeteksi

Penggunaan
----------
  python predict_pdf.py --pdf perda.pdf --model model_ner/model_terbaik
  python predict_pdf.py --pdf perda.pdf --model model_ner/model_terbaik --output hasil_ner
"""

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import List, Dict

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification


# ===========================================================================
# KONFIGURASI LABEL
# ===========================================================================

LABEL_LIST = [
    "O",
    "B-INSTANSI", "I-INSTANSI",
    "B-PASAL",    "I-PASAL",
    "B-PERATURAN","I-PERATURAN",
]
LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID2LABEL  = {i: label for i, label in enumerate(LABEL_LIST)}

# Warna ANSI untuk tampilan terminal
WARNA = {
    "INSTANSI":  "\033[92m",   # hijau
    "PASAL":     "\033[94m",   # biru
    "PERATURAN": "\033[93m",   # kuning
    "RESET":     "\033[0m",
    "BOLD":      "\033[1m",
    "DIM":       "\033[2m",
    "HEADER":    "\033[95m",
}


# ===========================================================================
# TAHAP 1  —  EKSTRAKSI TEKS PDF
# ===========================================================================

def ekstrak_teks_pdf(path_pdf: str) -> str:
    try:
        import pdfplumber
    except ImportError:
        raise ImportError("Jalankan: pip install pdfplumber")

    print(f"\n{'='*60}")
    print("[TAHAP 1] Mengekstrak teks dari PDF...")
    print(f"          File : {path_pdf}")

    halaman_list = []
    with pdfplumber.open(path_pdf) as pdf:
        total = len(pdf.pages)
        print(f"          Total halaman : {total}")
        for i, hal in enumerate(pdf.pages, 1):
            teks = hal.extract_text()
            if teks and teks.strip():
                halaman_list.append(teks)

    teks_mentah = "\n\n".join(halaman_list)
    print(f"          Total karakter : {len(teks_mentah)}")
    return teks_mentah


# ===========================================================================
# TAHAP 2  —  TEXT CLEANING
# ===========================================================================

def bersihkan_teks(teks: str) -> str:
    print("[TAHAP 2] Membersihkan noise teks...")
    teks = re.sub(r'([A-Za-z])-\n([A-Za-z])', r'\1\2', teks)
    teks = re.sub(r'(?m)^\s*\d{1,2}\s*$', '', teks)
    teks = re.sub(r'[ \t]+', ' ', teks)
    teks = re.sub(r'\n{3,}', '\n\n', teks)
    teks = re.sub(r'(?m)^ +', '', teks)
    teks = re.sub(r'(?m) +$', '', teks)
    teks = re.sub(
        r'[^\w\s.,;:()\[\]\-/\'"!?@#%&+=<>{}|\\~`^*]', '',
        teks, flags=re.UNICODE
    )
    return teks.strip()


# ===========================================================================
# TAHAP 3  —  NORMALISASI
# ===========================================================================

def normalisasi_singkatan_hukum(teks: str) -> str:
    teks = re.sub(r'\bNo\.\s*(?=\d)', 'Nomor ', teks, flags=re.IGNORECASE)
    teks = re.sub(r'\bNo\b(?=\s+\d)',  'Nomor',  teks, flags=re.IGNORECASE)
    teks = re.sub(r'([a-z])([A-Z])', r'\1-\2', teks)
    return teks


def normalisasi_teks(teks: str) -> str:
    print("[TAHAP 3] Normalisasi penulisan elemen hukum...")
    teks = re.sub(r'\b[Bb][Aa][Bb]\b',                               'BAB',        teks)
    teks = re.sub(r'\b[Pp][Aa][Ss][Aa][Ll]\b',                       'Pasal',      teks)
    teks = re.sub(r'\b[Aa][Yy][Aa][Tt]\b',                           'ayat',       teks)
    teks = re.sub(r'\b[Mm][Ee][Nn][Ii][Mm][Bb][Aa][Nn][Gg]\b',      'Menimbang',  teks)
    teks = re.sub(r'\b[Mm][Ee][Nn][Gg][Ii][Nn][Gg][Aa][Tt]\b',      'Mengingat',  teks)
    teks = re.sub(r'\b[Mm][Ee][Mm][Uu][Tt][Uu][Ss][Kk][Aa][Nn]\b',  'Memutuskan', teks)
    teks = re.sub(r'\b[Mm][Ee][Nn][Ee][Tt][Aa][Pp][Kk][Aa][Nn]\b',  'Menetapkan', teks)
    teks = normalisasi_singkatan_hukum(teks)
    return teks


# ===========================================================================
# TAHAP 4  —  SEGMENTASI STRUKTUR
# ===========================================================================

def ekstrak_metadata_dokumen(teks: str) -> dict:
    metadata = {"jenis": "Peraturan Daerah", "instansi": None,
                "nomor": None, "tahun": None, "tentang": None}
    for baris in teks.split('\n'):
        if baris.strip():
            metadata["instansi"] = baris.strip()
            break
    cocok = re.search(r'NOMOR\s+(\d+)\s+TAHUN\s+(\d{4})', teks, re.IGNORECASE)
    if cocok:
        metadata["nomor"] = cocok.group(1)
        metadata["tahun"] = cocok.group(2)
    cocok_tentang = re.search(
        r'\bTENTANG\b\s*\n([\s\S]+?)(?:\n\nDENGAN|\n\nWALIKOTA|\nDENGAN)',
        teks, re.IGNORECASE
    )
    if cocok_tentang:
        metadata["tentang"] = re.sub(r'\s+', ' ', cocok_tentang.group(1)).strip()
    return metadata


def pisahkan_ayat(teks_pasal: str) -> List[dict]:
    pola_ayat = re.compile(r'\((\d+)\)\s*([\s\S]+?)(?=\(\d+\)|$)', re.DOTALL)
    daftar_ayat = []
    for m in pola_ayat.finditer(teks_pasal):
        isi = re.sub(r'\s+', ' ', m.group(2)).strip()
        if isi:
            daftar_ayat.append({"nomor": int(m.group(1)), "teks": isi})
    if not daftar_ayat:
        isi = re.sub(r'\s+', ' ', teks_pasal).strip()
        if isi:
            daftar_ayat.append({"nomor": 1, "teks": isi})
    return daftar_ayat


def segmentasi_struktur(teks: str) -> List[dict]:
    print("[TAHAP 4] Segmentasi struktur dokumen hukum...")
    unit_list = []

    pola_pembuka = {
        "Menimbang":  r'Menimbang\s*:([\s\S]+?)(?=Mengingat\s*:|MEMUTUSKAN|Memutuskan)',
        "Mengingat":  r'Mengingat\s*:([\s\S]+?)(?=MEMUTUSKAN|Memutuskan|Dengan\s+Persetujuan)',
        "Memutuskan": r'(?:MEMUTUSKAN|Memutuskan)\s*:([\s\S]+?)(?=BAB\s+I\b|Pasal\s+1\b)',
    }
    for nama_bagian, pola in pola_pembuka.items():
        cocok = re.search(pola, teks, re.IGNORECASE)
        if cocok:
            isi = cocok.group(1).strip()
            unit_list.append({
                "id_unit": f"PEMBUKA_{nama_bagian.upper()}",
                "zona": "PEMBUKA", "bab": None, "judul_bab": None,
                "pasal": None, "sub_bagian": nama_bagian,
                "teks": isi, "ayat": [], "nomor_pasal": 0,
            })

    pola_bab = re.compile(r'(BAB\s+[IVXLCDM]+)\n([^\n]+)', re.IGNORECASE)
    semua_bab = [
        {"posisi": m.start(), "bab": m.group(1).strip(), "judul_bab": m.group(2).strip()}
        for m in pola_bab.finditer(teks)
    ]

    def cari_bab_untuk_posisi(posisi: int):
        bab_aktif, judul_aktif = None, None
        for b in semua_bab:
            if b["posisi"] <= posisi:
                bab_aktif, judul_aktif = b["bab"], b["judul_bab"]
            else:
                break
        return bab_aktif, judul_aktif

    pola_pasal = re.compile(
        r'(Pasal\s+(\d+))\n([\s\S]+?)(?=\nPasal\s+\d+|\nBAB\s+[IVXLCDM]+|$)',
        re.IGNORECASE
    )
    for m in pola_pasal.finditer(teks):
        header_pasal = m.group(1).strip()
        nomor_pasal  = int(m.group(2))
        isi_pasal    = m.group(3).strip()
        isi_pasal    = re.sub(r'\nBAB\s+[IVXLCDM]+\s*$', '', isi_pasal).strip()
        isi_pasal    = re.sub(r'Ditetapkan di[\s\S]+', '', isi_pasal, flags=re.IGNORECASE).strip()
        bab, judul_bab = cari_bab_untuk_posisi(m.start())
        ayat_list    = pisahkan_ayat(isi_pasal)
        teks_lengkap = header_pasal + "\n" + isi_pasal
        unit_list.append({
            "id_unit": f"PASAL_{nomor_pasal:03d}", "zona": "ISI",
            "bab": bab, "judul_bab": judul_bab, "pasal": header_pasal,
            "nomor_pasal": nomor_pasal, "sub_bagian": None,
            "ayat": ayat_list, "teks": teks_lengkap,
        })

    cocok_penutup = re.search(r'(Ditetapkan di[\s\S]+)', teks, re.IGNORECASE)
    if cocok_penutup:
        isi_penutup = cocok_penutup.group(1).strip()
        unit_list.append({
            "id_unit": "PENUTUP", "zona": "PENUTUP",
            "bab": None, "judul_bab": None, "pasal": None,
            "sub_bagian": "Pengesahan", "teks": isi_penutup,
            "ayat": [], "nomor_pasal": 9999,
        })

    urutan_zona = {"PEMBUKA": 0, "ISI": 1, "PENUTUP": 2}
    unit_list.sort(key=lambda u: (urutan_zona.get(u["zona"], 9), u.get("nomor_pasal", 0)))
    print(f"          Total unit ditemukan : {len(unit_list)}")
    return unit_list


# ===========================================================================
# TAHAP 5  —  DOCUMENT CHUNKING
# ===========================================================================

MAKS_TOKEN   = 380
OVERLAP_KATA = 60


def bersihkan_teks_chunk(teks: str) -> str:
    teks = re.sub(r'\s+', ' ', teks).strip()
    teks = re.sub(r'\.\s+', '.\n', teks)
    return teks.strip()


def potong_di_batas_kalimat(teks: str, maks_kata: int) -> str:
    kata = teks.split()
    if len(kata) <= maks_kata:
        return teks
    teks_potong = " ".join(kata[:maks_kata])
    pos_titik   = teks_potong.rfind('.')
    if pos_titik > len(teks_potong) * 0.65:
        return teks_potong[:pos_titik + 1].strip()
    return teks_potong.strip()


def _buat_objek_chunk(nomor_global, unit, teks, metadata, nomor_perda, nomor_dalam_pasal):
    teks_bersih = bersihkan_teks_chunk(teks)
    return {
        "chunk_id":               f"chunk_{nomor_global:04d}",
        "nomor_urut_global":      nomor_global,
        "nomor_urut_dalam_pasal": nomor_dalam_pasal,
        "nomor_perda":            nomor_perda,
        "instansi":               metadata.get("instansi", ""),
        "tentang":                metadata.get("tentang", ""),
        "zona":                   unit.get("zona", ""),
        "bab":                    unit.get("bab") or "",
        "judul_bab":              unit.get("judul_bab") or "",
        "pasal":                  unit.get("pasal") or "",
        "sub_bagian":             unit.get("sub_bagian") or "",
        "teks":                   teks_bersih,
        "jml_token":              len(teks_bersih.split()),
    }


def _chunk_per_ayat(unit, maks_token, overlap):
    header      = unit.get("pasal", "")
    daftar_ayat = unit.get("ayat", [])
    hasil, buffer = [], []
    for ayat in daftar_ayat:
        teks_ayat = f"({ayat['nomor']}) {ayat['teks']}"
        kata_ayat = teks_ayat.split()
        if buffer and (len(buffer) + len(kata_ayat)) > maks_token:
            hasil.append(header + "\n" + " ".join(buffer))
            ov     = buffer[-overlap:] if len(buffer) > overlap else buffer[:]
            buffer = ov + kata_ayat
        else:
            buffer.extend(kata_ayat)
    if buffer:
        hasil.append(header + "\n" + " ".join(buffer))
    return hasil


def _chunk_sliding_window(teks, maks_token, overlap):
    kalimat = re.split(r'(?<=[.!?])\s+', teks)
    kata    = " ".join(kalimat).split()
    langkah = maks_token - overlap
    hasil, start = [], 0
    while start < len(kata):
        end        = min(start + maks_token, len(kata))
        teks_chunk = potong_di_batas_kalimat(" ".join(kata[start:end]), maks_token)
        hasil.append(teks_chunk)
        if end == len(kata):
            break
        start += langkah
    return hasil


def buat_chunks(unit_list, metadata, maks_token=380, overlap=60):
    print("[TAHAP 5] Document Chunking...")
    semua_chunk = []
    nomor_chunk = 0
    nomor_perda = f"No. {metadata.get('nomor','?')} Tahun {metadata.get('tahun','?')}"

    for unit in unit_list:
        if not unit.get("teks") or not unit["teks"].strip():
            continue
        jml_kata = len(unit["teks"].split())
        if jml_kata <= maks_token + 50:
            nomor_chunk += 1
            semua_chunk.append(
                _buat_objek_chunk(nomor_chunk, unit, unit["teks"], metadata, nomor_perda, 1)
            )
        else:
            if unit["zona"] == "ISI" and unit.get("ayat"):
                sub_chunks = _chunk_per_ayat(unit, maks_token, overlap)
            else:
                sub_chunks = _chunk_sliding_window(unit["teks"], maks_token, overlap)
            for idx, teks_sub in enumerate(sub_chunks, 1):
                nomor_chunk += 1
                semua_chunk.append(
                    _buat_objek_chunk(nomor_chunk, unit, teks_sub, metadata, nomor_perda, idx)
                )

    print(f"          Total chunk dihasilkan : {len(semua_chunk)}")
    return semua_chunk


# ===========================================================================
# INFERENSI NER
# ===========================================================================

def muat_model(model_dir: str):
    """Muat tokenizer dan model dari direktori model terbaik."""
    print(f"\n[MODEL] Memuat model dari : {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model     = AutoModelForTokenClassification.from_pretrained(model_dir)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"[MODEL] Device : {device}")
    return tokenizer, model, device


def prediksi_chunk(teks: str, tokenizer, model, device, threshold: float = 0.0) -> List[dict]:
    """
    Inferensi NER pada satu chunk teks.
    Mengembalikan list dict entitas: {teks, label, skor}
    """
    tokens = teks.split()
    if not tokens:
        return []

    encoding = tokenizer(
        tokens,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    encoding_pt = {k: v.to(device) for k, v in encoding.items()}

    with torch.no_grad():
        output   = model(**encoding_pt)
        logits   = output.logits[0]
        probs    = torch.softmax(logits, dim=-1)
        pred_ids = torch.argmax(logits, dim=-1).cpu().numpy()
        pred_probs = probs.cpu().numpy()

    # word_ids(): indeks kata asli untuk setiap subword
    word_ids_list = encoding.word_ids(batch_index=0)

    # Alignment: simpan prediksi pada subword PERTAMA tiap kata
    kata_label: Dict[int, str]   = {}
    kata_skor:  Dict[int, float] = {}
    for idx, word_id in enumerate(word_ids_list):
        if word_id is None:
            continue
        if word_id not in kata_label:
            kata_label[word_id] = ID2LABEL[pred_ids[idx]]
            kata_skor[word_id]  = float(pred_probs[idx][pred_ids[idx]])

    # Gabungkan token BIO → span entitas
    entitas_list = []
    i = 0
    while i < len(tokens):
        label = kata_label.get(i, "O")
        if label.startswith("B-"):
            tipe      = label[2:]
            span_kata = [tokens[i]]
            skor_list = [kata_skor.get(i, 0.0)]
            j         = i + 1
            while j < len(tokens):
                label_j = kata_label.get(j, "O")
                if label_j == f"I-{tipe}":
                    span_kata.append(tokens[j])
                    skor_list.append(kata_skor.get(j, 0.0))
                    j += 1
                else:
                    break
            teks_entitas = " ".join(span_kata)
            skor_rerata  = sum(skor_list) / len(skor_list)
            if skor_rerata >= threshold:
                entitas_list.append({
                    "teks":  teks_entitas,
                    "label": tipe,
                    "skor":  round(skor_rerata, 4),
                })
            i = j
        else:
            i += 1

    return entitas_list


def jalankan_inferensi(chunks: List[dict], tokenizer, model, device) -> Dict[str, List[dict]]:
    print(f"\n[INFERENSI] Memproses {len(chunks)} chunk...")

    semua_entitas: Dict[str, List[dict]] = defaultdict(list)
    entitas_unik:  Dict[str, set]        = defaultdict(set)

    # ── TAMBAHKAN DI SINI ────────────────────────────────────────
    THRESHOLD_SKOR = {
        "INSTANSI":  0.75,
        "PASAL":     0.70,
        "PERATURAN": 0.70,
    }
    PANJANG_MINIMUM = {
        "INSTANSI":  2,
        "PASAL":     2,
        "PERATURAN": 3,
    }
    # ─────────────────────────────────────────────────────────────

    for idx, chunk in enumerate(chunks, 1):
        teks    = re.sub(r'\n', ' ', chunk["teks"])
        entitas = prediksi_chunk(teks, tokenizer, model, device)

        for ent in entitas:
            # Normalisasi tanda baca untuk key deduplikasi
            key = re.sub(r'[^\w\s]', '', ent["teks"].lower().strip())

            # ── UBAH KONDISI INI ─────────────────────────────────
            thr      = THRESHOLD_SKOR.get(ent["label"], 0.70)
            min_kata = PANJANG_MINIMUM.get(ent["label"], 1)

            if (key
                    and key not in entitas_unik[ent["label"]]
                    and ent["skor"] >= thr                      # filter skor
                    and len(ent["teks"].split()) >= min_kata):  # filter panjang
            # ─────────────────────────────────────────────────────
                entitas_unik[ent["label"]].add(key)
                semua_entitas[ent["label"]].append({
                    "teks":     ent["teks"],
                    "skor":     ent["skor"],
                    "chunk_id": chunk["chunk_id"],
                    "pasal":    chunk.get("pasal", ""),
                    "zona":     chunk.get("zona", ""),
                    "bab":      chunk.get("bab", ""),
                })

        if idx % 10 == 0 or idx == len(chunks):
            print(f"          {idx}/{len(chunks)} chunk selesai...", end="\r")

    print()

    for tipe in semua_entitas:
        semua_entitas[tipe].sort(key=lambda x: x["skor"], reverse=True)

    return dict(semua_entitas)


# ===========================================================================
# TAMPILKAN & SIMPAN HASIL
# ===========================================================================

def tampilkan_hasil(
    entitas_per_tipe: Dict[str, List[dict]],
    metadata: dict,
    total_chunk: int,
):
    """Tampilkan ringkasan entitas ke terminal dengan warna ANSI."""
    B  = WARNA["BOLD"]
    R  = WARNA["RESET"]
    H  = WARNA["HEADER"]
    DM = WARNA["DIM"]

    print(f"\n{H}{'='*60}{R}")
    print(f"{H}{B}  HASIL INFERENSI NER  —  PERDA{R}")
    print(f"{H}{'='*60}{R}")
    if metadata.get("instansi"):
        print(f"  Instansi   : {B}{metadata['instansi']}{R}")
    if metadata.get("nomor") and metadata.get("tahun"):
        print(f"  Nomor Perda: {B}No. {metadata['nomor']} Tahun {metadata['tahun']}{R}")
    if metadata.get("tentang"):
        print(f"  Tentang    : {metadata['tentang']}")
    print(f"  Total chunk diproses : {total_chunk}")
    print(f"{H}{'='*60}{R}\n")

    tipe_list  = ["INSTANSI", "PASAL", "PERATURAN"]
    label_ikon = {"INSTANSI": "🏛", "PASAL": "📋", "PERATURAN": "📜"}

    total_semua = 0
    for tipe in tipe_list:
        entitas = entitas_per_tipe.get(tipe, [])
        total_semua += len(entitas)
        warna   = WARNA.get(tipe, "")
        ikon    = label_ikon.get(tipe, "•")
        print(f"{warna}{B}── {ikon}  {tipe}  ({len(entitas)} entitas unik) ──{R}")
        if not entitas:
            print(f"  {DM}(tidak ditemukan){R}\n")
            continue
        for i, ent in enumerate(entitas, 1):
            bar_len = int(ent["skor"] * 20)
            bar     = "█" * bar_len + "░" * (20 - bar_len)
            pasal   = f"  {DM}| {ent['pasal']}{R}" if ent.get("pasal") else ""
            print(
                f"  {i:>3}. {warna}{B}{ent['teks']:<45}{R} "
                f"[{bar}] {ent['skor']:.2%}"
                f"{pasal}"
            )
        print()

    print(f"{H}{'─'*60}{R}")
    print(f"  Total seluruh entitas unik : {B}{total_semua}{R}")
    print(f"{H}{'─'*60}{R}\n")


def simpan_hasil(
    entitas_per_tipe: Dict[str, List[dict]],
    metadata: dict,
    total_chunk: int,
    output_dir: str,
    nama_pdf: str,
):
    """Simpan hasil ke JSON dan TXT di folder output."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    stem = Path(nama_pdf).stem

    # ── JSON lengkap ─────────────────────────────────────────────────────
    path_json = Path(output_dir) / f"{stem}_entitas.json"
    payload   = {
        "metadata":    metadata,
        "total_chunk": total_chunk,
        "entitas":     entitas_per_tipe,
    }
    with open(path_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"✓ Hasil JSON disimpan  → {path_json}")

    # ── Laporan TXT ──────────────────────────────────────────────────────
    path_txt  = Path(output_dir) / f"{stem}_laporan_ner.txt"
    tipe_list = ["INSTANSI", "PASAL", "PERATURAN"]
    with open(path_txt, "w", encoding="utf-8") as f:
        garis = "=" * 70
        f.write(f"{garis}\n  LAPORAN HASIL NER  —  PERDA\n{garis}\n")
        if metadata.get("instansi"):
            f.write(f"Instansi   : {metadata['instansi']}\n")
        if metadata.get("nomor"):
            f.write(f"Nomor Perda: No. {metadata['nomor']} Tahun {metadata.get('tahun','')}\n")
        if metadata.get("tentang"):
            f.write(f"Tentang    : {metadata['tentang']}\n")
        f.write(f"Total Chunk: {total_chunk}\n{garis}\n\n")

        for tipe in tipe_list:
            entitas = entitas_per_tipe.get(tipe, [])
            f.write(f"── {tipe} ({len(entitas)} entitas unik) ──\n")
            if not entitas:
                f.write("  (tidak ditemukan)\n\n")
                continue
            for i, ent in enumerate(entitas, 1):
                pasal = f" | {ent['pasal']}" if ent.get("pasal") else ""
                f.write(f"  {i:>3}. {ent['teks']:<50} skor={ent['skor']:.4f}{pasal}\n")
            f.write("\n")

        total_semua = sum(len(v) for v in entitas_per_tipe.values())
        f.write(f"{garis}\n  Total seluruh entitas unik : {total_semua}\n{garis}\n")

    print(f"✓ Laporan TXT disimpan → {path_txt}")


# ===========================================================================
# PIPELINE UTAMA
# ===========================================================================

def jalankan(
    path_pdf:   str,
    model_dir:  str,
    output_dir: str = "hasil_ner",
):
    print(f"\n{'#'*60}")
    print(f"  INFERENSI NER PERDA — {Path(path_pdf).name}")
    print(f"{'#'*60}")

    # ── 1. Preprocessing (Tahap 1-3) ─────────────────────────────────────
    teks_mentah = ekstrak_teks_pdf(path_pdf)
    teks_bersih = bersihkan_teks(teks_mentah)
    teks_normal = normalisasi_teks(teks_bersih)

    # ── 2. Segmentasi & Chunking (Tahap 4-5) ──────────────────────────────
    metadata  = ekstrak_metadata_dokumen(teks_normal)
    unit_list = segmentasi_struktur(teks_normal)
    chunks    = buat_chunks(unit_list, metadata, maks_token=MAKS_TOKEN, overlap=OVERLAP_KATA)

    if not chunks:
        print("[PERINGATAN] Tidak ada chunk yang dihasilkan. Periksa isi PDF.")
        return

    # ── 3. Muat model & inferensi ─────────────────────────────────────────
    tokenizer, model, device = muat_model(model_dir)
    entitas_per_tipe         = jalankan_inferensi(chunks, tokenizer, model, device)

    # ── 4. Tampilkan & simpan ─────────────────────────────────────────────
    tampilkan_hasil(entitas_per_tipe, metadata, len(chunks))
    simpan_hasil(entitas_per_tipe, metadata, len(chunks), output_dir, path_pdf)

    print(f"\n{'#'*60}")
    print("  SELESAI ✅")
    print(f"{'#'*60}\n")


# ===========================================================================
# ENTRY POINT
# ===========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Inferensi NER Perda dari file PDF baru (pipeline lengkap)."
    )
    parser.add_argument(
        "--pdf",
        required=True,
        help="Path file PDF Perda yang ingin diuji.",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path direktori model terbaik (hasil finetune_indobert.py).",
    )
    parser.add_argument(
        "--output",
        default="hasil_ner",
        help="Folder output untuk menyimpan hasil entitas (default: hasil_ner).",
    )
    args = parser.parse_args()

    if not os.path.exists(args.pdf):
        print(f"[ERROR] File PDF tidak ditemukan: {args.pdf}")
        raise SystemExit(1)
    if not os.path.isdir(args.model):
        print(f"[ERROR] Direktori model tidak ditemukan: {args.model}")
        raise SystemExit(1)

    jalankan(
        path_pdf   = args.pdf,
        model_dir  = args.model,
        output_dir = args.output,
    )