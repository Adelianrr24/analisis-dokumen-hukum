import re                  # Mengimpor modul regex untuk pencocokan dan manipulasi pola teks
import os                  # Mengimpor modul os untuk operasi file dan direktori
import json                # Mengimpor modul json untuk membaca dan menulis file JSON
import csv                 # Mengimpor modul csv untuk membaca dan menulis file CSV
from typing import List    # Mengimpor tipe List untuk anotasi tipe pada fungsi
from collections import Counter  # Mengimpor Counter untuk menghitung frekuensi elemen


# KONFIGURASI
INPUT_DIR = "D:/KULIAH ADEL/SEMESTER 6/NLP/praktikum/venv39/projek akhir/hasil preprocessing/02"
# Direktori input default yang berisi hasil preprocessing

MAKS_TOKEN   = 380   # Batas maksimum jumlah token (kata) yang boleh ada dalam satu chunk
OVERLAP_KATA = 60    # Jumlah kata yang diulang (overlap) antara dua chunk yang berurutan


# ────────────────────────────────────────────────────────────
# FUNGSI PEMBANTU
# ────────────────────────────────────────────────────────────

def potong_di_batas_kalimat(teks: str, maks_kata: int) -> str:
    """Potong teks di batas kalimat agar tidak terpotong di tengah."""
    kata = teks.split()                          # Memecah teks menjadi list kata berdasarkan spasi
    if len(kata) <= maks_kata:                   # Jika jumlah kata tidak melebihi batas maksimum
        return teks                              # Kembalikan teks utuh tanpa dipotong
    teks_potong = " ".join(kata[:maks_kata])     # Gabungkan sejumlah maks_kata kata pertama menjadi string
    pos_titik = teks_potong.rfind('.')           # Cari posisi karakter titik terakhir dalam teks yang sudah dipotong
    if pos_titik > len(teks_potong) * 0.65:     # Jika titik ditemukan setelah 65% panjang teks (posisi cukup jauh)
        return teks_potong[:pos_titik + 1].strip()  # Potong tepat di titik tersebut (inklusif) lalu hapus spasi tepi
    return teks_potong.strip()                   # Jika tidak ada titik yang cocok, kembalikan potongan kata apa adanya


def bersihkan_teks_chunk(teks: str) -> str:
    """Rapikan teks agar mudah dibaca pakar anotasi."""
    teks = re.sub(r'\s+', ' ', teks).strip()    # Ganti semua whitespace berlebih (tab, newline, spasi ganda) dengan satu spasi
    teks = re.sub(r'\.\s+', '.\n', teks)        # Ganti spasi setelah tanda titik dengan newline agar setiap kalimat di baris baru
    return teks.strip()                          # Hapus spasi di awal dan akhir teks lalu kembalikan hasilnya


# ────────────────────────────────────────────────────────────
# TAHAP 5 — DOCUMENT CHUNKING
# ────────────────────────────────────────────────────────────

def _buat_objek_chunk(
    nomor_global: int,       # Nomor urut chunk secara global di seluruh dokumen
    unit: dict,              # Dict unit sumber (berisi zona, bab, pasal, dll.)
    teks: str,               # Teks isi chunk yang akan disimpan
    metadata: dict,          # Dict metadata dokumen (instansi, tentang, nomor, tahun)
    nomor_perda: str,        # Label nomor Perda yang sudah diformat, mis. "No. 3 Tahun 2022"
    nomor_dalam_pasal: int,  # Urutan chunk ini di dalam pasal yang sama
) -> dict:
    teks_bersih = bersihkan_teks_chunk(teks)              # Bersihkan dan rapikan teks sebelum disimpan ke objek
    return {
        "chunk_id":               f"chunk_{nomor_global:04d}",  # ID unik chunk berformat 4 digit, mis. "chunk_0001"
        "nomor_urut_global":      nomor_global,                 # Nomor urut chunk secara keseluruhan dokumen
        "nomor_urut_dalam_pasal": nomor_dalam_pasal,            # Nomor urut chunk di dalam pasal yang sama
        "nomor_perda":            nomor_perda,                  # Label nomor Perda sumber chunk ini
        "instansi":               metadata.get("instansi", ""), # Nama instansi penerbit Perda, default string kosong
        "tentang":                metadata.get("tentang", ""),  # Perihal/topik Perda, default string kosong
        "zona":                   unit.get("zona", ""),         # Zona dokumen: PEMBUKA, ISI, atau PENUTUP
        "bab":                    unit.get("bab") or "",        # Nomor bab; jika None atau kosong diganti string kosong
        "judul_bab":              unit.get("judul_bab") or "",  # Judul bab; jika None atau kosong diganti string kosong
        "pasal":                  unit.get("pasal") or "",      # Nomor pasal; jika None atau kosong diganti string kosong
        "sub_bagian":             unit.get("sub_bagian") or "", # Sub-bagian seperti "Menimbang" atau "Mengingat"
        "sub_unit":               "",                           # Sub-unit dikosongkan, disiapkan untuk kebutuhan ekstensi
        "teks":                   teks_bersih,                  # Teks chunk yang sudah dibersihkan
        "jml_token":              len(teks_bersih.split()),     # Menghitung jumlah token (kata) dalam teks bersih
        "label_ner":              [],                           # List kosong sebagai placeholder label NER dari anotator
    }


def _chunk_per_ayat(unit: dict, maks_token: int, overlap: int) -> List[str]:
    """Gabung beberapa ayat agar tidak terlalu fragmentasi."""
    header      = unit.get("pasal", "")   # Ambil teks header pasal sebagai awalan setiap chunk
    daftar_ayat = unit.get("ayat", [])    # Ambil list semua ayat dalam unit; default list kosong
    hasil  = []                           # List untuk menampung semua string chunk yang dihasilkan
    buffer = []                           # Buffer kata-kata yang sedang dikumpulkan untuk chunk saat ini

    for ayat in daftar_ayat:                                      # Iterasi setiap ayat dalam daftar
        teks_ayat = f"({ayat['nomor']}) {ayat['teks']}"           # Format teks ayat: "(nomor) teks"
        kata_ayat = teks_ayat.split()                             # Pecah teks ayat menjadi list kata

        if buffer and (len(buffer) + len(kata_ayat)) > maks_token:  # Jika buffer tidak kosong DAN menambah ayat ini melebihi batas token
            hasil.append(header + "\n" + " ".join(buffer))          # Simpan buffer saat ini sebagai satu chunk lengkap
            overlap_kata = buffer[-overlap:] if len(buffer) > overlap else buffer[:]
            # Ambil kata-kata overlap dari akhir buffer; jika buffer lebih pendek dari overlap, ambil semua
            buffer = overlap_kata + kata_ayat                     # Buffer baru dimulai dari kata overlap lalu kata ayat baru
        else:
            buffer.extend(kata_ayat)                              # Tambahkan semua kata ayat ke buffer yang ada

    if buffer:                                                    # Jika masih ada kata tersisa di buffer setelah loop selesai
        hasil.append(header + "\n" + " ".join(buffer))            # Simpan sisa buffer sebagai chunk terakhir

    return hasil                                                  # Kembalikan list semua chunk yang sudah dibentuk


def _chunk_per_poin_daftar(teks: str, maks_token: int, overlap: int) -> List[str]:
    """Chunking berbasis kalimat dengan overlap berbasis kata."""
    teks = re.sub(r'\n+', ' ', teks)           # Ganti semua newline dengan spasi agar teks menjadi satu baris
    teks = re.sub(r'\s+', ' ', teks).strip()   # Normalisasi spasi berlebih dan hapus spasi di tepi

    kalimat_list = re.split(r'(?<=[.!?])\s+', teks)  # Pisah teks menjadi list kalimat berdasarkan tanda baca akhir kalimat
    hasil        = []    # List untuk menampung chunk yang sudah jadi
    buffer       = []    # Buffer kalimat yang sedang dikumpulkan
    buffer_kata  = 0     # Penghitung jumlah kata dalam buffer saat ini

    for kal in kalimat_list:           # Iterasi setiap kalimat dalam list
        kata   = kal.split()           # Pecah kalimat menjadi list kata
        jumlah = len(kata)             # Hitung jumlah kata dalam kalimat ini

        if buffer_kata + jumlah <= maks_token:   # Jika menambah kalimat ini masih dalam batas token
            buffer.append(kal)                   # Tambahkan kalimat ke buffer
            buffer_kata += jumlah                # Tambahkan jumlah katanya ke penghitung buffer
        else:
            hasil.append(" ".join(buffer))       # Buffer penuh: simpan isi buffer sebagai satu chunk

            overlap_buffer = []    # Buffer baru untuk menyimpan kalimat-kalimat overlap
            kata_count     = 0     # Penghitung kata yang sudah dimasukkan ke overlap
            for kal_prev in reversed(buffer):              # Iterasi kalimat buffer dari belakang ke depan
                kata_count += len(kal_prev.split())        # Tambah jumlah kata kalimat ini ke penghitung overlap
                overlap_buffer.insert(0, kal_prev)         # Sisipkan kalimat di awal overlap_buffer untuk menjaga urutan
                if kata_count >= overlap:                  # Jika jumlah kata overlap sudah mencukupi
                    break                                  # Hentikan pengumpulan overlap

            buffer      = overlap_buffer + [kal]                     # Buffer baru = kalimat overlap + kalimat saat ini
            buffer_kata = sum(len(k.split()) for k in buffer)        # Hitung ulang total kata dalam buffer baru

    if buffer:                            # Jika masih ada kalimat tersisa di buffer setelah loop selesai
        hasil.append(" ".join(buffer))    # Simpan sisa buffer sebagai chunk terakhir

    return hasil    # Kembalikan semua chunk yang sudah dibentuk


def _chunk_sliding_window(teks: str, maks_token: int, overlap: int) -> List[str]:
    """Sliding window dengan sentence-aware."""
    kalimat = re.split(r'(?<=[.!?])\s+', teks)   # Pisah teks menjadi list kalimat berdasarkan tanda baca akhir
    kata    = " ".join(kalimat).split()            # Gabungkan semua kalimat lalu pecah menjadi list kata tunggal
    langkah = maks_token - overlap                 # Hitung langkah geser jendela = batas token dikurangi overlap
    hasil   = []     # List untuk menampung semua chunk hasil sliding window
    start   = 0      # Indeks awal jendela, dimulai dari kata pertama

    while start < len(kata):                                        # Ulangi selama masih ada kata yang belum diproses
        end        = min(start + maks_token, len(kata))             # Hitung indeks akhir jendela, tidak melebihi panjang list kata
        teks_chunk = " ".join(kata[start:end])                      # Gabungkan kata dalam jendela menjadi satu string
        teks_chunk = potong_di_batas_kalimat(teks_chunk, maks_token) # Potong chunk di batas kalimat agar tidak terpotong di tengah
        hasil.append(teks_chunk)                                    # Tambahkan chunk ke list hasil
        if end == len(kata):                                        # Jika jendela sudah mencapai kata terakhir
            break                                                   # Hentikan loop karena semua kata sudah diproses
        start += langkah                                            # Geser posisi awal jendela ke depan sejumlah langkah

    return hasil    # Kembalikan semua chunk hasil sliding window


def buat_chunks(
    unit_list: List[dict],   # List semua unit hasil segmentasi dokumen
    metadata: dict,          # Dict metadata dokumen Perda
    maks_token: int = 380,   # Batas maksimum token per chunk, default 380
    overlap: int = 60,       # Jumlah kata overlap antar chunk, default 60
) -> List[dict]:
    print(f"[TAHAP 5] Document Chunking (maks {maks_token} token, overlap {overlap} kata)...")
    # Tampilkan info awal proses chunking beserta parameter yang digunakan

    semua_chunk = []    # List untuk menampung semua objek chunk yang dihasilkan
    nomor_chunk = 0     # Counter nomor urut chunk secara global, dimulai dari 0
    nomor_perda = f"No. {metadata.get('nomor','?')} Tahun {metadata.get('tahun','?')}"
    # Format label nomor Perda dari metadata; gunakan '?' jika kunci tidak ditemukan

    for unit in unit_list:                                    # Iterasi setiap unit dokumen dalam list
        if not unit.get("teks") or not unit["teks"].strip():  # Lewati unit yang tidak memiliki teks atau hanya spasi
            continue

        jml_kata = len(unit["teks"].split())    # Hitung jumlah kata dalam teks unit ini

        if jml_kata <= maks_token + 50:         # Jika jumlah kata masih dalam batas toleransi (token + buffer 50 kata)
            nomor_chunk += 1                    # Naikkan counter chunk global
            chunk = _buat_objek_chunk(nomor_chunk, unit, unit["teks"], metadata, nomor_perda, 1)
            # Buat objek chunk langsung dari seluruh teks unit tanpa dipecah
            semua_chunk.append(chunk)           # Tambahkan chunk ke list hasil
        else:
            # Teks terlalu panjang: pilih strategi chunking yang paling sesuai dengan jenis unit
            if unit["zona"] == "ISI" and unit.get("ayat"):
                sub_chunks = _chunk_per_ayat(unit, maks_token, overlap)
                # Zona ISI yang memiliki struktur ayat → chunking berbasis ayat
            elif unit.get("sub_bagian") in ["Mengingat", "Menimbang"]:
                sub_chunks = _chunk_per_poin_daftar(unit["teks"], maks_token, overlap)
                # Sub-bagian berbentuk daftar poin → chunking berbasis kalimat/poin
            else:
                sub_chunks = _chunk_sliding_window(unit["teks"], maks_token, overlap)
                # Jenis lain → gunakan sliding window umum berbasis kata

            for idx, teks_sub in enumerate(sub_chunks, 1):    # Iterasi setiap sub-chunk, indeks mulai dari 1
                nomor_chunk += 1                               # Naikkan counter chunk global
                chunk = _buat_objek_chunk(nomor_chunk, unit, teks_sub, metadata, nomor_perda, idx)
                # Buat objek chunk dari sub-teks dengan nomor urut dalam pasal
                semua_chunk.append(chunk)                      # Tambahkan ke list semua chunk

    # Evaluasi
    panjang = [c["jml_token"] for c in semua_chunk]    # Kumpulkan jumlah token dari setiap chunk untuk statistik
    print("\n          === EVALUASI CHUNKING ===")
    print(f"          Total chunks          : {len(semua_chunk)}")              # Cetak total chunk yang dihasilkan
    print(f"          Rata-rata token       : {sum(panjang)/len(panjang):.1f}") # Cetak rata-rata jumlah token per chunk
    print(f"          Token terpendek       : {min(panjang)}")                  # Cetak jumlah token chunk terpendek
    print(f"          Token terpanjang      : {max(panjang)}")                  # Cetak jumlah token chunk terpanjang
    zona_count = Counter(c["zona"] for c in semua_chunk)    # Hitung berapa chunk per zona dokumen
    print(f"          Distribusi zona       : {dict(zona_count)}")              # Cetak distribusi zona dalam bentuk dict
    print("          Chunking selesai.\n")

    return semua_chunk    # Kembalikan list semua chunk yang sudah selesai dibuat


# ────────────────────────────────────────────────────────────
# TAHAP 6 — EXPORT HASIL
# ────────────────────────────────────────────────────────────

def export_hasil(chunks: List[dict], output_dir: str) -> dict:
    print(f"[TAHAP 6] Mengekspor hasil ke folder: {output_dir}")    # Tampilkan info folder tujuan ekspor
    os.makedirs(output_dir, exist_ok=True)    # Buat folder output beserta subfolder-nya jika belum ada

    # JSON lengkap
    path_json = os.path.join(output_dir, "chunks_lengkap.json")    # Tentukan path lengkap file JSON output
    with open(path_json, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)          # Tulis semua chunk ke file JSON dengan indentasi 2 spasi
    print(f"          JSON lengkap     → {path_json}")

    # CSV ringkas
    path_csv  = os.path.join(output_dir, "chunks_ringkas.csv")    # Tentukan path lengkap file CSV output
    kolom_csv = [
        "chunk_id", "nomor_urut_global", "nomor_urut_dalam_pasal",
        "nomor_perda", "zona", "bab", "judul_bab", "pasal",
        "sub_bagian", "jml_token", "teks",
    ]    # Daftar nama kolom yang akan ditulis ke CSV (subset dari field chunk)
    with open(path_csv, "w", encoding="utf-8-sig", newline="") as f:
        # Buka file CSV dengan encoding utf-8-sig agar Excel dapat membaca karakter Indonesia dengan benar
        writer = csv.DictWriter(
            f, fieldnames=kolom_csv, extrasaction="ignore",    # Abaikan field dict yang tidak ada dalam kolom_csv
            delimiter=';', quoting=csv.QUOTE_ALL               # Gunakan titik-koma sebagai pemisah dan kutip semua nilai
        )
        writer.writeheader()        # Tulis baris header kolom sebagai baris pertama CSV
        for c in chunks:
            writer.writerow(c)      # Tulis setiap chunk sebagai satu baris dalam CSV
    print(f"          CSV ringkas      → {path_csv}")

    # TXT per chunk (formulir anotasi)
    dir_txt = os.path.join(output_dir, "txt_chunks")    # Tentukan path subfolder untuk file TXT per chunk
    os.makedirs(dir_txt, exist_ok=True)                  # Buat subfolder txt_chunks jika belum ada
    for chunk in chunks:                                 # Iterasi setiap chunk untuk dibuat file TXT-nya
        path_txt = os.path.join(dir_txt, f"{chunk['chunk_id']}.txt")    # Path file TXT dengan nama sesuai chunk_id
        with open(path_txt, "w", encoding="utf-8") as f:
            garis = "=" * 70                                    # Buat garis pembatas dekoratif sepanjang 70 karakter
            f.write(f"{garis}\n")                               # Tulis garis pembatas atas
            f.write(f"CHUNK ID          : {chunk['chunk_id']}\n")          # Tulis ID chunk
            f.write(f"NOMOR URUT GLOBAL : {chunk['nomor_urut_global']}\n") # Tulis nomor urut global
            f.write(f"PERDA             : {chunk['nomor_perda']}\n")       # Tulis nomor Perda sumber
            f.write(f"ZONA              : {chunk['zona']}\n")              # Tulis zona dokumen
            f.write(f"BAB               : {chunk['bab']} — {chunk['judul_bab']}\n")  # Tulis nomor dan judul bab
            f.write(f"PASAL             : {chunk['pasal']}\n")             # Tulis nomor pasal
            f.write(f"SUB BAGIAN        : {chunk['sub_bagian']}\n")        # Tulis sub-bagian
            f.write(f"JUMLAH TOKEN      : {chunk['jml_token']}\n")         # Tulis jumlah token chunk
            f.write(f"{garis}\n\n")                             # Tulis garis pembatas bawah header
            f.write(chunk["teks"])                              # Tulis isi teks chunk
            f.write("\n\n")                                     # Tambahkan baris kosong pemisah
            f.write("-" * 70 + "\n")                            # Tulis garis pembatas formulir
            f.write("FORMULIR LABEL NER (diisi oleh pakar)\n")  # Judul formulir anotasi NER
            f.write("-" * 70 + "\n\n")                          # Tulis garis penutup judul formulir
            f.write("ENTITAS PASAL    >>> \n")                  # Kolom isian entitas bertipe PASAL
            f.write("ENTITAS INSTANSI >>> \n")                  # Kolom isian entitas bertipe INSTANSI
            f.write("ENTITAS OBJEK    >>> \n\n")                # Kolom isian entitas bertipe OBJEK

    print(f"          TXT per chunk    → {dir_txt}/ ({len(chunks)} file)\n")
    return {"json": path_json, "csv": path_csv, "txt_dir": dir_txt}
    # Kembalikan dict berisi path file JSON, CSV, dan folder TXT yang sudah diekspor


# ────────────────────────────────────────────────────────────
# FUNGSI UTAMA
# ────────────────────────────────────────────────────────────

def jalankan_chunking_dari_preprocessing(
    input_dir: str,           # Path folder berisi hasil preprocessing (segmentasi_unit.json & metadata.json)
    output_dir: str = None,   # Path folder tujuan output; jika None akan menggunakan input_dir
    maks_token: int = 380,    # Batas maksimum token per chunk
    overlap: int    = 60,     # Jumlah kata overlap antar chunk
) -> dict:
    """
    Membaca hasil preprocessing (segmentasi_unit.json + metadata.json)
    dari `input_dir`, lalu menjalankan chunking dan export.

    Parameter
    ---------
    input_dir  : folder output preprocessing.py
                 (harus berisi segmentasi_unit.json & metadata.json)
    output_dir : folder tujuan hasil chunking
                 (default: sama dengan input_dir)
    maks_token : batas token per chunk
    overlap    : jumlah kata overlap antar chunk
    """
    if output_dir is None:
        output_dir = input_dir    # Jika output_dir tidak diberikan, gunakan folder yang sama dengan input

    path_unit = os.path.join(input_dir, "segmentasi_unit.json")    # Buat path lengkap ke file segmentasi unit
    path_meta = os.path.join(input_dir, "metadata.json")           # Buat path lengkap ke file metadata

    if not os.path.exists(path_unit):
        raise FileNotFoundError(f"[ERROR] File tidak ditemukan: {path_unit}")    # Lempar error jika file unit tidak ada
    if not os.path.exists(path_meta):
        raise FileNotFoundError(f"[ERROR] File tidak ditemukan: {path_meta}")    # Lempar error jika file metadata tidak ada

    print("=" * 70)
    print("  DOCUMENT CHUNKING PERDA  (Tahap 5–6)")    # Tampilkan judul proses
    print("=" * 70)
    print(f"  Input  : {input_dir}")     # Tampilkan folder input yang digunakan
    print(f"  Output : {output_dir}\n")  # Tampilkan folder output yang dituju

    with open(path_unit, "r", encoding="utf-8") as f:
        unit_list = json.load(f)    # Muat daftar unit segmentasi dari file JSON ke variabel unit_list
    with open(path_meta, "r", encoding="utf-8") as f:
        metadata = json.load(f)     # Muat metadata dokumen dari file JSON ke variabel metadata

    print(f"  Total unit dimuat  : {len(unit_list)}")    # Tampilkan jumlah unit yang berhasil dimuat
    print(f"  Metadata           : {metadata}\n")        # Tampilkan isi metadata dokumen

    chunks      = buat_chunks(unit_list, metadata, maks_token, overlap)    # Jalankan proses chunking dan simpan hasilnya
    path_output = export_hasil(chunks, output_dir)                          # Ekspor semua chunk ke JSON, CSV, dan TXT

    panjang   = [c["jml_token"] for c in chunks]    # Kumpulkan jumlah token setiap chunk untuk membuat ringkasan
    ringkasan = {
        "input_dir":   input_dir,                               # Simpan path input ke ringkasan
        "metadata":    metadata,                                 # Simpan metadata dokumen ke ringkasan
        "total_unit":  len(unit_list),                          # Simpan total unit yang diproses
        "total_chunk": len(chunks),                             # Simpan total chunk yang dihasilkan
        "rata_token":  round(sum(panjang) / len(panjang), 1),  # Hitung dan simpan rata-rata token per chunk
        "min_token":   min(panjang),                            # Simpan jumlah token chunk terpendek
        "maks_token":  max(panjang),                            # Simpan jumlah token chunk terpanjang
        "output":      path_output,                             # Simpan path-path file output ke ringkasan
    }

    with open(os.path.join(output_dir, "ringkasan_chunking.json"), "w", encoding="utf-8") as f:
        json.dump(ringkasan, f, ensure_ascii=False, indent=2)    # Tulis dict ringkasan ke file JSON

    print("=" * 70)
    print("  CHUNKING SELESAI")
    print(f"  Total chunk       : {ringkasan['total_chunk']}")    # Tampilkan total chunk ke layar
    print(f"  Rata-rata token   : {ringkasan['rata_token']}")     # Tampilkan rata-rata token ke layar
    print(f"  Output folder     : {output_dir}/")                 # Tampilkan lokasi folder output
    print("=" * 70)
    return ringkasan    # Kembalikan dict ringkasan proses chunking


# ────────────────────────────────────────────────────────────
# ENTRY POINT
# ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys    # Impor modul sys untuk membaca argumen dari command-line

    # Penggunaan: python chunking.py [input_dir] [output_dir]
    # Jika tidak ada argumen, pakai INPUT_DIR dari konfigurasi atas.
    input_dir  = sys.argv[1] if len(sys.argv) > 1 else INPUT_DIR    # Ambil argumen pertama sebagai input_dir atau gunakan default
    output_dir = sys.argv[2] if len(sys.argv) > 2 else input_dir    # Ambil argumen kedua sebagai output_dir atau sama dengan input_dir

    if not os.path.isdir(input_dir):                                  # Periksa apakah folder input benar-benar ada
        print(f"[ERROR] Folder tidak ditemukan: {input_dir}")         # Tampilkan pesan error jika folder tidak ada
        print("Penggunaan: python chunking.py <input_dir> [output_dir]")  # Tampilkan petunjuk penggunaan
        sys.exit(1)                                                   # Hentikan program dengan kode keluar 1 (error)

    jalankan_chunking_dari_preprocessing(    # Panggil fungsi utama dengan semua parameter yang sudah disiapkan
        input_dir  = input_dir,
        output_dir = output_dir,
        maks_token = MAKS_TOKEN,
        overlap    = OVERLAP_KATA,
    )