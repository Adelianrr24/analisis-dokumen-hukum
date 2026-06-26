import re          # modul regex untuk pencocokan pola teks
import os          # modul untuk operasi file/direktori
import json        # modul untuk baca/tulis format JSON
from typing import List, Dict  # tipe data untuk anotasi fungsi

# KONFIGURASI
PDF_INPUT  = "D:/KULIAH ADEL/SEMESTER 6/NLP/praktikum/venv39/projek akhir/data/dokumen perda/perda_02.pdf"  # path file PDF input
OUTPUT_DIR = "D:/KULIAH ADEL/SEMESTER 6/NLP/praktikum/venv39/projek akhir/"  # folder output hasil preprocessing


def potong_di_batas_kalimat(teks: str, maks_kata: int) -> str:
    """Potong teks di batas kalimat agar tidak terpotong di tengah."""
    kata = teks.split()                              # pecah teks menjadi daftar kata
    if len(kata) <= maks_kata:                       # jika jumlah kata tidak melebihi batas, kembalikan apa adanya
        return teks
    teks_potong = " ".join(kata[:maks_kata])         # gabungkan kata hingga batas maksimum
    pos_titik = teks_potong.rfind('.')               # cari posisi titik terakhir
    if pos_titik > len(teks_potong) * 0.65:          # jika titik ditemukan di lebih dari 65% teks
        return teks_potong[:pos_titik + 1].strip()   # potong sampai titik tersebut
    return teks_potong.strip()                       # jika tidak ada titik yang cocok, kembalikan teks terpotong


# ────────────────────────────────────────────────────────────
# TAHAP 1 — EKSTRAKSI TEKS DARI PDF
# ────────────────────────────────────────────────────────────

def ekstrak_teks_pdf(path_pdf: str) -> str:
    try:
        import pdfplumber                            # impor library ekstraksi PDF
    except ImportError:
        raise ImportError(                           # beri pesan error jika pdfplumber belum terpasang
            "Library pdfplumber belum terpasang.\nJalankan: pip install pdfplumber"
        )

    print("[TAHAP 1] Mengekstrak teks dari PDF...")
    print(f"          File : {path_pdf}")

    teks_per_halaman = []                            # list untuk menampung teks tiap halaman
    with pdfplumber.open(path_pdf) as pdf:           # buka file PDF
        total_halaman = len(pdf.pages)               # hitung jumlah halaman
        print(f"          Total halaman : {total_halaman}")
        for i, halaman in enumerate(pdf.pages, start=1):   # iterasi tiap halaman
            teks = halaman.extract_text()            # ekstrak teks dari halaman
            if teks and teks.strip():                # jika halaman tidak kosong
                teks_per_halaman.append(teks)        # tambahkan teks ke list
                print(f"          Halaman {i}/{total_halaman} : {len(teks)} karakter")
            else:
                print(f"          Halaman {i}/{total_halaman} : kosong, dilewati")  # halaman kosong dilewati

    teks_mentah = "\n\n".join(teks_per_halaman)      # gabungkan semua halaman dengan pemisah baris ganda
    print(f"          Total karakter : {len(teks_mentah)}\n")
    return teks_mentah                               # kembalikan teks mentah hasil ekstraksi


# ────────────────────────────────────────────────────────────
# TAHAP 2 — TEXT CLEANING
# ────────────────────────────────────────────────────────────

def bersihkan_teks(teks: str) -> str:
    print("[TAHAP 2] Membersihkan noise teks...")
    teks = re.sub(r'([A-Za-z])-\n([A-Za-z])', r'\1\2', teks)    # sambungkan kata yang terpotong tanda hubung di akhir baris
    teks = re.sub(r'(?m)^\s*\d{1,2}\s*$', '', teks)             # hapus baris yang hanya berisi nomor halaman
    teks = re.sub(r'[ \t]+', ' ', teks)                         # ganti spasi/tab ganda menjadi satu spasi
    teks = re.sub(r'\n{3,}', '\n\n', teks)                      # batasi baris kosong berturut-turut menjadi dua
    teks = re.sub(r'(?m)^ +', '', teks)                         # hapus spasi di awal setiap baris
    teks = re.sub(r'(?m) +$', '', teks)                         # hapus spasi di akhir setiap baris
    teks = re.sub(                                               # hapus karakter non-standar/simbol tidak dikenal
        r'[^\w\s.,;:()\[\]\-/\'"!?@#%&+=<>{}|\\~`^*]', '',
        teks, flags=re.UNICODE
    )
    print(f"          Teks setelah cleaning : {len(teks)} karakter\n")
    return teks.strip()                                          # hapus spasi di awal/akhir teks dan kembalikan


# ────────────────────────────────────────────────────────────
# TAHAP 3 — NORMALISASI TEKS
# ────────────────────────────────────────────────────────────

def normalisasi_singkatan_hukum(teks: str) -> str:
    """
    Normalisasi singkatan dan penulisan istilah hukum:
    1. 'No.' / 'NO.' / 'no.' → 'Nomor'
    2. Kata majemuk tanpa spasi → diberi tanda hubung
    """
    teks = re.sub(r'\bNo\.\s*(?=\d)', 'Nomor ', teks, flags=re.IGNORECASE)  # ganti 'No.' sebelum angka menjadi 'Nomor '
    teks = re.sub(r'\bNo\b(?=\s+\d)',  'Nomor',  teks, flags=re.IGNORECASE)  # ganti 'No' sebelum angka menjadi 'Nomor'
    teks = re.sub(r'([a-z])([A-Z])', r'\1-\2', teks)                         # sisipkan tanda hubung pada kata majemuk tanpa spasi
    return teks


def normalisasi_teks(teks: str) -> str:
    print("[TAHAP 3] Normalisasi penulisan elemen hukum...")
    teks = re.sub(r'\b[Bb][Aa][Bb]\b',                               'BAB',        teks)  # standarkan penulisan 'BAB'
    teks = re.sub(r'\b[Pp][Aa][Ss][Aa][Ll]\b',                       'Pasal',      teks)  # standarkan penulisan 'Pasal'
    teks = re.sub(r'\b[Aa][Yy][Aa][Tt]\b',                           'ayat',       teks)  # standarkan penulisan 'ayat'
    teks = re.sub(r'\b[Mm][Ee][Nn][Ii][Mm][Bb][Aa][Nn][Gg]\b',      'Menimbang',  teks)  # standarkan penulisan 'Menimbang'
    teks = re.sub(r'\b[Mm][Ee][Nn][Gg][Ii][Nn][Gg][Aa][Tt]\b',      'Mengingat',  teks)  # standarkan penulisan 'Mengingat'
    teks = re.sub(r'\b[Mm][Ee][Mm][Uu][Tt][Uu][Ss][Kk][Aa][Nn]\b',  'Memutuskan', teks)  # standarkan penulisan 'Memutuskan'
    teks = re.sub(r'\b[Mm][Ee][Nn][Ee][Tt][Aa][Pp][Kk][Aa][Nn]\b',  'Menetapkan', teks)  # standarkan penulisan 'Menetapkan'
    teks = normalisasi_singkatan_hukum(teks)                                               # jalankan normalisasi singkatan hukum
    print("          Normalisasi selesai.\n")
    return teks


# ────────────────────────────────────────────────────────────
# TAHAP 4 — SEGMENTASI STRUKTUR HUKUM
# ────────────────────────────────────────────────────────────

def ekstrak_metadata_dokumen(teks: str) -> dict:
    metadata = {                           # inisialisasi dict metadata dengan nilai default None
        "jenis":    "Peraturan Daerah",
        "instansi": None,
        "nomor":    None,
        "tahun":    None,
        "tentang":  None,
    }
    for baris in teks.split('\n'):         # iterasi tiap baris teks
        if baris.strip():                  # ambil baris pertama yang tidak kosong sebagai nama instansi
            metadata["instansi"] = baris.strip()
            break

    cocok = re.search(r'NOMOR\s+(\d+)\s+TAHUN\s+(\d{4})', teks, re.IGNORECASE)  # cari pola nomor dan tahun perda
    if cocok:
        metadata["nomor"] = cocok.group(1)   # simpan nomor perda
        metadata["tahun"] = cocok.group(2)   # simpan tahun perda

    cocok_tentang = re.search(               # cari judul/topik perda setelah kata 'TENTANG'
        r'\bTENTANG\b\s*\n([\s\S]+?)(?:\n\nDENGAN|\n\nWALIKOTA|\nDENGAN)',
        teks, re.IGNORECASE
    )
    if cocok_tentang:
        metadata["tentang"] = re.sub(r'\s+', ' ', cocok_tentang.group(1)).strip()  # bersihkan whitespace pada judul

    return metadata   # kembalikan dict metadata


def pisahkan_ayat(teks_pasal: str) -> List[dict]:
    pola_ayat = re.compile(r'\((\d+)\)\s*([\s\S]+?)(?=\(\d+\)|$)', re.DOTALL)  # pola untuk menangkap tiap ayat (1), (2), dst.
    daftar_ayat = []                              # list untuk menampung hasil ayat
    for m in pola_ayat.finditer(teks_pasal):      # iterasi semua ayat yang ditemukan
        isi = re.sub(r'\s+', ' ', m.group(2)).strip()  # bersihkan whitespace pada isi ayat
        if isi:
            daftar_ayat.append({"nomor": int(m.group(1)), "teks": isi})  # simpan nomor dan teks ayat
    if not daftar_ayat:                           # jika tidak ada ayat bernomor
        isi = re.sub(r'\s+', ' ', teks_pasal).strip()
        if isi:
            daftar_ayat.append({"nomor": 1, "teks": isi})  # anggap seluruh isi sebagai ayat 1
    return daftar_ayat   # kembalikan daftar ayat


def segmentasi_struktur(teks: str) -> List[dict]:
    print("[TAHAP 4] Segmentasi struktur dokumen hukum...")
    unit_list = []   # list untuk menampung semua unit hasil segmentasi

    # ── PEMBUKA ──────────────────────────────────────────────
    pola_pembuka = {   # definisi pola regex untuk tiap bagian pembuka
        "Menimbang":  r'Menimbang\s*:([\s\S]+?)(?=Mengingat\s*:|MEMUTUSKAN|Memutuskan)',
        "Mengingat":  r'Mengingat\s*:([\s\S]+?)(?=MEMUTUSKAN|Memutuskan|Dengan\s+Persetujuan)',
        "Memutuskan": r'(?:MEMUTUSKAN|Memutuskan)\s*:([\s\S]+?)(?=BAB\s+I\b|Pasal\s+1\b)',
    }
    for nama_bagian, pola in pola_pembuka.items():          # iterasi tiap bagian pembuka
        cocok = re.search(pola, teks, re.IGNORECASE)        # cari pola di teks
        if cocok:
            isi = cocok.group(1).strip()                    # ambil isi bagian pembuka
            unit_list.append({                              # tambahkan unit pembuka ke list
                "id_unit":    f"PEMBUKA_{nama_bagian.upper()}",
                "zona":       "PEMBUKA",
                "bab":        None,
                "judul_bab":  None,
                "pasal":      None,
                "sub_bagian": nama_bagian,
                "teks":       isi,
                "jml_kata":   len(isi.split()),             # hitung jumlah kata
            })
            print(f"          Bagian pembuka ditemukan : {nama_bagian} ({len(isi.split())} kata)")

    # ── ISI — BAB & Pasal ────────────────────────────────────
    pola_bab = re.compile(r'(BAB\s+[IVXLCDM]+)\n([^\n]+)', re.IGNORECASE)  # pola untuk menangkap judul BAB
    semua_bab = [                                           # buat daftar semua BAB beserta posisi dan judulnya
        {"posisi": m.start(), "bab": m.group(1).strip(), "judul_bab": m.group(2).strip()}
        for m in pola_bab.finditer(teks)
    ]

    def cari_bab_untuk_posisi(posisi: int):
        """Kembalikan BAB yang aktif pada posisi teks tertentu."""
        bab_aktif, judul_aktif = None, None
        for b in semua_bab:
            if b["posisi"] <= posisi:   # BAB yang posisinya sebelum atau sama dengan posisi pasal
                bab_aktif  = b["bab"]
                judul_aktif = b["judul_bab"]
            else:
                break   # hentikan saat menemukan BAB yang posisinya sudah melewati pasal
        return bab_aktif, judul_aktif

    pola_pasal = re.compile(                               # pola untuk menangkap tiap pasal beserta isinya
        r'(Pasal\s+(\d+))\n([\s\S]+?)(?=\nPasal\s+\d+|\nBAB\s+[IVXLCDM]+|$)',
        re.IGNORECASE
    )
    for m in pola_pasal.finditer(teks):                    # iterasi semua pasal yang ditemukan
        header_pasal = m.group(1).strip()                  # ambil label pasal, misal "Pasal 1"
        nomor_pasal  = int(m.group(2))                     # ambil nomor pasal sebagai integer
        isi_pasal    = m.group(3).strip()                  # ambil isi teks pasal

        isi_pasal = re.sub(r'\nBAB\s+[IVXLCDM]+\s*$', '', isi_pasal).strip()              # hapus judul BAB yang ikut tertangkap di akhir isi
        isi_pasal = re.sub(r'Ditetapkan di[\s\S]+', '', isi_pasal, flags=re.IGNORECASE).strip()  # hapus bagian penutup yang ikut tertangkap

        bab, judul_bab = cari_bab_untuk_posisi(m.start())  # cari BAB yang menaungi pasal ini
        ayat_list      = pisahkan_ayat(isi_pasal)           # pecah isi pasal menjadi daftar ayat
        teks_lengkap   = header_pasal + "\n" + isi_pasal   # gabungkan header dan isi menjadi teks lengkap

        unit_list.append({                                  # tambahkan unit pasal ke list
            "id_unit":     f"PASAL_{nomor_pasal:03d}",     # format id dengan padding nol, misal PASAL_001
            "zona":        "ISI",
            "bab":         bab,
            "judul_bab":   judul_bab,
            "pasal":       header_pasal,
            "nomor_pasal": nomor_pasal,
            "sub_bagian":  None,
            "ayat":        ayat_list,
            "teks":        teks_lengkap,
            "jml_kata":    len(teks_lengkap.split()),       # hitung jumlah kata teks lengkap
        })
        print(
            f"          Pasal ditemukan : {header_pasal} | {bab} — {judul_bab} | "
            f"{len(ayat_list)} ayat | {len(teks_lengkap.split())} kata"
        )

    # ── PENUTUP ───────────────────────────────────────────────
    cocok_penutup = re.search(r'(Ditetapkan di[\s\S]+)', teks, re.IGNORECASE)  # cari bagian penutup/pengesahan
    if cocok_penutup:
        isi_penutup = cocok_penutup.group(1).strip()        # ambil teks penutup
        unit_list.append({                                  # tambahkan unit penutup ke list
            "id_unit":    "PENUTUP",
            "zona":       "PENUTUP",
            "bab":        None,
            "judul_bab":  None,
            "pasal":      None,
            "sub_bagian": "Pengesahan",
            "teks":       isi_penutup,
            "jml_kata":   len(isi_penutup.split()),
        })
        print(f"          Bagian penutup ditemukan : {len(isi_penutup.split())} kata")

    # ── Urutkan ───────────────────────────────────────────────
    urutan_zona = {"PEMBUKA": 0, "ISI": 1, "PENUTUP": 2}   # bobot urutan tiap zona
    unit_list.sort(key=lambda u: (urutan_zona.get(u["zona"], 9), u.get("nomor_pasal", 0)))  # urutkan berdasarkan zona lalu nomor pasal

    print(
        f"\n          Ringkasan segmentasi: "
        f"PEMBUKA={sum(1 for u in unit_list if u['zona']=='PEMBUKA')} | "
        f"ISI={sum(1 for u in unit_list if u['zona']=='ISI')} | "
        f"PENUTUP={sum(1 for u in unit_list if u['zona']=='PENUTUP')}\n"
    )
    return unit_list   # kembalikan daftar semua unit hasil segmentasi


# ────────────────────────────────────────────────────────────
# FUNGSI UTAMA — jalankan preprocessing & simpan artefak
# ────────────────────────────────────────────────────────────

def jalankan_preprocessing(
    path_pdf: str,
    output_dir: str = "hasil_preprocessing",
) -> Dict:
    """
    Menjalankan Tahap 1–4 dan menyimpan:
      - 00_teks_mentah.txt
      - 01_teks_bersih.txt
      - segmentasi_unit.json   ← daftar unit hasil segmentasi
      - metadata.json

    Mengembalikan dict berisi metadata dan unit_list.
    """
    print("=" * 70)
    print("  PREPROCESSING PERDA  (Tahap 1–4)")
    print("=" * 70)

    os.makedirs(output_dir, exist_ok=True)   # buat folder output jika belum ada

    # Tahap 1–3
    teks_mentah  = ekstrak_teks_pdf(path_pdf)       # ekstrak teks dari PDF
    teks_bersih  = bersihkan_teks(teks_mentah)      # bersihkan noise teks
    teks_normal  = normalisasi_teks(teks_bersih)    # normalisasi istilah hukum

    # Simpan artefak teks
    with open(os.path.join(output_dir, "00_teks_mentah.txt"),  "w", encoding="utf-8") as f:
        f.write(teks_mentah)                         # simpan teks mentah hasil ekstraksi PDF
    with open(os.path.join(output_dir, "01_teks_bersih.txt"), "w", encoding="utf-8") as f:
        f.write(teks_normal)                         # simpan teks setelah cleaning dan normalisasi

    # Tahap 4
    metadata  = ekstrak_metadata_dokumen(teks_normal)  # ekstrak metadata dokumen
    unit_list = segmentasi_struktur(teks_normal)       # segmentasi struktur hukum

    # Simpan artefak JSON
    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)       # simpan metadata ke JSON

    with open(os.path.join(output_dir, "segmentasi_unit.json"), "w", encoding="utf-8") as f:
        json.dump(unit_list, f, ensure_ascii=False, indent=2)      # simpan hasil segmentasi ke JSON

    print("=" * 70)
    print("  PREPROCESSING SELESAI")
    print(f"  Total unit       : {len(unit_list)}")
    print(f"  Output folder    : {output_dir}/")
    print("=" * 70)

    return {"metadata": metadata, "unit_list": unit_list, "output_dir": output_dir}  # kembalikan hasil akhir


# ────────────────────────────────────────────────────────────
# ENTRY POINT
# ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys   # modul untuk mengakses argumen command line

    path_pdf   = sys.argv[1] if len(sys.argv) > 1 else PDF_INPUT    # ambil path PDF dari argumen, atau gunakan default
    folder_out = sys.argv[2] if len(sys.argv) > 2 else OUTPUT_DIR   # ambil folder output dari argumen, atau gunakan default

    if not os.path.exists(path_pdf):               # cek apakah file PDF ada
        print(f"[ERROR] File PDF tidak ditemukan: {path_pdf}")
        sys.exit(1)                                # keluar dengan kode error jika file tidak ditemukan

    jalankan_preprocessing(path_pdf=path_pdf, output_dir=folder_out)  # jalankan seluruh proses preprocessing