import argparse          # Modul untuk membaca argumen dari command-line
import random            # Modul untuk mengacak urutan data (shuffle)
from pathlib import Path # Kelas Path untuk manipulasi path file secara lintas platform

def baca_conll(path):
    """
    Baca file .conll → list of chunk

    Mendukung dua format:
      Format 1 (tab biasa)    : token\tLABEL
      Format 2 (Label Studio) : token -X- _ LABEL
      Format 3 (DOCSTART)     : -DOCSTART- ... → diabaikan
    """
    chunks     = []                                  # List untuk menampung semua chunk yang berhasil dibaca
    chunk_saat = {'komentar': '# chunk', 'bio': []} # Dict chunk yang sedang diproses, diawali dengan nilai default

    with open(path, encoding='utf-8') as f:   # Buka file CoNLL dengan encoding UTF-8
        for line in f:                         # Iterasi setiap baris dalam file
            line = line.rstrip('\n\r')         # Hapus karakter newline dan carriage return di akhir baris

            # Abaikan baris DOCSTART
            if line.startswith('-DOCSTART-'):  # Jika baris adalah penanda awal dokumen
                continue                       # Lewati baris ini tanpa diproses

            # Baris komentar (#)
            if line.startswith('#'):           # Jika baris adalah komentar (diawali tanda #)
                if chunk_saat['bio']:          # Jika chunk yang sedang diproses sudah memiliki token
                    chunks.append(chunk_saat)  # Simpan chunk saat ini ke list chunks sebelum memulai yang baru
                chunk_saat = {'komentar': line, 'bio': []}   # Mulai chunk baru dengan baris komentar ini sebagai header
                continue                       # Lanjut ke baris berikutnya

            # Baris kosong = pemisah antar kalimat
            if not line:                       # Jika baris kosong (pemisah antar kalimat/chunk)
                if chunk_saat['bio']:          # Jika chunk yang sedang diproses memiliki token
                    chunks.append(chunk_saat)  # Simpan chunk saat ini ke list chunks
                    chunk_saat = {'komentar': '# chunk', 'bio': []}   # Reset chunk baru dengan nilai default
                continue                       # Lanjut ke baris berikutnya

            # Deteksi format dan ambil token + label
            parts = line.split()              # Pecah baris berdasarkan spasi untuk mendeteksi formatnya

            if len(parts) == 4:
                # Format Label Studio: token -X- _ LABEL
                token = parts[0]              # Token adalah elemen pertama
                label = parts[3]              # Label adalah elemen keempat
            elif len(parts) == 2:
                # Format tab biasa: token\tLABEL
                token = parts[0]              # Token adalah elemen pertama
                label = parts[1]              # Label adalah elemen kedua
            elif '\t' in line:
                # Format tab dengan kemungkinan spasi
                tab_parts = line.split('\t')  # Pecah baris berdasarkan karakter tab
                token = tab_parts[0]          # Token adalah bagian sebelum tab pertama
                label = tab_parts[-1]         # Label adalah bagian paling akhir setelah tab terakhir
            else:
                continue                      # Format tidak dikenali, lewati baris ini

            chunk_saat['bio'].append({
                'token': token,               # Simpan token ke list bio pada chunk saat ini
                'label': label,               # Simpan label yang bersesuaian ke list bio
            })

    # Simpan chunk terakhir
    if chunk_saat['bio']:                     # Jika masih ada token di buffer setelah file habis dibaca
        chunks.append(chunk_saat)             # Simpan chunk terakhir yang belum tersimpan

    return chunks                             # Kembalikan list semua chunk yang sudah dibaca


# ===========================================================================
# TULIS FILE CONLL
# ===========================================================================

def tulis_conll(chunks, path):
    with open(path, 'w', encoding='utf-8') as f:   # Buka file output untuk ditulis dengan encoding UTF-8
        for chunk in chunks:                        # Iterasi setiap chunk dalam list
            f.write(f"{chunk['komentar']}\n")       # Tulis baris komentar/header chunk
            for item in chunk['bio']:               # Iterasi setiap pasangan token-label dalam chunk
                f.write(f"{item['token']}\t{item['label']}\n")   # Tulis token dan label dipisah tab
            f.write('\n')                           # Tulis baris kosong sebagai pemisah antar chunk


# ===========================================================================
# VALIDASI BIO
# ===========================================================================

def validasi_bio(chunks):
    errors = 0              # Counter jumlah pelanggaran aturan BIO
    for chunk in chunks:    # Iterasi setiap chunk
        prev = 'O'          # Inisialisasi label sebelumnya sebagai 'O' (bukan entitas)
        for item in chunk['bio']:         # Iterasi setiap token dalam chunk
            label = item['label']         # Ambil label token saat ini
            if label.startswith('I-'):    # Jika label adalah lanjutan entitas (I-)
                tipe = label[2:]          # Ambil tipe entitas setelah prefix 'I-'
                if prev != f'B-{tipe}' and prev != f'I-{tipe}':
                    # Jika label sebelumnya bukan B- atau I- dari tipe yang sama (urutan BIO tidak valid)
                    errors += 1           # Tambah hitungan error
            prev = label                  # Perbarui label sebelumnya untuk iterasi berikutnya
    return errors                         # Kembalikan total jumlah pelanggaran BIO


# ===========================================================================
# GABUNG + SPLIT
# ===========================================================================

def gabung_dan_split(folder, output_dir, rasio_train, rasio_dev, seed):
    folder = Path(folder)                  # Konversi string folder ke objek Path
    files  = sorted(folder.glob('*.conll'))  # Cari semua file .conll dalam folder dan urutkan

    if not files:                          # Jika tidak ada file .conll yang ditemukan
        print(f"⚠️  Tidak ada file .conll di folder: {folder}")
        return                             # Hentikan fungsi

    # Baca semua file
    semua_chunk = []                       # List untuk menampung semua chunk dari seluruh file
    for f in files:                        # Iterasi setiap file .conll yang ditemukan
        chunks = baca_conll(f)             # Baca chunk dari file tersebut
        semua_chunk.extend(chunks)         # Tambahkan semua chunk ke list gabungan
        print(f"  ✓ {f.name:50s}: {len(chunks)} chunk dibaca")   # Tampilkan nama file dan jumlah chunk

    print(f"\nTotal chunk gabungan : {len(semua_chunk)}")   # Tampilkan total chunk dari semua file

    # Validasi
    errors = validasi_bio(semua_chunk)             # Jalankan validasi aturan BIO pada semua chunk
    print(f"BIO error            : {errors}")      # Tampilkan jumlah pelanggaran BIO yang ditemukan

    # Split
    random.seed(seed)                      # Tetapkan seed random agar hasil shuffle dapat direproduksi
    random.shuffle(semua_chunk)            # Acak urutan semua chunk secara acak

    n       = len(semua_chunk)             # Hitung total jumlah chunk
    n_train = int(n * rasio_train)         # Hitung jumlah chunk untuk data training
    n_dev   = int(n * rasio_dev)           # Hitung jumlah chunk untuk data validasi

    split = {
        'train': semua_chunk[:n_train],                    # Ambil n_train chunk pertama untuk training
        'dev'  : semua_chunk[n_train:n_train + n_dev],     # Ambil n_dev chunk berikutnya untuk validasi
        'test' : semua_chunk[n_train + n_dev:],            # Sisa chunk digunakan untuk pengujian
    }

    out = Path(output_dir)                 # Konversi string output_dir ke objek Path
    out.mkdir(parents=True, exist_ok=True) # Buat folder output beserta parent-nya jika belum ada

    print(f"\nSplit train/dev/test:")
    for nama, data in split.items():       # Iterasi setiap split (train, dev, test)
        path = out / f'{nama}.conll'       # Tentukan path file output untuk split ini
        tulis_conll(data, str(path))       # Tulis chunk split ke file CoNLL
        n_entitas = sum(
            1 for chunk in data
            for item in chunk['bio']
            if item['label'].startswith('B-')   # Hitung jumlah entitas (hanya token berlabel B-)
        )
        print(f"  ✓ {nama:5s}: {len(data):3d} chunk, {n_entitas} entitas → {path}")
        # Tampilkan nama split, jumlah chunk, jumlah entitas, dan path file output

    print(f"\n  Total: {n} chunk "
          f"(train={len(split['train'])} "     # Tampilkan jumlah chunk training
          f"dev={len(split['dev'])} "          # Tampilkan jumlah chunk validasi
          f"test={len(split['test'])})")        # Tampilkan jumlah chunk pengujian


# ===========================================================================
# ENTRY POINT
# ===========================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Gabung CoNLL dari folder dan split')
    # Buat parser argumen dengan deskripsi singkat program
    parser.add_argument('--folder',      required=True, help='Folder berisi file .conll')
    # Argumen wajib berupa path folder yang berisi file-file .conll
    parser.add_argument('--output-dir',  default='hasil_conll', help='Folder output (default: hasil_conll)')
    # Argumen opsional folder output; default 'hasil_conll'
    parser.add_argument('--rasio-train', type=float, default=0.7,  help='Rasio train (default: 0.7)')
    # Argumen opsional rasio data training bertipe float; default 0.7 (70%)
    parser.add_argument('--rasio-dev',   type=float, default=0.15, help='Rasio dev (default: 0.15)')
    # Argumen opsional rasio data validasi bertipe float; default 0.15 (15%)
    parser.add_argument('--seed',        type=int,   default=42,   help='Random seed (default: 42)')
    # Argumen opsional random seed bertipe integer; default 42
    args = parser.parse_args()             # Parse semua argumen yang diberikan dari command-line

    gabung_dan_split(
        folder      = args.folder,         # Teruskan path folder input ke fungsi utama
        output_dir  = args.output_dir,     # Teruskan folder output ke fungsi utama
        rasio_train = args.rasio_train,    # Teruskan rasio training ke fungsi utama
        rasio_dev   = args.rasio_dev,      # Teruskan rasio validasi ke fungsi utama
        seed        = args.seed,           # Teruskan random seed ke fungsi utama
    )

    print("\n✅ Selesai.")                  # Tampilkan pesan bahwa seluruh proses telah selesai