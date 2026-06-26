# ===========================================================================
# KONVERSI PDF KE TXT
# ===========================================================================

import argparse
from pathlib import Path

import pdfplumber


# ===========================================================================
# FUNGSI KONVERSI
# ===========================================================================

def pdf_ke_txt(path_pdf, output_txt=None):

    teks_hasil = []

    # ==========================================================
    # BACA PDF
    # ==========================================================

    with pdfplumber.open(path_pdf) as pdf:

        total_halaman = len(pdf.pages)

        print(f"\nTotal halaman: {total_halaman}")

        for i, halaman in enumerate(pdf.pages):

            print(f"Membaca halaman {i+1}...")

            teks = halaman.extract_text()

            if teks:
                teks_hasil.append(teks)

    # ==========================================================
    # GABUNGKAN SEMUA HALAMAN
    # ==========================================================

    teks_final = "\n".join(teks_hasil)

    # ==========================================================
    # NAMA OUTPUT
    # ==========================================================

    if output_txt is None:

        output_txt = (
            Path(path_pdf).stem + ".txt"
        )

    # ==========================================================
    # SIMPAN TXT
    # ==========================================================

    with open(
        output_txt,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(teks_final)

    print(f"\n✓ File TXT berhasil disimpan")
    print(f"→ {output_txt}")


# ===========================================================================
# MAIN
# ===========================================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Konversi PDF ke TXT"
    )

    parser.add_argument(

        "--pdf",

        required=True,

        help="Path file PDF"
    )

    parser.add_argument(

        "--output",

        default=None,

        help="Nama file output TXT"
    )

    args = parser.parse_args()

    pdf_ke_txt(

        args.pdf,

        args.output
    )