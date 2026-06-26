import pandas as pd
import json

def csv_ke_json(path_csv: str, output: str):
    df = pd.read_csv(path_csv, sep=';')
    
    hasil = []
    for _, row in df.iterrows():
        teks = str(row.get('teks', '')).strip()
        if teks and teks != 'nan':
            hasil.append({"text": teks})
    
    with open(output, 'w', encoding='utf-8') as out:
        json.dump(hasil, out, ensure_ascii=False, indent=2)
    
    print(f"✓ Selesai → {output} ({len(hasil)} data)")

csv_ke_json(
    path_csv = r"D:\KULIAH ADEL\SEMESTER 6\NLP\praktikum\venv39\projek akhir\data\chunks\chunks_dokumen_2\chunks_ringkas_02.csv",
    output   = "label_studio_input.json"
)