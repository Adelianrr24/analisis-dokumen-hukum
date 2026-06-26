"""
finetune_indobert.py
====================
Fine-tuning IndoBERT untuk NER Perda.

Perubahan dari versi sebelumnya:
  - Confusion matrix DIHAPUS.
  - Ditambahkan laporan AKURASI PER ENTITAS (token-level accuracy per tipe)
    yang mencakup: Precision, Recall, F1, Accuracy untuk tiap entitas
    INSTANSI, PASAL, PERATURAN serta nilai makro rata-rata.
"""

import argparse
import numpy as np
from pathlib import Path

import torch
import matplotlib.pyplot as plt
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
)
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)


# ===========================================================================
# KONFIGURASI
# ===========================================================================

MODEL_NAME = "indobenchmark/indobert-base-p1"

LABEL_LIST = [
    "O",
    "B-INSTANSI", "I-INSTANSI",
    "B-PASAL",    "I-PASAL",
    "B-PERATURAN","I-PERATURAN",
]

LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID2LABEL  = {i: label for i, label in enumerate(LABEL_LIST)}

# Tipe entitas yang dilaporkan
TIPE_ENTITAS = ["INSTANSI", "PASAL", "PERATURAN"]


# ===========================================================================
# BACA FILE CONLL
# ===========================================================================

def baca_conll(path):
    contoh, tokens, labels = [], [], []

    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n\r')
            if not line or line.startswith('#'):
                if tokens:
                    contoh.append({'tokens': tokens, 'labels': labels})
                    tokens, labels = [], []
                continue
            parts = line.split('\t')
            if len(parts) == 2:
                token, label = parts
                if label not in LABEL2ID:
                    label = 'O'
                tokens.append(token)
                labels.append(label)

    if tokens:
        contoh.append({'tokens': tokens, 'labels': labels})

    return contoh


# ===========================================================================
# TOKENISASI + ALIGNMENT LABEL
# ===========================================================================

def tokenisasi_dan_align(contoh, tokenizer):
    tokenized    = tokenizer(
        contoh['tokens'],
        truncation          = True,
        is_split_into_words = True,
        max_length          = 512,
    )
    label_ids    = []
    word_ids     = tokenized.word_ids()
    prev_word_id = None

    for word_id in word_ids:
        if word_id is None:
            label_ids.append(-100)
        elif word_id != prev_word_id:
            label_ids.append(LABEL2ID[contoh['labels'][word_id]])
        else:
            label_ids.append(-100)
        prev_word_id = word_id

    tokenized['labels'] = label_ids
    return tokenized


# ===========================================================================
# METRIK EVALUASI (untuk Trainer)
# ===========================================================================

def buat_fungsi_metrik(tokenizer):
    def hitung_metrik(p):
        prediksi, label_asli = p
        prediksi             = np.argmax(prediksi, axis=2)
        pred_bersih, label_bersih = [], []

        for pred_seq, label_seq in zip(prediksi, label_asli):
            pred_row, label_row = [], []
            for pred_id, label_id in zip(pred_seq, label_seq):
                if label_id != -100:
                    pred_row.append(ID2LABEL[pred_id])
                    label_row.append(ID2LABEL[label_id])
            pred_bersih.append(pred_row)
            label_bersih.append(label_row)

        return {
            'precision': precision_score(label_bersih, pred_bersih),
            'recall'   : recall_score(label_bersih, pred_bersih),
            'f1'       : f1_score(label_bersih, pred_bersih),
        }

    return hitung_metrik


# ===========================================================================
# GRAFIK KURVA LOSS
# ===========================================================================

def simpan_kurva_loss(log_history, output_dir):
    """Generate dan simpan grafik training loss, validation loss, dan F1 dev."""
    train_loss, val_loss, f1_dev          = [], [], []
    epochs_train, epochs_val              = [], []

    for log in log_history:
        if 'loss' in log and 'epoch' in log:
            train_loss.append(log['loss'])
            epochs_train.append(log['epoch'])
        if 'eval_loss' in log and 'epoch' in log:
            val_loss.append(log['eval_loss'])
            f1_dev.append(log.get('eval_f1', 0))
            epochs_val.append(log['epoch'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Grafik 1: Training Loss vs Validation Loss
    ax1.plot(epochs_train, train_loss, label='Training Loss',   color='blue',   linewidth=2)
    ax1.plot(epochs_val,   val_loss,   label='Validation Loss', color='orange', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss vs Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Grafik 2: F1-Score Validasi per Epoch
    ax2.plot(epochs_val, f1_dev, label='F1 Validasi', color='green',
             linewidth=2, marker='o', markersize=4)
    if f1_dev:
        best_epoch = epochs_val[f1_dev.index(max(f1_dev))]
        best_f1    = max(f1_dev)
        ax2.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.7,
                    label=f'Best Epoch ({best_epoch:.0f})')
        ax2.annotate(f'F1={best_f1:.3f}',
                     xy=(best_epoch, best_f1),
                     xytext=(best_epoch + 0.5, best_f1 - 0.03),
                     fontsize=9)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('F1-Score')
    ax2.set_title('F1-Score Validasi per Epoch')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = Path(output_dir) / 'kurva_loss.png'
    plt.savefig(str(path), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Kurva loss disimpan → {path}")


# ===========================================================================
# AKURASI PER ENTITAS  (menggantikan confusion matrix)
# ===========================================================================

def _hitung_akurasi_per_tipe(label_bersih, pred_bersih):
    """
    Hitung token-level accuracy, precision, recall, dan F1 untuk setiap
    tipe entitas (INSTANSI, PASAL, PERATURAN) serta makro rata-rata.

    Accuracy per tipe didefinisikan sebagai:
        (TP + TN) / (TP + TN + FP + FN)
    dihitung pada level token, di mana:
        TP = token berlabel B-/I-TIPE yang diprediksi benar
        TN = token BUKAN B-/I-TIPE yang diprediksi bukan TIPE
        FP = token bukan TIPE yang salah diprediksi sebagai TIPE
        FN = token TIPE yang salah diprediksi bukan TIPE
    """
    # Flatten semua token
    y_true = [label for seq in label_bersih for label in seq]
    y_pred = [label for seq in pred_bersih  for label in seq]
    total  = len(y_true)

    hasil = {}
    for tipe in TIPE_ENTITAS:
        tag_set = {f"B-{tipe}", f"I-{tipe}"}

        tp = sum(1 for t, p in zip(y_true, y_pred) if t in tag_set and p in tag_set)
        tn = sum(1 for t, p in zip(y_true, y_pred) if t not in tag_set and p not in tag_set)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t not in tag_set and p in tag_set)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t in tag_set and p not in tag_set)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)
        accuracy  = (tp + tn) / total if total > 0 else 0.0

        hasil[tipe] = {
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "Precision": round(precision, 4),
            "Recall":    round(recall, 4),
            "F1":        round(f1, 4),
            "Accuracy":  round(accuracy, 4),
        }

    # Makro rata-rata
    hasil["MAKRO"] = {
        "Precision": round(np.mean([hasil[t]["Precision"] for t in TIPE_ENTITAS]), 4),
        "Recall":    round(np.mean([hasil[t]["Recall"]    for t in TIPE_ENTITAS]), 4),
        "F1":        round(np.mean([hasil[t]["F1"]        for t in TIPE_ENTITAS]), 4),
        "Accuracy":  round(np.mean([hasil[t]["Accuracy"]  for t in TIPE_ENTITAS]), 4),
    }

    return hasil


def cetak_akurasi_per_entitas(hasil: dict):
    """Cetak tabel akurasi per entitas ke terminal."""
    lebar = 72
    print("\n" + "=" * lebar)
    print("  AKURASI PER ENTITAS  (Token-Level)")
    print("=" * lebar)
    header = f"{'Entitas':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Accuracy':>10}"
    print(header)
    print("-" * lebar)
    for tipe in TIPE_ENTITAS:
        m = hasil[tipe]
        print(
            f"{tipe:<12} "
            f"{m['Precision']:>10.4f} "
            f"{m['Recall']:>10.4f} "
            f"{m['F1']:>10.4f} "
            f"{m['Accuracy']:>10.4f}"
        )
    print("-" * lebar)
    m = hasil["MAKRO"]
    print(
        f"{'MAKRO':<12} "
        f"{m['Precision']:>10.4f} "
        f"{m['Recall']:>10.4f} "
        f"{m['F1']:>10.4f} "
        f"{m['Accuracy']:>10.4f}"
    )
    print("=" * lebar + "\n")


def simpan_grafik_akurasi(hasil: dict, output_dir: str):
    """
    Buat dan simpan grafik batang akurasi per entitas
    (Precision, Recall, F1, Accuracy) untuk tiap tipe entitas.
    """
    tipe_list = TIPE_ENTITAS
    metrik    = ["Precision", "Recall", "F1", "Accuracy"]
    warna     = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    x     = np.arange(len(tipe_list))
    lebar = 0.2

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (metrik_nama, warna_val) in enumerate(zip(metrik, warna)):
        nilai = [hasil[t][metrik_nama] for t in tipe_list]
        bars  = ax.bar(x + i * lebar, nilai, lebar,
                       label=metrik_nama, color=warna_val, alpha=0.85)
        # Label nilai di atas bar
        for bar, val in zip(bars, nilai):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha='center', va='bottom', fontsize=7.5
            )

    ax.set_xlabel('Tipe Entitas', fontsize=12)
    ax.set_ylabel('Skor', fontsize=12)
    ax.set_title('Akurasi Per Entitas — Test Set', fontsize=13, fontweight='bold')
    ax.set_xticks(x + lebar * 1.5)
    ax.set_xticklabels(tipe_list, fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    path = Path(output_dir) / 'akurasi_per_entitas.png'
    plt.savefig(str(path), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Grafik akurasi per entitas disimpan → {path}")


def simpan_laporan_akurasi(hasil: dict, output_dir: str):
    """Simpan tabel akurasi per entitas ke file TXT."""
    lebar = 72
    path  = Path(output_dir) / 'akurasi_per_entitas.txt'
    with open(path, 'w', encoding='utf-8') as f:
        f.write("=" * lebar + "\n")
        f.write("  AKURASI PER ENTITAS  (Token-Level)\n")
        f.write("=" * lebar + "\n")
        header = f"{'Entitas':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Accuracy':>10} {'TP':>6} {'TN':>6} {'FP':>6} {'FN':>6}\n"
        f.write(header)
        f.write("-" * lebar + "\n")
        for tipe in TIPE_ENTITAS:
            m = hasil[tipe]
            f.write(
                f"{tipe:<12} "
                f"{m['Precision']:>10.4f} "
                f"{m['Recall']:>10.4f} "
                f"{m['F1']:>10.4f} "
                f"{m['Accuracy']:>10.4f} "
                f"{m['TP']:>6} "
                f"{m['TN']:>6} "
                f"{m['FP']:>6} "
                f"{m['FN']:>6}\n"
            )
        f.write("-" * lebar + "\n")
        m = hasil["MAKRO"]
        f.write(
            f"{'MAKRO':<12} "
            f"{m['Precision']:>10.4f} "
            f"{m['Recall']:>10.4f} "
            f"{m['F1']:>10.4f} "
            f"{m['Accuracy']:>10.4f}\n"
        )
        f.write("=" * lebar + "\n")
    print(f"✓ Laporan akurasi per entitas → {path}")


# ===========================================================================
# EVALUASI DETAIL DI TEST SET
# ===========================================================================

def evaluasi_test(trainer, dataset_test, output_dir):
    print("\n" + "="*55)
    print("  EVALUASI TEST SET")
    print("="*55)

    hasil      = trainer.predict(dataset_test)
    prediksi   = np.argmax(hasil.predictions, axis=2)
    label_asli = hasil.label_ids

    pred_bersih, label_bersih = [], []

    for pred_seq, label_seq in zip(prediksi, label_asli):
        pred_row, label_row = [], []
        for pred_id, label_id in zip(pred_seq, label_seq):
            if label_id != -100:
                pred_row.append(ID2LABEL[pred_id])
                label_row.append(ID2LABEL[label_id])
        pred_bersih.append(pred_row)
        label_bersih.append(label_row)

    # ── Laporan seqeval (entitas-level) ───────────────────────────────────
    laporan = classification_report(label_bersih, pred_bersih, digits=4)
    print(laporan)

    laporan_path = Path(output_dir) / 'laporan_evaluasi.txt'
    with open(laporan_path, 'w', encoding='utf-8') as f:
        f.write(laporan)
    print(f"✓ Laporan evaluasi (seqeval) → {laporan_path}")

    # ── Akurasi per entitas (token-level) ─────────────────────────────────
    hasil_akurasi = _hitung_akurasi_per_tipe(label_bersih, pred_bersih)
    cetak_akurasi_per_entitas(hasil_akurasi)
    simpan_laporan_akurasi(hasil_akurasi, output_dir)
    simpan_grafik_akurasi(hasil_akurasi, output_dir)

    return label_bersih, pred_bersih


# ===========================================================================
# PIPELINE UTAMA
# ===========================================================================

def jalankan(
    path_train  = 'train.conll',
    path_dev    = 'dev.conll',
    path_test   = 'test.conll',
    output_dir  = 'model_ner',
    epochs      = 25,
    batch_size  = 8,
    lr          = 5e-5,
):
    print(f"Model    : {MODEL_NAME}")
    print(f"Epochs   : {epochs}")
    print(f"Batch    : {batch_size}")
    print(f"Output   : {output_dir}\n")

    # ── 1. Baca data ─────────────────────────────────────────────────────
    print("Membaca data...")
    train_data = baca_conll(path_train)
    dev_data   = baca_conll(path_dev)
    test_data  = baca_conll(path_test)
    print(f"  train : {len(train_data)} chunk")
    print(f"  dev   : {len(dev_data)} chunk")
    print(f"  test  : {len(test_data)} chunk\n")

    # ── 2. Load tokenizer ─────────────────────────────────────────────────
    print("Memuat tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # ── 3. Buat HuggingFace Dataset ───────────────────────────────────────
    def ke_dataset(data):
        return Dataset.from_dict({
            'tokens': [d['tokens'] for d in data],
            'labels': [d['labels'] for d in data],
        })

    dataset = DatasetDict({
        'train': ke_dataset(train_data),
        'dev'  : ke_dataset(dev_data),
        'test' : ke_dataset(test_data),
    })

    # ── 4. Tokenisasi + alignment label ───────────────────────────────────
    print("Tokenisasi data...")
    dataset_tokenized = dataset.map(
        lambda x: tokenisasi_dan_align(x, tokenizer),
        remove_columns=['tokens', 'labels'],
    )

    # ── 5. Load model ─────────────────────────────────────────────────────
    print(f"Memuat model {MODEL_NAME}...")
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels              = len(LABEL_LIST),
        id2label                = ID2LABEL,
        label2id                = LABEL2ID,
        ignore_mismatched_sizes = True,
    )

    # ── 6. Training arguments ─────────────────────────────────────────────
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir                  = output_dir,
        num_train_epochs            = epochs,
        per_device_train_batch_size = batch_size,
        per_device_eval_batch_size  = batch_size,
        learning_rate               = lr,
        weight_decay                = 0.01,
        warmup_ratio                = 0.1,
        eval_strategy               = 'epoch',
        save_strategy               = 'epoch',
        load_best_model_at_end      = True,
        metric_for_best_model       = 'f1',
        logging_dir                 = f'{output_dir}/logs',
        logging_steps               = 10,
        report_to                   = 'none',
    )

    # ── 7. Trainer ────────────────────────────────────────────────────────
    data_collator = DataCollatorForTokenClassification(tokenizer)
    trainer = Trainer(
        model           = model,
        args            = training_args,
        train_dataset   = dataset_tokenized['train'],
        eval_dataset    = dataset_tokenized['dev'],
        tokenizer       = tokenizer,
        data_collator   = data_collator,
        compute_metrics = buat_fungsi_metrik(tokenizer),
    )

    # ── 8. Training ───────────────────────────────────────────────────────
    print("\nMulai training...\n")
    trainer.train()

    # ── 9. Simpan kurva loss ──────────────────────────────────────────────
    simpan_kurva_loss(trainer.state.log_history, output_dir)

    # ── 10. Simpan model terbaik ──────────────────────────────────────────
    model_path = Path(output_dir) / 'model_terbaik'
    trainer.save_model(str(model_path))
    tokenizer.save_pretrained(str(model_path))
    print(f"\n✓ Model terbaik disimpan → {model_path}")

    # ── 11. Evaluasi di test set ──────────────────────────────────────────
    evaluasi_test(trainer, dataset_tokenized['test'], output_dir)

    print("\nSelesai.")
    return trainer

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fine-tuning IndoBERT untuk NER Perda')
    parser.add_argument('--train',      default='train.conll', help='Path train.conll')
    parser.add_argument('--dev',        default='dev.conll',   help='Path dev.conll')
    parser.add_argument('--test',       default='test.conll',  help='Path test.conll')
    parser.add_argument('--output-dir', default='model_ner',   help='Folder output model')
    parser.add_argument('--epochs',     type=int,   default=25,   help='Jumlah epoch (default: 25)')
    parser.add_argument('--batch-size', type=int,   default=8,    help='Batch size (default: 8)')
    parser.add_argument('--lr',         type=float, default=5e-5, help='Learning rate (default: 5e-5)')
    args = parser.parse_args()

    jalankan(
        path_train = args.train,
        path_dev   = args.dev,
        path_test  = args.test,
        output_dir = args.output_dir,
        epochs     = args.epochs,
        batch_size = args.batch_size,
        lr         = args.lr,
    )