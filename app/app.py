"""
Web demo: Klasifikasi Sentimen Ulasan Hotel di Eropa (BiLSTM vs DistilBERT)

Jalankan:  python app.py   ->   http://127.0.0.1:5000
"""
import os

# Harus diatur SEBELUM TensorFlow diimpor (DistilBERT versi TF butuh Keras lama / tf_keras).
# BiLSTM tetap dimuat lewat paket `keras` (Keras 3), jadi keduanya bisa berjalan bersamaan.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

sys.path.insert(0, str(ASSETS_DIR))
from preprocess_text import clean_lstm, clean_raw  # noqa: E402  (fungsi yang sama dengan saat training)

MAX_CHARS = 2000
MIN_CHARS = 3
# Hasil dinyatakan "Netral / Ambigu" jika kedua model berbeda pendapat, atau jika keyakinan
# salah satu model di bawah ambang ini. Ini aturan di level aplikasi (bukan kelas hasil training).
AMBIGUOUS_BELOW = float(os.environ.get("AMBIGUOUS_BELOW", 0.70))
LIME_SAMPLES = {"bilstm": 800, "distilbert": 250}  # makin besar makin stabil, tapi makin lambat

app = Flask(__name__)
infer_lock = threading.Lock()  # TensorFlow tidak aman dipanggil paralel dari banyak thread


def find_dir(root, marker):
    """Cari folder yang berisi file `marker`. Toleran terhadap folder bersarang
    (mis. distilbert_model/distilbert_model/) yang sering muncul setelah ekstrak zip dari Drive."""
    root = Path(root)
    if not root.exists():
        return None
    if (root / marker).exists():
        return root
    for found in sorted(root.rglob(marker)):
        return found.parent
    return None


# --------------------------------------------------------------------------- model wrappers
class BiLSTMModel:
    key, name = "bilstm", "BiLSTM"

    def __init__(self):
        import keras

        self.model = keras.models.load_model(MODELS_DIR / "bilstm_model.keras")
        vocab = json.load(open(ASSETS_DIR / "vocab.json", encoding="utf-8"))
        cfg = json.load(open(ASSETS_DIR / "config.json", encoding="utf-8"))
        self.index = {w: i for i, w in enumerate(vocab)}
        self.max_len = cfg["max_len"]

    def _encode(self, text):
        ids = [self.index.get(w, 1) for w in clean_lstm(text).split()][: self.max_len]
        return ids + [0] * (self.max_len - len(ids))

    def prob_positive(self, texts):
        ids = np.array([self._encode(t) for t in texts], dtype="int32")
        return self.model.predict(ids, batch_size=256, verbose=0).ravel()


class DistilBertModel:
    key, name = "distilbert", "DistilBERT"

    def __init__(self):
        from transformers import DistilBertTokenizerFast, TFDistilBertForSequenceClassification

        # Pakai folder lokal jika ada; jika tidak, ambil dari Hugging Face Hub (untuk deployment)
        repo = os.environ.get("DISTILBERT_HF_REPO")
        local_model = find_dir(MODELS_DIR / "distilbert_model", "config.json")
        local_tok = find_dir(MODELS_DIR / "distilbert_tokenizer", "tokenizer_config.json")
        model_src = str(local_model) if local_model else repo
        tok_src = str(local_tok) if local_tok else repo
        if not model_src or not tok_src:
            raise FileNotFoundError("Folder models/distilbert_model tidak ditemukan dan DISTILBERT_HF_REPO belum diatur")

        self.tokenizer = DistilBertTokenizerFast.from_pretrained(tok_src)
        try:
            self.model = TFDistilBertForSequenceClassification.from_pretrained(model_src)
        except Exception:
            self.model = TFDistilBertForSequenceClassification.from_pretrained(model_src, from_pt=True)
        self.max_len = json.load(open(ASSETS_DIR / "distilbert_config.json", encoding="utf-8"))["max_len"]

    def prob_positive(self, texts, chunk=32):
        import tensorflow as tf

        out = []
        for i in range(0, len(texts), chunk):
            enc = self.tokenizer(
                [clean_raw(t) for t in texts[i : i + chunk]],
                truncation=True, padding=True, max_length=self.max_len, return_tensors="tf",
            )
            logits = self.model(dict(enc), training=False).logits
            out.append(tf.nn.softmax(logits, axis=-1).numpy()[:, 1])
        return np.concatenate(out)


MODELS, LOAD_ERRORS = {}, {}
for cls in (BiLSTMModel, DistilBertModel):
    try:
        t0 = time.time()
        MODELS[cls.key] = cls()
        print(f"[OK]   {cls.name} dimuat dalam {time.time() - t0:.1f} detik")
    except Exception as e:  # aplikasi tetap jalan dengan model yang tersedia
        LOAD_ERRORS[cls.key] = f"{type(e).__name__}: {e}"
        print(f"[GAGAL] {cls.name}: {LOAD_ERRORS[cls.key]}")


# --------------------------------------------------------------------------- helpers
def read_json(path):
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return None


def get_text():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()
    if len(text) < MIN_CHARS:
        return None, (jsonify(error=f"Teks terlalu pendek (minimal {MIN_CHARS} karakter)."), 400)
    return text[:MAX_CHARS], None


def describe(p):
    positive = p >= 0.5
    return {
        "label": "Positif" if positive else "Negatif",
        "prob_positive": round(float(p), 4),
        "confidence": round(float(p if positive else 1 - p), 4),
    }


def build_verdict(results, threshold=None):
    """Gabungkan hasil tiap model menjadi satu keputusan akhir."""
    thr = AMBIGUOUS_BELOW if threshold is None else threshold
    items = list(results.values())
    labels = {r["label"] for r in items}
    mean_conf = sum(r["confidence"] for r in items) / len(items)
    weakest = min(items, key=lambda r: r["confidence"])

    if len(labels) > 1:
        parts = " sedangkan ".join(f"{r['name']} menilai {r['label']} ({r['confidence']:.0%})" for r in items)
        return {"kind": "ambiguous", "label": "Netral / Ambigu", "confidence": round(mean_conf, 4),
                "reason": f"Kedua model berbeda pendapat: {parts}. Ulasan ini kemungkinan bernada campuran."}

    label = items[0]["label"]
    single = len(items) == 1
    if weakest["confidence"] < thr:
        if single:
            reason = (f"{weakest['name']} menilai {label}, tetapi keyakinannya hanya {weakest['confidence']:.0%} "
                      f"(di bawah ambang {thr:.0%}). Hanya satu model yang aktif.")
        else:
            reason = (f"Kedua model sama-sama menilai {label}, tetapi keyakinan {weakest['name']} hanya "
                      f"{weakest['confidence']:.0%} (di bawah ambang {thr:.0%}). Ulasan ini kurang jelas.")
        return {"kind": "ambiguous", "label": "Netral / Ambigu", "confidence": round(mean_conf, 4), "reason": reason}

    if single:
        reason = f"{items[0]['name']} menilai {label} dengan keyakinan {mean_conf:.0%}. Hanya satu model yang aktif."
    else:
        reason = f"Kedua model sepakat menilai {label} dengan keyakinan rata-rata {mean_conf:.0%}."
    return {"kind": "positive" if label == "Positif" else "negative", "label": label,
            "confidence": round(mean_conf, 4), "reason": reason}


# --------------------------------------------------------------------------- routes
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/healthz")
def healthz():
    return jsonify(status="ok", models=list(MODELS))


@app.route("/api/status")
def status():
    return jsonify(
        loaded={k: m.name for k, m in MODELS.items()},
        errors=LOAD_ERRORS,
        ambiguous_below=AMBIGUOUS_BELOW,
        metrics={k: read_json(RESULTS_DIR / f"{k}_metrics.json") for k in ("bilstm", "distilbert")},
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    text, err = get_text()
    if err:
        return err
    if not MODELS:
        return jsonify(error="Belum ada model yang termuat. Cek folder models/."), 503

    results = {}
    for key, model in MODELS.items():
        t0 = time.time()
        with infer_lock:
            p = model.prob_positive([text])[0]
        results[key] = {**describe(p), "name": model.name, "latency_ms": round((time.time() - t0) * 1000, 1)}

    labels = {r["label"] for r in results.values()}
    return jsonify(text=text, results=results, verdict=build_verdict(results),
                   agree=len(labels) == 1 if len(results) > 1 else None, errors=LOAD_ERRORS)


@app.route("/api/explain", methods=["POST"])
def explain():
    from lime.lime_text import LimeTextExplainer

    text, err = get_text()
    if err:
        return err
    key = str((request.get_json(silent=True) or {}).get("model", ""))
    model = MODELS.get(key)
    if model is None:
        return jsonify(error=f"Model '{key}' tidak tersedia."), 404

    def predict_fn(texts):
        with infer_lock:
            p = model.prob_positive(list(texts))
        return np.column_stack([1 - p, p])

    t0 = time.time()
    explainer = LimeTextExplainer(class_names=["Negatif", "Positif"], random_state=42)
    exp = explainer.explain_instance(text, predict_fn, num_features=10, num_samples=LIME_SAMPLES[key], labels=(1,))
    words = [{"word": w, "weight": round(float(v), 4)} for w, v in exp.as_list(label=1)]
    return jsonify(model=model.name, words=words, seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=port, debug=False, threaded=True)
