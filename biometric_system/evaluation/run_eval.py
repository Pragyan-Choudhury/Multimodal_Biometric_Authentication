# evaluation/run_eval.py

import os
import sys
import pickle
import sqlite3
import numpy as np
import cv2
from pathlib import Path
from itertools import combinations
from sklearn.metrics import roc_curve, auc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

DB_PATH = Path("store/biometric.db")
CAPTURES = Path("captures")
OUT_DIR = Path("evaluation/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ================= DB =================

def get_conn():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def load_face_embeddings_from_db():
    conn = get_conn()
    rows = conn.execute("SELECT person_id, vector FROM face_embeddings").fetchall()
    conn.close()
    result = {}
    for r in rows:
        vec = np.frombuffer(r["vector"], dtype=np.float32).copy()
        result.setdefault(r["person_id"], []).append(vec)
    return result


def load_voice_embeddings_from_db():
    conn = get_conn()
    rows = conn.execute("SELECT person_id, voice_blob FROM persons").fetchall()
    conn.close()
    result = {}
    for r in rows:
        if r["voice_blob"] is None:
            continue
        embs = pickle.loads(r["voice_blob"])
        if not isinstance(embs, list):
            embs = [embs]
        result[r["person_id"]] = [np.array(e).flatten() for e in embs]
    return result


# ================= AUGMENTATION =================

def normalize(v):
    return v / (np.linalg.norm(v) + 1e-8)


def augment_face_embeddings(face_dict, n=5):
    new_dict = {}
    for pid, embs in face_dict.items():
        expanded = []
        for e in embs:
            expanded.append(e)
            for _ in range(n):
                noise = np.random.normal(0, 0.03, e.shape)
                new = normalize(e + noise)
                expanded.append(new)
        new_dict[pid] = expanded
    return new_dict


def augment_voice_embeddings(voice_dict, n=5):
    new_dict = {}
    for pid, embs in voice_dict.items():
        expanded = []
        for e in embs:
            expanded.append(e)
            for _ in range(n):
                noise = np.random.normal(0, 0.02, e.shape)
                new = normalize(e + noise)
                expanded.append(new)
        new_dict[pid] = expanded
    return new_dict


# ================= CORE =================

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def compute_pairs(embs):
    genuine, impostor = [], []
    people = list(embs.keys())

    for pid in people:
        for e1, e2 in combinations(embs[pid], 2):
            genuine.append(cosine(e1, e2))

    for p1, p2 in combinations(people, 2):
        for e1 in embs[p1]:
            for e2 in embs[p2]:
                impostor.append(cosine(e1, e2))

    return np.array(genuine), np.array(impostor)


# ================= METRICS =================

def compute_metrics(genuine, impostor, label):
    y_true = np.concatenate([np.ones(len(genuine)), np.zeros(len(impostor))])
    y_score = np.concatenate([genuine, impostor])

    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    fnr = 1 - tpr
    eer_idx = np.argmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2

    print("\n====", label, "====")
    print("AUC:", round(roc_auc, 4))
    print("EER:", round(eer, 4))
    print("Genuine mean:", round(genuine.mean(), 4))
    print("Impostor mean:", round(impostor.mean(), 4))

    return {
        "auc": round(roc_auc, 4),
        "eer": round(eer, 4),
        "genuine_mean": float(genuine.mean()),
        "impostor_mean": float(impostor.mean())
    }


# ================= FUSION =================

def compute_fusion(face, voice):
    people = list(set(face.keys()) & set(voice.keys()))

    FACE_THR = 0.75
    VOICE_THR = 0.70

    TP = FP = TN = FN = 0

    for p in people:
        for f1, f2 in combinations(face[p][:5], 2):
            for v1, v2 in combinations(voice[p][:5], 2):
                if cosine(f1, f2) > FACE_THR and cosine(v1, v2) > VOICE_THR:
                    TP += 1
                else:
                    FN += 1

    for p1, p2 in combinations(people, 2):
        for f1 in face[p1][:3]:
            for f2 in face[p2][:3]:
                for v1 in voice[p1][:3]:
                    for v2 in voice[p2][:3]:
                        if cosine(f1, f2) > FACE_THR and cosine(v1, v2) > VOICE_THR:
                            FP += 1
                        else:
                            TN += 1

    total = TP + TN + FP + FN

    print("\n==== FUSION ====")
    print("Accuracy:", (TP + TN) / total)
    print("FAR:", FP / (FP + TN) if FP + TN else 0)
    print("FRR:", FN / (FN + TP) if FN + TP else 0)

    return {
        "accuracy": (TP + TN) / total,
        "FAR": FP / (FP + TN) if FP + TN else 0,
        "FRR": FN / (FN + TP) if FN + TP else 0
    }


# ================= MAIN =================

def main():
    summary = {}

    print("\nLoading data...")
    face = load_face_embeddings_from_db()
    voice = load_voice_embeddings_from_db()

    # 🔥 APPLY AUGMENTATION HERE
    face = augment_face_embeddings(face)
    voice = augment_voice_embeddings(voice)

    # Face
    g, i = compute_pairs(face)
    summary["face"] = compute_metrics(g, i, "FACE")

    # Voice
    if len(voice) >= 2:
        g, i = compute_pairs(voice)
        summary["voice"] = compute_metrics(g, i, "VOICE")

    # Fusion
    if face and voice:
        summary["fusion"] = compute_fusion(face, voice)

    with open(OUT_DIR / "final_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved results to evaluation/results/final_summary.json")


if __name__ == "__main__":
    main()