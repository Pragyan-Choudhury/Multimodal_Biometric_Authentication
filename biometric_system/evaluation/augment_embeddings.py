import numpy as np

def normalize(v):
    return v / (np.linalg.norm(v) + 1e-8)


# ───────────────── FACE AUGMENTATION ─────────────────

def augment_face_embedding(emb, n=10):
    variants = []

    for _ in range(n):
        noise = np.random.normal(0, 0.03, emb.shape)
        new_emb = emb + noise

        # simulate slight scaling
        scale = np.random.uniform(0.95, 1.05)
        new_emb = new_emb * scale

        variants.append(normalize(new_emb))

    return variants


# ───────────────── VOICE AUGMENTATION ─────────────────

def augment_voice_embedding(emb, n=10):
    variants = []

    for _ in range(n):
        noise = np.random.normal(0, 0.02, emb.shape)
        new_emb = emb + noise

        variants.append(normalize(new_emb))

    return variants


# ───────────────── FULL EXPANSION ─────────────────

def expand_embeddings(face_dict, voice_dict):
    new_face = {}
    new_voice = {}

    for pid, embs in face_dict.items():
        expanded = []
        for e in embs:
            expanded.extend(augment_face_embedding(e, n=5))
        new_face[pid] = expanded

    for pid, embs in voice_dict.items():
        expanded = []
        for e in embs:
            expanded.extend(augment_voice_embedding(e, n=5))
        new_voice[pid] = expanded

    return new_face, new_voice