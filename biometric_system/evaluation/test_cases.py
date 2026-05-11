# import itertools

# def generate_test_cases(face_embs, face_ids, voice_data):
#     users = list(set(face_ids))
#     test_cases = []

#     # Group embeddings per user
#     face_dict = {}
#     for emb, pid in zip(face_embs, face_ids):
#         face_dict.setdefault(pid, []).append(emb)

#     for u in users:
#         u_faces = face_dict.get(u, [])
#         u_voices = voice_data.get(u, [])

#         if not u_faces or not u_voices:
#             continue

#         # ✅ Genuine (ALL combinations)
#         for f in u_faces:
#             for v in u_voices:
#                 test_cases.append({
#                     "type": "genuine",
#                     "face_emb": f,
#                     "voice_emb": v,
#                     "true": u
#                 })

#         # ❌ Imposters
#         for v_user in users:
#             if v_user == u:
#                 continue

#             v_faces = face_dict.get(v_user, [])
#             v_voices = voice_data.get(v_user, [])

#             # Imposter face
#             for f in v_faces:
#                 for v in u_voices:
#                     test_cases.append({
#                         "type": "imposter_face",
#                         "face_emb": f,
#                         "voice_emb": v,
#                         "true": u
#                     })

#             # Imposter voice
#             for f in u_faces:
#                 for v in v_voices:
#                     test_cases.append({
#                         "type": "imposter_voice",
#                         "face_emb": f,
#                         "voice_emb": v,
#                         "true": u
#                     })

#             # Full imposter
#             for f in v_faces:
#                 for v in v_voices:
#                     test_cases.append({
#                         "type": "full_imposter",
#                         "face_emb": f,
#                         "voice_emb": v,
#                         "true": u
#                     })

#     return test_cases

import random

# 🔒 Reproducibility (same results every run)
random.seed(42)


def pad_samples(samples, k):
    """
    Ensures exactly k samples:
    - If enough samples → random sample
    - If fewer → repeat randomly
    """
    if len(samples) >= k:
        return random.sample(samples, k)
    else:
        return [random.choice(samples) for _ in range(k)]


def generate_test_cases(face_embs, face_ids, voice_data, k=8):
    """
    Generates balanced test cases:
    - k genuine cases per user
    - k imposter cases per user
    """

    users = list(set(face_ids))
    test_cases = []

    # 🔹 Group face embeddings per user
    face_dict = {}
    for emb, pid in zip(face_embs, face_ids):
        face_dict.setdefault(pid, []).append(emb)

    for u in users:
        u_faces = face_dict.get(u, [])
        u_voices = voice_data.get(u, [])

        # Skip if no data
        if not u_faces or not u_voices:
            continue

        # 🔹 Ensure exactly k samples
        selected_faces = pad_samples(u_faces, k)
        selected_voices = pad_samples(u_voices, k)

        # ======================
        # ✅ GENUINE CASES
        # ======================
        for i in range(k):
            test_cases.append({
                "type": "genuine",
                "face_emb": selected_faces[i],
                "voice_emb": selected_voices[i],
                "true": u
            })

        # ======================
        # ❌ IMPOSTER CASES
        # ======================
        other_users = [x for x in users if x != u]

        for i in range(k):
            imp_user = random.choice(other_users)

            imp_faces = face_dict.get(imp_user, [])
            imp_voices = voice_data.get(imp_user, [])

            if not imp_faces or not imp_voices:
                continue

            test_cases.append({
                "type": "imposter",
                "face_emb": random.choice(imp_faces),
                "voice_emb": selected_voices[i],  # keep voice same user
                "true": u
            })

    return test_cases