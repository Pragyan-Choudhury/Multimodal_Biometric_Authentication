# import sys
# import os
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# import json
# import numpy as np
# import matplotlib.pyplot as plt

# from loader import load_data
# from test_cases import generate_test_cases
# from metrics import compute_metrics

# from memory.database import find_best_face_match, find_best_voice_match


# def run_evaluation():
#     face_embs, face_ids, voice_data = load_data()

#     test_cases = generate_test_cases(face_embs, face_ids, voice_data)

#     results = []

#     for case in test_cases:
#         face_id, face_score = find_best_face_match(case["face_emb"])
#         voice_id, voice_score, _ = find_best_voice_match(case["voice_emb"])

#         # Fusion (same as your system)
#         pred = face_id if (face_id and face_id == voice_id) else None

#         results.append({
#             "type": case["type"],
#             "true": case["true"],
#             "pred": pred,
#             "face_score": float(face_score),
#             "voice_score": float(voice_score)
#         })

#     metrics = compute_metrics(results)

#     print("\n===== RESULTS =====")
#     for k, v in metrics.items():
#         print(f"{k}: {v}")

#     # Save results
#     with open("evaluation/results/report.json", "w") as f:
#         json.dump({"metrics": metrics, "results": results}, f, indent=4)

#     plot_scores(results)


# def plot_scores(results):
#     face_scores = [r["face_score"] for r in results]
#     voice_scores = [r["voice_score"] for r in results]

#     plt.figure()
#     plt.hist(face_scores, bins=20)
#     plt.title("Face Score Distribution")
#     plt.xlabel("Cosine Similarity")
#     plt.ylabel("Frequency")
#     plt.savefig("evaluation/results/face_scores.png")

#     plt.figure()
#     plt.hist(voice_scores, bins=20)
#     plt.title("Voice Score Distribution")
#     plt.xlabel("Cosine Similarity")
#     plt.ylabel("Frequency")
#     plt.savefig("evaluation/results/voice_scores.png")

#     print("\nPlots saved in evaluation/results/")


# if __name__ == "__main__":
#     run_evaluation()
from augment_embeddings import expand_embeddings
face_embs, voice_embs = expand_embeddings(face_embs, voice_embs)
def compute_fusion_metrics(face_embs, voice_embs):
    from itertools import combinations

    common = set(face_embs.keys()) & set(voice_embs.keys())
    if len(common) < 2:
        print("[Fusion] Need at least 2 users")
        return {}

    FACE_THRESHOLD = 0.75
    VOICE_THRESHOLD = 0.70

    TP = FP = TN = FN = 0

    for p1, p2 in combinations(common, 2):

        # Genuine pairs
        for f1 in face_embs[p1][:3]:
            for f2 in face_embs[p1][:3]:
                if np.array_equal(f1, f2):
                    continue

                for v1 in voice_embs[p1][:2]:
                    for v2 in voice_embs[p1][:2]:

                        fs = cosine(f1, f2)
                        vs = cosine(v1, v2)

                        # Fusion decision
                        if fs > FACE_THRESHOLD and vs > VOICE_THRESHOLD:
                            TP += 1
                        else:
                            FN += 1

        # Imposter pairs
        for f1 in face_embs[p1][:3]:
            for f2 in face_embs[p2][:3]:
                for v1 in voice_embs[p1][:2]:
                    for v2 in voice_embs[p2][:2]:

                        fs = cosine(f1, f2)
                        vs = cosine(v1, v2)

                        if fs > FACE_THRESHOLD and vs > VOICE_THRESHOLD:
                            FP += 1
                        else:
                            TN += 1

    total = TP + TN + FP + FN

    accuracy = (TP + TN) / total
    FAR = FP / (FP + TN) if (FP + TN) else 0
    FRR = FN / (FN + TP) if (FN + TP) else 0

    print("\n===== FUSION (REALISTIC) =====")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"FAR: {FAR:.4f}")
    print(f"FRR: {FRR:.4f}")

    return {
        "accuracy": accuracy,
        "FAR": FAR,
        "FRR": FRR,
        "TP": TP,
        "FP": FP,
        "TN": TN,
        "FN": FN
    }