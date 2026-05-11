def compute_metrics(results):
    TP = FP = TN = FN = 0

    for r in results:
        true = r["true"]
        pred = r["pred"]

        if true == pred:
            TP += 1
        else:
            if pred is None:
                FN += 1
            else:
                FP += 1

    total = TP + TN + FP + FN

    accuracy = TP / total if total else 0
    FAR = FP / (FP + TN) if (FP + TN) else 0
    FRR = FN / (FN + TP) if (FN + TP) else 0
    GAR = 1 - FRR

    return {
        "accuracy": accuracy,
        "FAR": FAR,
        "FRR": FRR,
        "GAR": GAR,
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN,
        "total": total
    }