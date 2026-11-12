# src/09_e1_val_sweep.py
# 목적: VAL 예측 결과(preds CSV)를 이용해 τ 후보별 Precision/Recall/F1을 계산하고
#       콘솔에 표 형태로 출력 + 추천 τ(PR-F1 기준)를 알려준다.
# 출력 파일은 따로 만들지 않음(콘솔 출력만).

import csv, sys, os

# 기본 경로
SRC  = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
DEFAULT_PREDS = os.path.join(ROOT, "results", "E1", "ag_E1_preds_val_300.csv")
DEFAULT_PAIRS = os.path.join(ROOT, "data_csv", "ag_E1_pairs_val_300.csv")
CANDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]

def load_gold(pairs_csv):
    gold = {}
    with open(pairs_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gold[r["pair_id"]] = (r["label_same"].lower() == "true")
    return gold

def load_preds(preds_csv, gold):
    preds = []
    with open(preds_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pid = r.get("pair_id")
            if pid not in gold:
                continue
            try:
                conf = float(r["conf"])
            except:
                continue
            pred_true = (r["pred"].lower() == "true")
            preds.append((gold[pid], conf, pred_true))
    return preds

def pr_f1_at_tau(preds, t):
    # pred=true & conf>=t 인 것만 채택
    keep = [(g, p) for (g, conf, p) in preds if (p and conf >= t)]
    tp = sum(1 for g, p in keep if g is True)
    fp = sum(1 for g, p in keep if g is False)
    fn = sum(1 for (g, conf, p) in preds if g is True and not (p and conf >= t))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = (2*prec*rec)/(prec+rec) if (prec+rec) > 0 else 0.0
    # 추가: 클래스 불균형에 강한 지표들
    tn = sum(1 for (g, conf, p) in preds
             if g is False and not (p and conf >= t))

    # Balanced Accuracy
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    sensitivity = rec  # = recall
    balanced_acc = (sensitivity + specificity) / 2

    # Matthews Correlation Coefficient (MCC)
    numerator = (tp * tn) - (fp * fn)
    denominator = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    mcc = numerator / denominator if denominator > 0 else 0.0

    return prec, rec, f1, balanced_acc, mcc, len(keep)


def main(preds_csv, pairs_csv, cands=CANDS):
    print("[CONFIG] 09_e1_val_sweep")
    print("  preds :", preds_csv)
    print("  pairs :", pairs_csv)
    print("  taus  :", ", ".join(f"{x:.2f}" for x in cands))

    if not os.path.isfile(preds_csv): raise FileNotFoundError(f"예측 CSV 없음: {preds_csv}")
    if not os.path.isfile(pairs_csv): raise FileNotFoundError(f"라벨 CSV 없음: {pairs_csv}")

    gold = load_gold(pairs_csv)
    preds = load_preds(preds_csv, gold)

    best_f1, best_tau = -1.0, None
    best_mcc, best_tau_mcc = -2.0, None  # MCC는 -1~1 범위

    print("\nτ, kept, P, R, F1, BalAcc, MCC")
    for t in cands:
        P, R, F1, BA, MCC, kept = pr_f1_at_tau(preds, t)
        print(f"{t:.2f}, {kept}, {P:.3f}, {R:.3f}, {F1:.3f}, {BA:.3f}, {MCC:.3f}")

        if F1 > best_f1:
            best_f1, best_tau = F1, t

        if MCC > best_mcc:
            best_mcc, best_tau_mcc = MCC, t

    print(f"\nRECOMMENDED τ={best_tau:.2f} (by F1={best_f1:.3f})")
    print(f"RECOMMENDED τ={best_tau_mcc:.2f} (by MCC={best_mcc:.3f})")

if __name__ == "__main__":
    # 실행 예(인자 없으면 기본값 사용):
    #   python src/09_e1_val_sweep.py
    # 또는 경로 지정:
    #   python src/09_e1_val_sweep.py results/E1/ag_E1_preds_val_300.csv data_csv/ag_E1_pairs_val_300.csv
    args = sys.argv[1:]
    preds = args[0] if len(args) >= 1 else DEFAULT_PREDS
    pairs = args[1] if len(args) >= 2 else DEFAULT_PAIRS
    main(preds, pairs)
