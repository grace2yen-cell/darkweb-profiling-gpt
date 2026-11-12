# E2 집계(ON만) + 엔트로피
# results/E2/user_profile_on.csv

import csv, sys, os, json, math

SRC  = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
DEFAULT_IN  = os.path.join(ROOT, "results", "E2", "ag_E2_labels_test_3.csv")
DEFAULT_OUT = os.path.join(ROOT, "results", "E2", "user_profile_on_test_3.csv")

def norm(counter):
    s = sum(counter.values()) or 1
    return {k: v/s for k,v in counter.items()}

def entropy(dist):
    eps = 1e-12
    return -sum(p*math.log2(p+eps) for p in dist.values())

def main(inp_labels, out_csv):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    stats = {}
    with open(inp_labels, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            bid = r["bucket_id"]
            d = stats.setdefault(bid, {"topic":{}, "intent":{}, "tone":{}, "size":0})
            for k in ["topic","intent","tone"]:
                v = r[k] or "unknown"
                d[k][v] = d[k].get(v, 0) + 1
            d["size"] += 1
    with open(out_csv, "w", newline="", encoding="utf-8") as g:
        w = csv.DictWriter(g, fieldnames=["bucket_id","size","topic_json","intent_json","tone_json","topic_entropy"])
        w.writeheader()
        for bid, d in stats.items():
            t,i,o = norm(d["topic"]), norm(d["intent"]), norm(d["tone"])
            w.writerow({
                "bucket_id": bid, "size": d["size"],
                "topic_json": json.dumps(t, ensure_ascii=False),
                "intent_json": json.dumps(i, ensure_ascii=False),
                "tone_json": json.dumps(o, ensure_ascii=False),
                "topic_entropy": f"{entropy(t):.4f}"
            })
    print("Wrote:", out_csv)

if __name__ == "__main__":
    # python src/21_e2_aggregate_on.py [labels_csv] [out_csv]
    args = sys.argv[1:]
    inp  = args[0] if len(args)>=1 else DEFAULT_IN
    out  = args[1] if len(args)>=2 else DEFAULT_OUT

    print("[CONFIG] 21_e2_aggregate_on")
    print("  input :", inp)
    print("  output:", out)

    if not os.path.isfile(inp): raise FileNotFoundError(f"입력 CSV 없음: {inp}")
    out_dir = os.path.dirname(out)
    if out_dir and not os.path.isdir(out_dir): raise FileNotFoundError(f"출력 폴더 없음: {out_dir}")

    main(inp, out)
