# τ 적용 -> 엣지 CSV
# results/E1/ag_E1_edges.csv

import csv, sys, os

SRC  = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
DEFAULT_PAIRS = os.path.join(ROOT, "data_csv", "ag_E1_pairs_test__5000.csv")
DEFAULT_PREDS = os.path.join(ROOT, "results", "E1", "ag_E1_preds_test_5000.csv")
DEFAULT_OUT   = os.path.join(ROOT, "results", "E1", "ag_E1_edges.csv")
DEFAULT_TAU   = 0.3

def main(inp_pairs_csv, inp_preds_csv, out_edges_csv, tau: float):
    os.makedirs(os.path.dirname(out_edges_csv), exist_ok=True)
    with open(inp_pairs_csv, newline="", encoding="utf-8") as f:
        texts = {r["pair_id"]: (r["a_text"], r["b_text"], r["split"]) for r in csv.DictReader(f)}
    with open(inp_preds_csv, newline="", encoding="utf-8") as p, \
         open(out_edges_csv, "w", newline="", encoding="utf-8") as g:
        rd = csv.DictReader(p)
        w  = csv.DictWriter(g, fieldnames=["src_doc_id","dst_doc_id","conf"])
        w.writeheader()
        kept = 0
        for r in rd:
            if r["pred"] == "true" and float(r["conf"]) >= tau and r["pair_id"] in texts:
                pid = r["pair_id"]
                w.writerow({"src_doc_id": pid+"_A", "dst_doc_id": pid+"_B", "conf": r["conf"]})
                kept += 1
    print(f"Wrote: {out_edges_csv} (edges={kept}, tau={tau})")

if __name__ == "__main__":
    # python src/11_e1_build_edges.py [pairs_csv] [preds_csv] [out_csv] [tau]
    args  = sys.argv[1:]
    pairs = args[0] if len(args)>=1 else DEFAULT_PAIRS
    preds = args[1] if len(args)>=2 else DEFAULT_PREDS
    out   = args[2] if len(args)>=3 else DEFAULT_OUT
    tau   = float(args[3]) if len(args)>=4 else DEFAULT_TAU

    print("[CONFIG] 11_e1_build_edges")
    print("  pairs :", pairs)
    print("  preds :", preds)
    print("  out   :", out)
    print("  tau   :", tau)

    main(pairs, preds, out, tau)
