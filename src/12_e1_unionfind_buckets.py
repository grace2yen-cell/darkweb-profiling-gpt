# src/12_e1_unionfind_buckets.py
# Union-Find -> 버킷(+텍스트)
# results/E1/ag_E1_buckets_with_text.csv (E2의 입력 데이터)

import csv, sys, os
parent = {}

SRC  = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
DEFAULT_EDGES  = os.path.join(ROOT, "results", "E1", "ag_E1_edges.csv")
DEFAULT_PAIRS  = os.path.join(ROOT, "data_csv", "ag_E1_pairs_test__5000.csv")
DEFAULT_OUTBTX = os.path.join(ROOT, "results", "E1", "ag_E1_buckets_with_text_test.csv")

def find(x):
    parent.setdefault(x, x)
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]

def union(a,b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

def main(inp_edges, inp_pairs, out_buckets_with_text):
    os.makedirs(os.path.dirname(out_buckets_with_text), exist_ok=True)

    # 1) union
    with open(inp_edges, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            union(r["src_doc_id"], r["dst_doc_id"])

    # 2) doc 메타
    meta = {}
    with open(inp_pairs, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        has_author = ("a_author" in rd.fieldnames) and ("b_author" in rd.fieldnames)
        for r in rd:
            pid, a_txt, b_txt, sp = r["pair_id"], r["a_text"], r["b_text"], r["split"]
            a_author = r["a_author"] if has_author else ""
            b_author = r["b_author"] if has_author else ""
            meta[pid+"_A"] = (a_txt, sp, a_author)
            meta[pid+"_B"] = (b_txt, sp, b_author)

    # 3) 그룹핑
    groups = {}
    for d in meta.keys():
        root = find(d)
        groups.setdefault(root, []).append(d)

    # 4) 출력
    with open(out_buckets_with_text, "w", newline="", encoding="utf-8") as g:
        w = csv.DictWriter(g, fieldnames=["bucket_id","doc_id","author","text","split"])
        w.writeheader()
        buckets = 0
        for i, (_, docs) in enumerate(sorted(groups.items(), key=lambda x:x[0])):
            bid = f"b{str(i+1).zfill(4)}"
            buckets += 1
            for d in docs:
                txt, sp, author = meta[d]
                w.writerow({"bucket_id": bid, "doc_id": d, "author": author, "text": txt, "split": sp})
    print(f"Wrote: {out_buckets_with_text} (buckets={buckets})")

if __name__ == "__main__":
    # python src/12_e1_unionfind_buckets.py [edges_csv] [pairs_csv] [out_csv]
    args  = sys.argv[1:]
    edges = args[0] if len(args)>=1 else DEFAULT_EDGES
    pairs = args[1] if len(args)>=2 else DEFAULT_PAIRS
    out   = args[2] if len(args)>=3 else DEFAULT_OUTBTX

    print("[CONFIG] 12_e1_unionfind_buckets")
    print("  edges :", edges)
    print("  pairs :", pairs)
    print("  out   :", out)

    main(edges, pairs, out)
