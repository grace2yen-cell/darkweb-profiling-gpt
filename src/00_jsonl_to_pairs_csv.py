# src/00_jsonl_to_pairs_csv.py
# 원본(jsonl) -> E1 입력 CSV (val/test 공통)
# data_csv/ag_E1_pairs_val.csv, data_csv/ag_E1_pairs_test.csv

import json, csv, sys, os

def main(inp_jsonl: str, out_csv: str, split_name: str, excel_mode: str = "no"):
    enc = "utf-8-sig" if excel_mode.lower() in ("yes","true","1") else "utf-8"
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    if not os.path.isfile(inp_jsonl):
        raise FileNotFoundError(f"입력 파일이 없습니다: {inp_jsonl}")

    with open(out_csv, "w", newline="", encoding=enc) as g, open(inp_jsonl, "r", encoding="utf-8") as f:
        fieldnames = ["pair_id","a_text","b_text","label_same","split","a_author","b_author"]
        w = csv.DictWriter(g, fieldnames=fieldnames)
        w.writeheader()

        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            A, B = r.get("pair", ["",""])
            a_auth, b_auth = "", ""
            if "authors" in r and isinstance(r["authors"], list) and len(r["authors"]) >= 2:
                a_auth, b_auth = r["authors"][0] or "", r["authors"][1] or ""

            w.writerow({
                "pair_id": r.get("id"),
                "a_text": A,
                "b_text": B,
                "label_same": str(bool(r.get("same"))).lower(),
                "split": split_name,
                "a_author": a_auth,
                "b_author": b_auth
            })

    print(f"Wrote: {out_csv} (encoding={enc})")

if __name__ == "__main__":
    # ===== 기본 경로 설정 (프로젝트 루트 기준) =====
    # 현재 파일: <프로젝트>/src/00_jsonl_to_pairs_csv.py
    # 프로젝트 루트: src의 상위 폴더
    SRC_DIR = os.path.dirname(os.path.abspath(__file__))
    ROOT    = os.path.dirname(SRC_DIR)

    # 여기만 바꾸면 기본 입력/출력 대상이 바뀝니다.
    # 기본: val 변환
    DEFAULT_INP   = os.path.join(ROOT, "data", "raw", "agora_val.jsonl")
    DEFAULT_OUT   = os.path.join(ROOT, "data_csv", "ag_E1_pairs_val.csv")
    DEFAULT_SPLIT = "val"
    DEFAULT_XLS   = "no"   # 엑셀로 바로 열 계획이면 "yes"로

    # 명령행 인자가 있으면 덮어쓰기 (inp, out, split, excel_mode 순)
    # 예) python src/00_jsonl_to_pairs_csv.py data/raw/agora_val.jsonl data_csv/ag_E1_pairs_val.csv val yes
    args = sys.argv[1:]
    inp_jsonl  = args[0] if len(args) >= 1 else DEFAULT_INP
    out_csv    = args[1] if len(args) >= 2 else DEFAULT_OUT
    split_name = args[2] if len(args) >= 3 else DEFAULT_SPLIT
    excel_mode = args[3] if len(args) >= 4 else DEFAULT_XLS

    print("[CONFIG]")
    print("  input :", inp_jsonl)
    print("  output:", out_csv)
    print("  split :", split_name)
    print("  excel :", excel_mode)

    main(inp_jsonl, out_csv, split_name, excel_mode)
