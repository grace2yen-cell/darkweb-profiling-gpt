# E1 예측(GPT 프롬프트): val/test 공통
# results/E1/ag_E1_preds_val.csv, results/E1/ag_E1_preds_test.csv (필수)

# --------------------------------------------
# 목적: E1(저자검증) 단계에서 A/B 텍스트 쌍을 GPT에 질의해
#       same_author 여부(pred)와 신뢰도(conf)를 산출하여 CSV로 저장.
# 입력: 00_jsonl_to_pairs_csv.py 로 만든 CSV (pair_id, a_text, b_text, label_same, ...)
# 출력: results/E1/ag_E1_preds_*.csv (pair_id, label_same, pred, conf)
# 실행 예:
#   python src/10_e1_av_predict.py data_csv/ag_E1_pairs_val.csv results/E1/ag_E1_preds_val.csv 3 gpt-4o-mini
# --------------------------------------------

import csv, json, sys, os
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from common import mask_text, to_snippets

# ===== 기본 경로/파라미터 =====
SRC   = os.path.dirname(os.path.abspath(__file__))
ROOT  = os.path.dirname(SRC)

DEFAULT_IN  = os.path.join(ROOT, "data_csv", "ag_E1_pairs_test__5000.csv")
DEFAULT_OUT = os.path.join(ROOT, "results", "E1", "ag_E1_preds_test_5000.csv")
DEFAULT_K   = "1"
DEFAULT_MD  = "gpt-4o-mini"
MAX_WORKERS = 20  # 병렬 처리 워커 수

# 시스템 프롬프트:
# - 모델이 '문체'에만 집중하도록 가이드
# - 고유명/식별자(<URL>, <IP>, <WALLET>, <PGP>)는 단서로 금지
# - 애매하면 unknown 허용
# - JSON만 출력하도록 강제

SYS = (
    "You are a digital forensics expert. For authorship verification, DO NOT use topics or named entities "
    "(<URL>, <IP>, <WALLET>, <PGP>) as evidence. Consider only stylistic cues (punctuation, spelling, "
    "sentence length, connective patterns, contractions, lexical variety). If uncertain, answer 'unknown'. "
    "Output JSON only."
)

USR = """Task: Are A and B by the same author?
Output JSON: {"same": true|false|"unknown", "confidence": 0-100}
Snippet A:
{A}
Snippet B:
{B}"""


def _norm_same(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        s = x.strip().lower()
        if s in ("true", "yes", "y", "1"):  return True
        if s in ("false", "no", "n", "0"):  return False
    return "unknown"


def judge_single_snippet(client, a_snip: str, b_snip: str, model: str):
    """단일 스니펫 쌍에 대한 판단"""
    msg = USR.replace("{A}", a_snip).replace("{B}", b_snip)
    try:
        r = client.chat.completions.create(
            model=model,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": SYS}, {"role": "user", "content": msg}],
            timeout=60
        )
        js = json.loads(r.choices[0].message.content)
        return _norm_same(js.get("same", "unknown")), float(js.get("confidence", 50)) / 100.0
    except Exception as e:
        print(f"  [WARNING] API call failed: {e}")
        return "unknown", 0.5


def judge(client, a: str, b: str, K: int, model: str):
    """여러 스니펫 조합을 판단하여 투표"""
    a_s, b_s = to_snippets(mask_text(a), K), to_snippets(mask_text(b), K)
    votes, confs = [], []

    for i in range(min(len(a_s), len(b_s))):
        vote, conf = judge_single_snippet(client, a_s[i], b_s[i], model)
        votes.append(vote)
        confs.append(conf)

    if votes.count(True) > votes.count(False):
        return "true", sum(confs) / len(confs)
    if votes.count(False) > votes.count(True):
        return "false", sum(1 - c for c in confs) / len(confs)
    return "unknown", 0.5


def process_row(row, K: int, model: str):
    """단일 행 처리 (병렬 처리용)"""
    client = OpenAI()  # 각 스레드마다 독립적인 클라이언트
    try:
        pred, conf = judge(client, row["a_text"], row["b_text"], K, model)
        return {
            "pair_id": row["pair_id"],
            "label_same": row["label_same"],
            "pred": pred,
            "conf": f"{conf:.4f}"
        }
    except Exception as e:
        print(f"  [ERROR] pair_id={row['pair_id']}: {e}")
        return {
            "pair_id": row["pair_id"],
            "label_same": row["label_same"],
            "pred": "unknown",
            "conf": "0.5000"
        }


def run(inp_csv, out_csv, K="1", model="gpt-4o-mini", max_workers=20):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    # 1. 모든 행 읽기
    rows = []
    with open(inp_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"\n[INFO] Total rows to process: {len(rows)}")
    print(f"[INFO] Max workers: {max_workers}")
    print(f"[INFO] Model: {model}, K: {K}\n")

    # 2. 병렬 처리
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_row, row, int(K), model): row
            for row in rows
        }

        # tqdm으로 진행 상황 표시
        for future in tqdm(as_completed(futures), total=len(rows), desc="Processing"):
            results.append(future.result())

    # 3. 결과 저장 (원래 순서대로 정렬)
    results.sort(key=lambda x: x["pair_id"])

    with open(out_csv, "w", newline="", encoding="utf-8") as g:
        w = csv.DictWriter(g, fieldnames=["pair_id", "label_same", "pred", "conf"])
        w.writeheader()
        w.writerows(results)

    print(f"\nWrote: {out_csv}")


if __name__ == "__main__":
    args = sys.argv[1:]
    inp = args[0] if len(args) >= 1 else DEFAULT_IN
    out = args[1] if len(args) >= 2 else DEFAULT_OUT
    K = args[2] if len(args) >= 3 else DEFAULT_K
    model = args[3] if len(args) >= 4 else DEFAULT_MD
    workers = int(args[4]) if len(args) >= 5 else MAX_WORKERS

    print("[CONFIG]")
    print("  input  :", inp)
    print("  output :", out)
    print("  K      :", K)
    print("  model  :", model)
    print("  workers:", workers)

    if not os.path.isfile(inp):
        raise FileNotFoundError(f"입력 CSV 없음: {inp}")
    out_dir = os.path.dirname(out)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    run(inp, out, K, model, workers)