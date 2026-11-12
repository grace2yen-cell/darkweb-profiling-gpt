# src/20_e2_label_posts.py
# E2 라벨링(GPT): 재시도 + 체크포인트 저장
# results/E2/ag_E2_labels.csv

import csv, sys, os, json, time
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from common import mask_text

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
DEFAULT_IN = os.path.join(ROOT, "results", "E1", "ag_E1_buckets_with_text_test.csv")
DEFAULT_OUT = os.path.join(ROOT, "results", "E2", "ag_E2_labels_test_3.csv")
DEFAULT_MD = "gpt-4o-mini"
MAX_WORKERS = 5  # 병렬 처리 워커 수 (타임아웃 방지를 위해 낮게 유지)

SYS = (
    "You are a dark web text classifier. DO NOT use unique identifiers (<URL>, <IP>, <WALLET>, <PGP>) "
    "or vendor names as evidence. Focus only on content and writing style. If uncertain, answer 'unknown'. "
    "Output JSON only."
)

USR = """Schema:
topic ∈ [hacking, drugs, marketplace, financial, arms, pornography, electronics, gambling, violence, security, other, unknown]
intent ∈ [buy, sell, ask_help, share_info, recruit, warn, brag, other, unknown]
tone ∈ [transactional, neutral, hostile, persuasive, urgent, other, unknown]

Output JSON only: {"topic":"...","intent":"...","tone":"...","confidence":0-100,"evidence":["<=12w","<=12w"]}

Post: {TEXT}"""


def process_row(row, model, max_retries=5):
    """단일 행 처리 (강화된 재시도 로직)"""

    for attempt in range(max_retries):
        # 매 시도마다 새로운 클라이언트 생성 (연결 재설정)
        client = OpenAI()

        try:
            txt = mask_text(row["text"])
            msg = USR.replace("{TEXT}", txt)

            resp = client.chat.completions.create(
                model=model,
                temperature=0.2,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYS},
                    {"role": "user", "content": msg}
                ],
                timeout=180
            )

            js = json.loads(resp.choices[0].message.content)
            evidence = js.get("evidence") or ["", ""]

            return {
                "bucket_id": row["bucket_id"],
                "doc_id": row["doc_id"],
                "topic": js.get("topic", "unknown"),
                "intent": js.get("intent", "unknown"),
                "tone": js.get("tone", "unknown"),
                "conf": js.get("confidence", 0),
                "evidence1": evidence[0] if len(evidence) > 0 else "",
                "evidence2": evidence[1] if len(evidence) > 1 else ""
            }

        except Exception as e:
            error_msg = str(e)

            # 마지막 시도가 아니면 재시도
            if attempt < max_retries - 1:
                # 지수 백오프: 5, 10, 20, 40초
                wait_time = (2 ** attempt) * 5
                print(
                    f"\n [RETRY {attempt + 1}/{max_retries}] bucket_id={row['bucket_id']}, error={error_msg[:60]}, waiting {wait_time}s...")
                time.sleep(wait_time)
                continue

            # 최종 실패
            print(f"\n [FINAL ERROR] bucket_id={row['bucket_id']}, doc_id={row['doc_id']}: {error_msg[:100]}")
            return {
                "bucket_id": row["bucket_id"],
                "doc_id": row["doc_id"],
                "topic": "unknown",
                "intent": "unknown",
                "tone": "unknown",
                "conf": 0,
                "evidence1": f"ERROR: {error_msg[:80]}",
                "evidence2": ""
            }

    # 안전장치
    return {
        "bucket_id": row["bucket_id"],
        "doc_id": row["doc_id"],
        "topic": "unknown",
        "intent": "unknown",
        "tone": "unknown",
        "conf": 0,
        "evidence1": "ERROR: Max retries exceeded",
        "evidence2": ""
    }


def save_checkpoint(results, checkpoint_file):
    """중간 결과 저장"""
    with open(checkpoint_file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "bucket_id", "doc_id", "topic", "intent", "tone",
            "conf", "evidence1", "evidence2"
        ])
        w.writeheader()
        w.writerows(results)


def load_checkpoint(checkpoint_file):
    """체크포인트에서 이미 처리된 doc_id 로드"""
    if not os.path.exists(checkpoint_file):
        return set()

    processed_ids = set()
    with open(checkpoint_file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            processed_ids.add(row["doc_id"])

    return processed_ids


def main(inp_csv, out_csv, model=DEFAULT_MD, max_workers=5):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    # 체크포인트 파일 경로
    checkpoint_file = out_csv.replace(".csv", "_checkpoint.csv")

    # 1. 모든 행 읽기
    with open(inp_csv, newline="", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    # 2. 이미 처리된 항목 확인
    processed_ids = load_checkpoint(checkpoint_file)

    if processed_ids:
        print(f"\n[INFO] Found checkpoint with {len(processed_ids)} processed rows")
        rows = [r for r in all_rows if r["doc_id"] not in processed_ids]

        # 이미 처리된 결과 로드
        with open(checkpoint_file, newline="", encoding="utf-8") as f:
            results = list(csv.DictReader(f))
        results = [dict(r) for r in results]  # dict로 변환
    else:
        rows = all_rows
        results = []

    print(f"\n[INFO] Total rows: {len(all_rows)}")
    print(f"[INFO] Already processed: {len(processed_ids)}")
    print(f"[INFO] Remaining to process: {len(rows)}")
    print(f"[INFO] Max workers: {max_workers}")
    print(f"[INFO] Model: {model}")
    print(f"[INFO] Timeout per request: 180s with 5 retries")
    print(f"[INFO] Estimated time: ~{len(rows) * 5 / max_workers / 60:.1f} minutes\n")

    if len(rows) == 0:
        print("All rows already processed!")
        return

    # 3. 병렬 처리
    failed_count = 0
    checkpoint_interval = 100  # 100개마다 체크포인트 저장

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_row, row, model): row
            for row in rows
        }

        completed_count = 0
        for future in tqdm(as_completed(futures), total=len(rows), desc="Processing"):
            result = future.result()
            results.append(result)
            completed_count += 1

            # 실패 카운트
            if result["topic"] == "unknown" and "ERROR" in result.get("evidence1", ""):
                failed_count += 1

            # 주기적으로 체크포인트 저장
            if completed_count % checkpoint_interval == 0:
                save_checkpoint(results, checkpoint_file)
                print(f"\n [CHECKPOINT] Saved {len(results)} results")

    # 4. 원래 순서대로 정렬
    results.sort(key=lambda x: (x["bucket_id"], x["doc_id"]))

    # 5. 최종 결과 저장
    with open(out_csv, "w", newline="", encoding="utf-8") as g:
        w = csv.DictWriter(g, fieldnames=[
            "bucket_id", "doc_id", "topic", "intent", "tone",
            "conf", "evidence1", "evidence2"
        ])
        w.writeheader()
        w.writerows(results)

    print(f"\nWrote: {out_csv}")
    print(f"Total processed: {len(results)}")
    print(f"Success: {len(results) - failed_count}")
    print(f"Failed: {failed_count}")

    # 체크포인트 파일 삭제
    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
        print(f"Removed checkpoint file")

    if failed_count > 0:
        print(f"\n[WARN] {failed_count} rows failed after 5 retries. Check evidence1 field for error details.")


if __name__ == "__main__":
    args = sys.argv[1:]
    inp = args[0] if len(args) >= 1 else DEFAULT_IN
    out = args[1] if len(args) >= 2 else DEFAULT_OUT
    model = args[2] if len(args) >= 3 else DEFAULT_MD
    workers = int(args[3]) if len(args) >= 4 else MAX_WORKERS

    print("[CONFIG] 20_e2_label_posts")
    print(" input :", inp)
    print(" output :", out)
    print(" model :", model)
    print(" workers:", workers)

    if not os.path.isfile(inp):
        raise FileNotFoundError(f"입력 CSV 없음: {inp}")

    out_dir = os.path.dirname(out)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    main(inp, out, model, workers)