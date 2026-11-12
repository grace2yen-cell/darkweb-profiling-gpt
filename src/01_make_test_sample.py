# src/01_make_test_sample.py
# test용 5,000개 샘플 (라벨 1:1 층화 + 길이 3분위 균형)
# 무작위만 쓰지 말고 층화(스트라타) + 커버리지 극대화로 뽑자:
#
# 라벨 균형: label_same=true/false 1:1로 맞추기
#
# 길이 버킷: (단어 수) 하/중/상 3분위로 동일 배분
#
# 시점/세부 게시판이 있으면 그 기준도 고르게
#
# 문서 커버리지 최대화(중요): 같은 문서가 반복 등장하는 쌍을 줄이고, 서로 다른 doc_id가 최대한 많이 포함되게 선택
#
# E2(버킷)에서 고유 문서 수가 많을수록 프로파일링 품질이 올라감

# 표준(추천): 3,000–5,000쌍
#
# 목적: F1/AUROC의 신뢰구간이 ±2–3% 수준으로 수렴(라벨 균형 가정).
#
# E2에서도 수천 개 문서(노드) 커버 -> 꽤 많은 버킷이 형성

import csv, os, sys, random
random.seed(42)

SRC  = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
INP  = os.path.join(ROOT, "data_csv", "ag_E1_pairs_test.csv")
OUT  = os.path.join(ROOT, "data_csv", "ag_E1_pairs_test__5000.csv")
N    = 5000

def wc(s: str) -> int:
    return len((s or "").split())

def tertiles(L, key=lambda x:x):
    """길이 기준 3분위로 나눔"""
    Ls = sorted(L, key=key)
    n = len(Ls)
    a = Ls[: n//3]
    b = Ls[n//3 : 2*n//3]
    c = Ls[2*n//3 :]
    return a, b, c

def main(inp=INP, outp=OUT, n=N):
    with open(inp, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"빈 파일: {inp}")

    # pair_id 중복 제거(안전장치)
    seen, dedup = set(), []
    for r in rows:
        pid = r.get("pair_id")
        if pid in seen:
            continue
        seen.add(pid)
        dedup.append(r)

    # 길이 지표(짧은 쪽 기준) + 라벨 분리
    for r in dedup:
        r["_len"] = min(wc(r.get("a_text","")), wc(r.get("b_text","")))
    pos = [r for r in dedup if r.get("label_same","").lower() == "true"]
    neg = [r for r in dedup if r.get("label_same","").lower() == "false"]

    # 라벨 1:1, 각 라벨 안에서 길이 3분위 균형
    target_pos = n // 2
    target_neg = n - target_pos
    pos_a, pos_b, pos_c = tertiles(pos, key=lambda x:x["_len"])
    neg_a, neg_b, neg_c = tertiles(neg, key=lambda x:x["_len"])

    per_bucket_pos = target_pos // 3
    per_bucket_neg = target_neg // 3

    pick = []
    for bucket, k in [(pos_a, per_bucket_pos), (pos_b, per_bucket_pos), (pos_c, per_bucket_pos),
                      (neg_a, per_bucket_neg), (neg_b, per_bucket_neg), (neg_c, per_bucket_neg)]:
        if len(bucket) <= k:
            pick.extend(bucket)
        else:
            pick.extend(random.sample(bucket, k))

    # 남는 몫(라벨/버킷 크기 부족 등) 채우기
    while len(pick) < n:
        # 덜 뽑힌 쪽에서 보충
        src = pos if sum(1 for r in pick if r["label_same"].lower()=="true") < target_pos else neg
        if not src: break
        cand = random.choice(src)
        if cand not in pick:
            pick.append(cand)

    random.shuffle(pick)
    pick = pick[:n]

    os.makedirs(os.path.dirname(outp), exist_ok=True)
    with open(outp, "w", newline="", encoding="utf-8") as g:
        w = csv.DictWriter(g, fieldnames=dedup[0].keys())
        w.writeheader()
        w.writerows(pick)

    print(f"[TEST] in={inp} rows={len(rows)} -> dedup={len(dedup)} -> sample={len(pick)}")
    # 샘플 구성 요약
    pos_cnt = sum(1 for r in pick if r["label_same"].lower()=="true")
    neg_cnt = len(pick) - pos_cnt
    print(f"[TEST] pos={pos_cnt}, neg={neg_cnt} (target ~ {target_pos}/{target_neg})")
    print(f"[TEST] wrote: {outp}")

if __name__ == "__main__":
    # 인자: [inp] [out] [n]
    args = sys.argv[1:]
    inp  = args[0] if len(args)>=1 else INP
    outp = args[1] if len(args)>=2 else OUT
    n    = int(args[2]) if len(args)>=3 else N
    main(inp, outp, n)
