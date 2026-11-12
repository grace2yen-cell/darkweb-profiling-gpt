# src/02_check_val_sample.py
# 원본 pairs CSV에서 300쌍 층화 샘플링(라벨 1:1, 길이 3분위)이 가능한지 분포만 확인한다.
# 파일은 쓰지 않음(콘솔 출력만).
# 사용: python src/02_check_val_sample.py [pairs_csv]
import csv, os, sys

SRC  = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
val_original = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data_csv", "ag_E1_pairs_val.csv")

with open(val_original, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# 중복 체크
pair_ids = [r["pair_id"] for r in rows]
print(f"원본 중복 분석")
print(f"  전체 rows: {len(rows)}개")
print(f"  고유 pair_id: {len(set(pair_ids))}개")
print(f"  중복 개수: {len(rows) - len(set(pair_ids))}개")

# 중복 제거 후 라벨 분포
seen, dedup = set(), []
for r in rows:
    pid = r.get("pair_id")
    if pid in seen:
        continue
    seen.add(pid)
    dedup.append(r)

pos_after = [r for r in dedup if r.get("label_same","").lower() == "true"]
neg_after = [r for r in dedup if r.get("label_same","").lower() == "false"]

print(f"\n중복 제거 후")
print(f"  전체: {len(dedup)}개")
print(f"  pos: {len(pos_after)}개 ({len(pos_after)/len(dedup)*100:.1f}%)")
print(f"  neg: {len(neg_after)}개 ({len(neg_after)/len(dedup)*100:.1f}%)")

# tertiles 분할 시뮬레이션
def tertiles(L):
    Ls = sorted(L, key=lambda x:x["_len"])
    n = len(Ls)
    return Ls[:n//3], Ls[n//3:2*n//3], Ls[2*n//3:]

for r in dedup:
    r["_len"] = min(len(r.get("a_text","").split()), len(r.get("b_text","").split()))

pos_a, pos_b, pos_c = tertiles(pos_after)
print(f"\npos tertiles 크기")
print(f"  bucket A: {len(pos_a)}개")
print(f"  bucket B: {len(pos_b)}개")
print(f"  bucket C: {len(pos_c)}개")

target_pos = 300 // 2  # 150
per_bucket = target_pos // 3  # 50
print(f"\n샘플링 목표")
print(f"  target_pos: {target_pos}개")
print(f"  per_bucket: {per_bucket}개")
print(f"  실제 샘플 가능:")
print(f"    A: {min(len(pos_a), per_bucket)}개")
print(f"    B: {min(len(pos_b), per_bucket)}개")
print(f"    C: {min(len(pos_c), per_bucket)}개")
print(f"    합계: {min(len(pos_a), per_bucket) + min(len(pos_b), per_bucket) + min(len(pos_c), per_bucket)}개")