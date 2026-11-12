# src/24_e2_sample_human_val.py
# 휴먼 검증용 샘플 추출 (conf 구간별 최소 개수 보장 + 나머지는 비율대로)
import pandas as pd
import numpy as np
import os

SRC  = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
LABEL_CSV = os.path.join(ROOT, "results", "E2", "ag_E2_labels_test.csv")
TEXT_CSV = os.path.join(ROOT, "results", "E1", "ag_E1_buckets_with_text_test.csv")
OUT_CSV = os.path.join(ROOT, "results", "val", "human_sample_val_labels.csv")
N = 40  # 총 샘플 개수

# 하이브리드 샘플링 설정
MIN_PER_BIN = 6  # 각 구간별 최소 샘플 수 (극단값 보존)

# --- 1) 데이터 로드 및 병합 ---
labels = pd.read_csv(LABEL_CSV)
texts = pd.read_csv(TEXT_CSV)[["bucket_id", "doc_id", "text"]].drop_duplicates()
df = labels.merge(texts, on=["bucket_id", "doc_id"], how="left")

print(f"\n{'=' * 60}")
print(f"하이브리드 샘플링 (N={N})")
print(f"{'=' * 60}")

# --- 2) 확신도 구간화 (개선된 고정 임계값) ---
if "conf" not in df.columns:
    raise KeyError("conf 컬럼이 필요합니다.")

# 구간 설정: 0-50 (low), 50-80 (mid), 80-100 (high)
df["conf_bin"] = pd.cut(
    df["conf"],
    bins=[0, 50, 80, 100],
    labels=["low", "mid", "high"],
    include_lowest=True
)

# 각 구간별 데이터 개수 확인
bin_counts = df["conf_bin"].value_counts()
total = len(df)

print(f"\n[원본 데이터 분포]")
for bin_name in ["low", "mid", "high"]:
    count = bin_counts.get(bin_name, 0)
    pct = count / total * 100
    print(f"  {bin_name:>4}: {count:>6,} ({pct:>5.1f}%)")

# --- 3) 하이브리드 샘플링 전략 ---
print(f"\n[샘플링 전략: 하이브리드]")
print(f"  - 각 구간 최소 {MIN_PER_BIN}개 보장")
print(f"  - 나머지는 실제 비율대로 동적 배분")

# STEP 1: 각 구간에서 최소 개수 확보
samples = []
reserved_counts = {}

for bin_name in ["low", "mid", "high"]:
    bin_df = df[df["conf_bin"] == bin_name]

    # 최소 개수 (데이터가 부족하면 전부)
    min_sample = min(MIN_PER_BIN, len(bin_df))
    reserved_counts[bin_name] = min_sample

    if min_sample > 0:
        sampled = bin_df.sample(n=min_sample, random_state=42, replace=False)
        samples.append(sampled)
        # 샘플링한 데이터는 제거
        df = df.drop(sampled.index)

total_reserved = sum(reserved_counts.values())
remaining_slots = N - total_reserved

print(f"\n[1단계: 최소 보장 샘플링]")
for bin_name in ["low", "mid", "high"]:
    print(f"  {bin_name:>4}: {reserved_counts[bin_name]}개 확보")
print(f"  -> 총 {total_reserved}개 / 남은 슬롯: {remaining_slots}개")

# STEP 2: 남은 슬롯을 실제 비율대로 배분
if remaining_slots > 0 and len(df) > 0:
    # 남은 데이터의 구간별 비율 계산
    remaining_bin_counts = df["conf_bin"].value_counts()
    remaining_total = len(df)

    print(f"\n[2단계: 동적 비율 샘플링 (남은 {remaining_slots}개)]")

    dynamic_counts = {}
    for bin_name in ["low", "mid", "high"]:
        bin_df = df[df["conf_bin"] == bin_name]

        if len(bin_df) == 0:
            dynamic_counts[bin_name] = 0
            continue

        # 비율 계산
        proportion = len(bin_df) / remaining_total
        target = int(np.round(remaining_slots * proportion))

        # 실제 샘플 수 (데이터 개수 제한)
        n_sample = min(target, len(bin_df))
        dynamic_counts[bin_name] = n_sample

        if n_sample > 0:
            sampled = bin_df.sample(n=n_sample, random_state=42, replace=False)
            samples.append(sampled)
            df = df.drop(sampled.index)

        print(f"  {bin_name:>4}: {n_sample}개 추가 (비율 {proportion * 100:.1f}%)")

# STEP 3: 최종 병합 및 조정
out = pd.concat(samples, ignore_index=True)

# 정확히 N개로 조정
if len(out) > N:
    out = out.sample(n=N, random_state=42)
elif len(out) < N:
    # 부족하면 남은 데이터에서 추가
    remaining = N - len(out)
    if len(df) >= remaining:
        additional = df.sample(n=remaining, random_state=42)
        out = pd.concat([out, additional], ignore_index=True)

# --- 4) 최종 분포 확인 ---
print(f"\n{'=' * 60}")
print(f"[최종 샘플 분포]")
final_bin_counts = out["conf_bin"].value_counts()
for bin_name in ["low", "mid", "high"]:
    count = final_bin_counts.get(bin_name, 0)
    total_for_bin = reserved_counts.get(bin_name, 0) + dynamic_counts.get(bin_name, 0)
    pct = count / len(out) * 100
    print(
        f"  {bin_name:>4}: {count:>2}개 ({pct:>5.1f}%) [최소 {reserved_counts[bin_name]} + 동적 {dynamic_counts.get(bin_name, 0)}]")

print(f"\n[Topic 분포]")
topic_counts = out["topic"].value_counts()
for topic, count in topic_counts.items():
    pct = count / len(out) * 100
    print(f"  {topic}: {count}개 ({pct:.1f}%)")

# --- 5) Stratified by topic (선택적 추가) ---
out["strata"] = out["conf_bin"].astype(str) + "_" + out["topic"].astype(str)
print(f"\n[Strata 분포 (conf_bin × topic)]")
strata_counts = out["strata"].value_counts().head(10)
for strata, count in strata_counts.items():
    print(f"  {strata}: {count}개")

# --- 6) 저장 ---
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
out[["bucket_id", "doc_id", "text", "topic", "intent", "tone", "conf"]].to_csv(OUT_CSV, index=False)

print(f"\nSaved {len(out)} samples -> {OUT_CSV}")
print(f"Text missing: {out['text'].isna().sum()} rows")
print(f"{'=' * 60}\n")
