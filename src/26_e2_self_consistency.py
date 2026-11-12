# src/26_e2_self_consistency.py
# 3회 라벨링 결과의 bucket 수준 일치율

import csv
import json
import os
from collections import Counter

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)

# 3개 파일 경로
FILE1 = os.path.join(ROOT, "results", "E2", "user_profile_on_test.csv")
FILE2 = os.path.join(ROOT, "results", "E2", "user_profile_on_test_2.csv")
FILE3 = os.path.join(ROOT, "results", "E2", "user_profile_on_test_3.csv")


def load_labels(csv_file):
    """라벨 파일 읽기 - bucket별 주요 라벨 추출"""
    labels = {}

    with open(csv_file, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            # topic_json에서 가장 빈도 높은 topic 추출
            topic_dist = json.loads(r['topic_json'])
            top_topic = max(topic_dist, key=topic_dist.get)

            # intent_json에서 가장 빈도 높은 intent 추출
            intent_dist = json.loads(r['intent_json'])
            top_intent = max(intent_dist, key=intent_dist.get)

            # tone_json에서 가장 빈도 높은 tone 추출
            tone_dist = json.loads(r['tone_json'])
            top_tone = max(tone_dist, key=tone_dist.get)

            labels[r['bucket_id']] = {
                'topic': top_topic,
                'intent': top_intent,
                'tone': top_tone,
                'size': int(r['size'])
            }

    return labels


def evaluate_self_consistency():
    """3회 라벨링 일관성 평가"""

    print(f"\n{'=' * 60}")
    print(f"Self-Consistency 분석")
    print(f"{'=' * 60}")

    # 파일 존재 확인
    for i, file in enumerate([FILE1, FILE2, FILE3], 1):
        if not os.path.exists(file):
            print(f"파일 없음: {file}")
            print(f"{i}차 라벨링 파일이 필요합니다.")
            return
        print(f"{i}차: {file}")

    # 3개 파일 로드
    labels1 = load_labels(FILE1)
    labels2 = load_labels(FILE2)
    labels3 = load_labels(FILE3)

    # 공통 bucket_id 추출
    common_ids = set(labels1.keys()) & set(labels2.keys()) & set(labels3.keys())

    if len(common_ids) == 0:
        print("\n공통 bucket_id가 없습니다. 파일을 확인해주세요.")
        return

    print(f"\n분석 대상")
    print(f"  1차 buckets: {len(labels1)}")
    print(f"  2차 buckets: {len(labels2)}")
    print(f"  3차 buckets: {len(labels3)}")
    print(f"  공통 buckets: {len(common_ids)}")

    # 각 필드별 일치율 계산
    print(f"\n{'=' * 60}")
    for field in ['topic', 'intent', 'tone']:
        # 3회 모두 일치
        all_match = 0
        # 2회 이상 일치 (다수결)
        majority_match = 0

        for bid in common_ids:
            vals = [
                labels1[bid][field],
                labels2[bid][field],
                labels3[bid][field]
            ]

            # 3회 모두 일치
            if len(set(vals)) == 1:
                all_match += 1
                majority_match += 1
            # 2회 이상 일치 (다수결)
            elif Counter(vals).most_common(1)[0][1] >= 2:
                majority_match += 1

        n = len(common_ids)
        print(f"\n{field.upper()}")
        print(f"  3회 모두 일치: {all_match:3d}/{n} = {all_match / n * 100:5.1f}%")
        print(f"  다수결 일치:   {majority_match:3d}/{n} = {majority_match / n * 100:5.1f}%")

    # 불일치 사례 분석
    print(f"\n{'=' * 60}")
    print(f"불일치 사례 분석 (topic 기준)")
    print(f"{'=' * 60}")

    inconsistent = []
    for bid in common_ids:
        vals = [labels1[bid]['topic'], labels2[bid]['topic'], labels3[bid]['topic']]
        if len(set(vals)) > 1:
            inconsistent.append((bid, vals, labels1[bid]['size']))

    if len(inconsistent) == 0:
        print("모든 bucket에서 topic이 일치합니다!")
    else:
        # size 큰 순으로 정렬 (중요한 bucket 우선)
        inconsistent.sort(key=lambda x: x[2], reverse=True)

        print(
            f"\n불일치 bucket 수: {len(inconsistent)}/{len(common_ids)} ({len(inconsistent) / len(common_ids) * 100:.1f}%)")
        print(f"\n상위 10개 불일치 사례 (size 기준):")

        for i, (bid, vals, size) in enumerate(inconsistent[:10], 1):
            print(f"  {i:2d}. bucket_id={bid} (size={size})")
            print(f"      1차: {vals[0]:15s} | 2차: {vals[1]:15s} | 3차: {vals[2]:15s}")

    # 요약 통계
    print(f"\n{'=' * 60}")
    print(f"요약")
    print(f"{'=' * 60}")

    all_match_all = 0
    for bid in common_ids:
        topic_match = len(set([labels1[bid]['topic'], labels2[bid]['topic'], labels3[bid]['topic']])) == 1
        intent_match = len(set([labels1[bid]['intent'], labels2[bid]['intent'], labels3[bid]['intent']])) == 1
        tone_match = len(set([labels1[bid]['tone'], labels2[bid]['tone'], labels3[bid]['tone']])) == 1

        if topic_match and intent_match and tone_match:
            all_match_all += 1

    print(f"3개 필드 모두 일치: {all_match_all}/{len(common_ids)} = {all_match_all / len(common_ids) * 100:.1f}%")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    evaluate_self_consistency()