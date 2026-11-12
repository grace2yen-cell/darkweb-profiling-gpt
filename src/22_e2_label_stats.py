# src/22_e2_label_stats.py
# E2 라벨 분석 - unknown 개수 및 통계
# 사용: python src/22_e2_label_stats.py [labels_csv]

import csv
import sys
import os
from collections import Counter


def analyze_labels(csv_file):
    """E2 라벨링 결과 분석"""

    if not os.path.exists(csv_file):
        print(f"파일을 찾을 수 없습니다: {csv_file}")
        return

    # 데이터 읽기
    with open(csv_file, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    total = len(rows)

    # 각 필드별 카운트
    topics = [r["topic"] for r in rows]
    intents = [r["intent"] for r in rows]
    tones = [r["tone"] for r in rows]

    # unknown 카운트
    topic_unknown = sum(1 for t in topics if t == "unknown")
    intent_unknown = sum(1 for i in intents if i == "unknown")
    tone_unknown = sum(1 for t in tones if t == "unknown")

    # 전체가 unknown인 행 (에러 케이스)
    all_unknown = sum(1 for r in rows
                      if r["topic"] == "unknown"
                      and r["intent"] == "unknown"
                      and r["tone"] == "unknown")

    # ERROR가 포함된 행
    with_error = sum(1 for r in rows if "ERROR" in r.get("evidence1", ""))

    # 통계 출력
    print("\n" + "=" * 70)
    print("E2 라벨링 결과 분석")
    print("=" * 70)
    print(f"총 행 수: {total:,}")
    print()

    print("[ Unknown 개수 ]")
    print(f"  Topic:  {topic_unknown:6,} / {total:,} ({topic_unknown / total * 100:5.2f}%)")
    print(f"  Intent: {intent_unknown:6,} / {total:,} ({intent_unknown / total * 100:5.2f}%)")
    print(f"  Tone:   {tone_unknown:6,} / {total:,} ({tone_unknown / total * 100:5.2f}%)")
    print()

    print("[ 에러 케이스 ]")
    print(f"  모든 필드가 unknown:  {all_unknown:6,} ({all_unknown / total * 100:5.2f}%)")
    print(f"  ERROR 메시지 포함:    {with_error:6,} ({with_error / total * 100:5.2f}%)")
    print()

    print("[ 성공률 ]")
    success = total - all_unknown
    print(f"  성공:  {success:6,} / {total:,} ({success / total * 100:5.2f}%)")
    print(f"  실패:  {all_unknown:6,} / {total:,} ({all_unknown / total * 100:5.2f}%)")
    print()

    # 각 라벨 분포
    print("[ Topic 분포 ]")
    topic_counter = Counter(topics)
    for topic, count in topic_counter.most_common():
        print(f"  {topic:15s}: {count:6,} ({count / total * 100:5.2f}%)")
    print()

    print("[ Intent 분포 ]")
    intent_counter = Counter(intents)
    for intent, count in intent_counter.most_common():
        print(f"  {intent:15s}: {count:6,} ({count / total * 100:5.2f}%)")
    print()

    print("[ Tone 분포 ]")
    tone_counter = Counter(tones)
    for tone, count in tone_counter.most_common():
        print(f"  {tone:15s}: {count:6,} ({count / total * 100:5.2f}%)")
    print()

    # Confidence 통계
    confidences = [int(r["conf"]) for r in rows if r["conf"].isdigit()]
    if confidences:
        avg_conf = sum(confidences) / len(confidences)
        print("[ Confidence 통계 ]")
        print(f"  평균:    {avg_conf:.2f}")
        print(f"  최소:    {min(confidences)}")
        print(f"  최대:    {max(confidences)}")
        print(f"  중앙값:  {sorted(confidences)[len(confidences) // 2]}")

    print("=" * 70)
    print()

    # 요약
    if all_unknown > 0:
        print(f"{all_unknown}개 행이 라벨링에 실패했습니다.")
        print(f"실패율: {all_unknown / total * 100:.2f}%")
    else:
        print("모든 행이 성공적으로 라벨링되었습니다!")

    print()


if __name__ == "__main__":
    # 기본 경로
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_file = os.path.join(root, "results", "E2", "ag_E2_labels_test.csv")

    # 커맨드라인 인자 또는 기본값 사용
    if len(sys.argv) > 1:
        csv_file = sys.argv[1]
    else:
        csv_file = default_file
        print(f"[INFO] 기본 경로 사용: {csv_file}")

    analyze_labels(csv_file)