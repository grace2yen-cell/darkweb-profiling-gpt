# src/26_e2_self_consistency_by_conf.py
# 자기 일관성 분석: 1. 일치율, 2. Confidence 구간별 일관성

import csv
import json
import os
from collections import Counter

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)

# Bucket 수준 파일 (aggregated)
PROFILE_FILE1 = os.path.join(ROOT, "results", "E2", "user_profile_on_test.csv")
PROFILE_FILE2 = os.path.join(ROOT, "results", "E2", "user_profile_on_test_2.csv")
PROFILE_FILE3 = os.path.join(ROOT, "results", "E2", "user_profile_on_test_3.csv")

# Post 수준 파일 (개별 conf 포함)
LABEL_FILE1 = os.path.join(ROOT, "results", "E2", "ag_E2_labels_test.csv")
LABEL_FILE2 = os.path.join(ROOT, "results", "E2", "ag_E2_labels_test_2.csv")
LABEL_FILE3 = os.path.join(ROOT, "results", "E2", "ag_E2_labels_test_3.csv")


def load_profile_labels(csv_file):
    """Bucket 수준 라벨 파일 읽기"""
    labels = {}

    with open(csv_file, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            topic_dist = json.loads(r['topic_json'])
            top_topic = max(topic_dist, key=topic_dist.get)

            intent_dist = json.loads(r['intent_json'])
            top_intent = max(intent_dist, key=intent_dist.get)

            tone_dist = json.loads(r['tone_json'])
            top_tone = max(tone_dist, key=tone_dist.get)

            labels[r['bucket_id']] = {
                'topic': top_topic,
                'intent': top_intent,
                'tone': top_tone,
                'size': int(r['size'])
            }

    return labels


def load_post_labels(csv_file):
    """Post 수준 라벨 파일 읽기 (개별 conf 포함)"""
    labels = {}

    with open(csv_file, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            doc_id = r['doc_id']
            labels[doc_id] = {
                'bucket_id': r['bucket_id'],
                'topic': r['topic'],
                'intent': r['intent'],
                'tone': r['tone'],
                'conf': int(r['conf'])
            }

    return labels


def evaluate_self_consistency():
    """자기 일관성 분석"""

    print(f"\n{'=' * 70}")
    print(f"자기 일관성 분석 (Self-Consistency)")
    print(f"{'=' * 70}")

    # =============================================
    # 1. 일치율 분석 (Bucket 수준)
    # =============================================
    print(f"\n{'=' * 70}")
    print(f"1. 일치율 (Bucket 수준)")
    print(f"{'=' * 70}")

    # 파일 존재 확인
    profile_files = [PROFILE_FILE1, PROFILE_FILE2, PROFILE_FILE3]
    files_exist = True

    for i, file in enumerate(profile_files, 1):
        if os.path.exists(file):
            print(f"{i}차: {os.path.basename(file)}")
        else:
            print(f"{i}차: {os.path.basename(file)} (없음)")
            files_exist = False

    if not files_exist:
        print("\n일부 파일이 없어 Bucket 수준 분석을 건너뜁니다.")
        consistency_results = None
    else:
        # 3개 파일 로드
        labels1 = load_profile_labels(PROFILE_FILE1)
        labels2 = load_profile_labels(PROFILE_FILE2)
        labels3 = load_profile_labels(PROFILE_FILE3)

        # 공통 bucket_id 추출
        common_ids = set(labels1.keys()) & set(labels2.keys()) & set(labels3.keys())

        print(f"\n분석 대상:")
        print(f"  1차 buckets: {len(labels1)}")
        print(f"  2차 buckets: {len(labels2)}")
        print(f"  3차 buckets: {len(labels3)}")
        print(f"  공통 buckets: {len(common_ids)}")

        # 각 필드별 일치율 계산
        consistency_results = {}

        print(f"\n{'-' * 70}")
        print(f"{'항목':<10} {'3회 모두 일치':>20} {'다수결 일치':>20}")
        print(f"{'-' * 70}")

        for field in ['topic', 'intent', 'tone']:
            all_match = 0
            majority_match = 0

            for bid in common_ids:
                vals = [
                    labels1[bid][field],
                    labels2[bid][field],
                    labels3[bid][field]
                ]

                if len(set(vals)) == 1:
                    all_match += 1
                    majority_match += 1
                elif Counter(vals).most_common(1)[0][1] >= 2:
                    majority_match += 1

            n = len(common_ids)
            all_pct = all_match / n * 100
            maj_pct = majority_match / n * 100

            consistency_results[field] = {
                'all_match': all_match,
                'majority_match': majority_match,
                'total': n,
                'all_pct': all_pct,
                'majority_pct': maj_pct
            }

            print(f"{field.upper():<10} {all_match:>8}/{n} ({all_pct:5.1f}%) {majority_match:>8}/{n} ({maj_pct:5.1f}%)")

        # 전체 일치 (3개 필드 모두)
        all_match_all = 0
        for bid in common_ids:
            topic_match = len(set([labels1[bid]['topic'], labels2[bid]['topic'], labels3[bid]['topic']])) == 1
            intent_match = len(set([labels1[bid]['intent'], labels2[bid]['intent'], labels3[bid]['intent']])) == 1
            tone_match = len(set([labels1[bid]['tone'], labels2[bid]['tone'], labels3[bid]['tone']])) == 1

            if topic_match and intent_match and tone_match:
                all_match_all += 1

        print(f"{'-' * 70}")
        print(f"{'전체':<10} {all_match_all:>8}/{n} ({all_match_all / n * 100:5.1f}%)")

        consistency_results['full'] = {
            'all_match': all_match_all,
            'total': n,
            'all_pct': all_match_all / n * 100
        }

    # =============================================
    # 2. Confidence 구간별 일관성 (Post 수준)
    # =============================================
    print(f"\n{'=' * 70}")
    print(f"2. Confidence 구간별 일관성 (Post 수준)")
    print(f"{'=' * 70}")

    # 파일 존재 확인
    label_files = [LABEL_FILE1, LABEL_FILE2, LABEL_FILE3]
    files_exist = True

    for i, file in enumerate(label_files, 1):
        if os.path.exists(file):
            print(f"{i}차: {os.path.basename(file)}")
        else:
            print(f"{i}차: {os.path.basename(file)} (없음)")
            files_exist = False

    if not files_exist:
        print("\n일부 파일이 없어 Confidence 구간별 분석을 건너뜁니다.")
        conf_results = None
    else:
        # 3개 파일 로드
        posts1 = load_post_labels(LABEL_FILE1)
        posts2 = load_post_labels(LABEL_FILE2)
        posts3 = load_post_labels(LABEL_FILE3)

        # 공통 doc_id 추출
        common_docs = set(posts1.keys()) & set(posts2.keys()) & set(posts3.keys())

        print(f"\n분석 대상:")
        print(f"  1차 posts: {len(posts1)}")
        print(f"  2차 posts: {len(posts2)}")
        print(f"  3차 posts: {len(posts3)}")
        print(f"  공통 posts: {len(common_docs)}")

        # Confidence 구간 정의
        conf_bins = [
            (0, 0, "0 (판단불가)"),
            (1, 69, "1-69"),
            (70, 79, "70-79"),
            (80, 89, "80-89"),
            (90, 100, "90-100")
        ]

        conf_results = {}

        for field in ['topic', 'intent', 'tone']:
            print(f"\n[{field.upper()}]")
            print(f"{'-' * 70}")
            print(f"{'Conf 구간':<15} {'n':>8} {'3회 일치':>15} {'일치율':>10}")
            print(f"{'-' * 70}")

            field_results = []

            for low, high, label in conf_bins:
                # 해당 conf 구간의 post들 (1차 기준)
                bin_docs = []
                for doc_id in common_docs:
                    conf = posts1[doc_id]['conf']
                    if low <= conf <= high:
                        bin_docs.append(doc_id)

                if len(bin_docs) == 0:
                    continue

                # 3회 일치 계산
                match_count = 0
                for doc_id in bin_docs:
                    vals = [
                        posts1[doc_id][field],
                        posts2[doc_id][field],
                        posts3[doc_id][field]
                    ]
                    if len(set(vals)) == 1:
                        match_count += 1

                n = len(bin_docs)
                pct = match_count / n * 100

                field_results.append({
                    'bin': label,
                    'n': n,
                    'match': match_count,
                    'pct': pct
                })

                print(f"{label:<15} {n:>8} {match_count:>8}/{n:<6} {pct:>8.1f}%")

            conf_results[field] = field_results

        # 전체 Confidence 구간별 일관성 (3개 필드 모두 일치)
        print(f"\n[전체 (3개 필드 모두 일치)]")
        print(f"{'-' * 70}")
        print(f"{'Conf 구간':<15} {'n':>8} {'3회 일치':>15} {'일치율':>10}")
        print(f"{'-' * 70}")

        full_results = []

        for low, high, label in conf_bins:
            bin_docs = []
            for doc_id in common_docs:
                conf = posts1[doc_id]['conf']
                if low <= conf <= high:
                    bin_docs.append(doc_id)

            if len(bin_docs) == 0:
                continue

            match_count = 0
            for doc_id in bin_docs:
                topic_match = len(set([posts1[doc_id]['topic'], posts2[doc_id]['topic'], posts3[doc_id]['topic']])) == 1
                intent_match = len(set([posts1[doc_id]['intent'], posts2[doc_id]['intent'], posts3[doc_id]['intent']])) == 1
                tone_match = len(set([posts1[doc_id]['tone'], posts2[doc_id]['tone'], posts3[doc_id]['tone']])) == 1

                if topic_match and intent_match and tone_match:
                    match_count += 1

            n = len(bin_docs)
            pct = match_count / n * 100

            full_results.append({
                'bin': label,
                'n': n,
                'match': match_count,
                'pct': pct
            })

            print(f"{label:<15} {n:>8} {match_count:>8}/{n:<6} {pct:>8.1f}%")

        conf_results['full'] = full_results

    # =============================================
    # 요약
    # =============================================
    print(f"\n{'=' * 70}")
    print(f"요약")
    print(f"{'=' * 70}")

    if consistency_results:
        print("\n1. 일치율 (Bucket 수준):")
        print(f"   Topic:  {consistency_results['topic']['all_pct']:.1f}% (3회 일치)")
        print(f"   Intent: {consistency_results['intent']['all_pct']:.1f}% (3회 일치)")
        print(f"   Tone:   {consistency_results['tone']['all_pct']:.1f}% (3회 일치)")
        print(f"   전체:   {consistency_results['full']['all_pct']:.1f}% (3회 일치)")

    if conf_results:
        print("\n2. Confidence 구간별 일관성 (Post 수준):")
        print("   -> Confidence가 높을수록 일관성이 높은지 확인")

        # 간단 요약: conf=80-89 vs conf=0 비교
        for field in ['topic', 'intent', 'tone']:
            results = conf_results.get(field, [])
            high_conf = next((r for r in results if r['bin'] == "80-89"), None)
            zero_conf = next((r for r in results if r['bin'] == "0 (판단불가)"), None)

            if high_conf and zero_conf:
                diff = high_conf['pct'] - zero_conf['pct']
                print(f"   {field.capitalize()}: conf=80-89 ({high_conf['pct']:.1f}%) vs conf=0 ({zero_conf['pct']:.1f}%) -> 차이 {diff:+.1f}%")

    print(f"\n{'=' * 70}\n")

    return {
        'consistency': consistency_results,
        'conf_analysis': conf_results
    }


if __name__ == "__main__":
    results = evaluate_self_consistency()