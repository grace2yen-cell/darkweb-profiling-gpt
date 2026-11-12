# src/25_e2_human_val_summary.py
# 휴먼 검증 분석: 1. 정확도, 2. 정확도-신뢰도 상관관계

import csv
import os
import numpy as np
from collections import Counter

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
HUMAN_CSV = os.path.join(ROOT, "results", "val", "human_sample_val_labels_gold.csv")


def is_match(pred, gold):
    """예측값과 정답이 일치하는지 확인 (슬래시 처리 포함)"""
    pred = pred.strip()
    gold = gold.strip()

    if pred == gold:
        return True

    # 슬래시로 구분된 경우 (예: "warn/other")
    if '/' in gold:
        gold_options = [g.strip() for g in gold.split('/')]
        if pred in gold_options:
            return True

    return False


def evaluate_human_validation(human_csv):
    """휴먼 검증 결과 분석"""

    print(f"\n{'=' * 70}")
    print(f"휴먼 검증 분석")
    print(f"{'=' * 70}")

    # 데이터 로드
    if not os.path.exists(human_csv):
        print(f"파일 없음: {human_csv}")
        return

    with open(human_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # 검증 완료된 샘플만
    validated_rows = [r for r in rows if r.get('topic_gold', '').strip()]

    if len(validated_rows) == 0:
        print("\n검증된 샘플이 없습니다.")
        return

    print(f"\n총 샘플: {len(rows)}개")
    print(f"검증 완료: {len(validated_rows)}개")

    # =============================================
    # 1. 정확도 (Accuracy)
    # =============================================
    print(f"\n{'=' * 70}")
    print(f"1. 정확도 (Accuracy)")
    print(f"{'=' * 70}\n")

    accuracy_results = {}

    for field in ['topic', 'intent', 'tone']:
        field_gold = f"{field}_gold"

        match_count = sum(1 for r in validated_rows
                         if is_match(r[field], r[field_gold]))

        n = len(validated_rows)
        accuracy = match_count / n if n > 0 else 0

        accuracy_results[field] = {
            'match': match_count,
            'total': n,
            'accuracy': accuracy
        }

        print(f"{field.upper():8s}: {match_count:2d}/{n} ({accuracy * 100:5.1f}%)")

    # 전체 일치 (3개 모두 맞은 경우)
    full_match = sum(1 for r in validated_rows
                     if is_match(r['topic'], r['topic_gold'])
                     and is_match(r['intent'], r['intent_gold'])
                     and is_match(r['tone'], r['tone_gold']))

    full_accuracy = full_match / len(validated_rows)
    print(f"\n전체 일치: {full_match}/{len(validated_rows)} ({full_accuracy * 100:5.1f}%)")

    # =============================================
    # 2. 정확도-신뢰도 상관관계
    #    (conf>0 & unknown 제외)
    # =============================================
    print(f"\n{'=' * 70}")
    print(f"2. 정확도-신뢰도 상관관계 (conf>0 & unknown 제외)")
    print(f"{'=' * 70}\n")

    correlation_results = {}

    for field in ['topic', 'intent', 'tone']:
        field_gold = f"{field}_gold"

        # conf>0이고 해당 필드가 unknown이 아닌 샘플만
        filtered_rows = [r for r in validated_rows
                         if float(r['conf']) > 0 and r[field] != 'unknown']

        if len(filtered_rows) < 2:
            print(f"{field.upper()}: 샘플 부족 (n={len(filtered_rows)})")
            correlation_results[field] = None
            continue

        # conf와 정확도(0/1) 리스트
        confs = []
        corrects = []

        for r in filtered_rows:
            conf = float(r['conf'])
            is_correct = 1 if is_match(r[field], r[field_gold]) else 0

            confs.append(conf)
            corrects.append(is_correct)

        # 맞은 것과 틀린 것의 평균 conf
        conf_correct = [c for c, corr in zip(confs, corrects) if corr == 1]
        conf_incorrect = [c for c, corr in zip(confs, corrects) if corr == 0]

        n_correct = len(conf_correct)
        n_incorrect = len(conf_incorrect)

        # 상관계수 계산
        if len(set(corrects)) > 1:  # 두 클래스 모두 존재
            corr = np.corrcoef(confs, corrects)[0, 1]
        else:
            corr = None

        correlation_results[field] = {
            'n': len(filtered_rows),
            'n_correct': n_correct,
            'n_incorrect': n_incorrect,
            'mean_conf_correct': np.mean(conf_correct) if conf_correct else None,
            'mean_conf_incorrect': np.mean(conf_incorrect) if conf_incorrect else None,
            'correlation': corr
        }

        # 출력
        print(f"[{field.upper()}] (n={len(filtered_rows)})")
        print(f"  일치: {n_correct}개, 불일치: {n_incorrect}개")

        if conf_correct:
            print(f"  일치 시 평균 conf:   {np.mean(conf_correct):.1f}")
        if conf_incorrect:
            print(f"  불일치 시 평균 conf: {np.mean(conf_incorrect):.1f}")

        if corr is not None:
            print(f"  상관계수 r = {corr:.3f}")

            # 해석
            if corr > 0.5:
                interpretation = "강한 양의 상관"
            elif corr > 0.3:
                interpretation = "중간 양의 상관"
            elif corr > 0:
                interpretation = "약한 양의 상관"
            elif corr > -0.3:
                interpretation = "무관"
            else:
                interpretation = "음의 상관"

            print(f"  -> {interpretation}")
        else:
            print(f"  상관계수 계산 불가 (한 클래스만 존재)")

        print()

    # =============================================
    # 요약
    # =============================================
    print(f"{'=' * 70}")
    print(f"요약")
    print(f"{'=' * 70}\n")

    print("정확도:")
    print(f"  Topic:    {accuracy_results['topic']['accuracy'] * 100:.1f}%")
    print(f"  Intent:   {accuracy_results['intent']['accuracy'] * 100:.1f}%")
    print(f"  Tone:     {accuracy_results['tone']['accuracy'] * 100:.1f}%")
    print(f"  전체:     {full_accuracy * 100:.1f}%")

    print("\n상관계수 (conf>0 & unknown 제외):")
    for field in ['topic', 'intent', 'tone']:
        res = correlation_results[field]
        if res and res['correlation'] is not None:
            print(f"  {field.capitalize():8s}: r = {res['correlation']:.3f}")
        else:
            print(f"  {field.capitalize():8s}: 계산 불가")

    print(f"\n{'=' * 70}\n")

    return {
        'accuracy': accuracy_results,
        'full_accuracy': full_accuracy,
        'correlation': correlation_results
    }


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    csv_file = args[0] if len(args) >= 1 else HUMAN_CSV

    print("[CONFIG] 23_e2_human_validation")
    print(f"  input: {csv_file}")

    results = evaluate_human_validation(csv_file)