# src/25_e2_human_val_conf_gt0.py
# 휴먼 검증 분석 (conf=0 샘플 제외)

import csv
import os
import numpy as np
from collections import defaultdict, Counter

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
    print(f"휴먼 검증 분석 (conf=0 제외 버전)")
    print(f"{'=' * 70}")

    # 파일 존재 확인
    if not os.path.exists(human_csv):
        print(f"파일 없음: {human_csv}")
        return

    # 데이터 로드
    with open(human_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"총 샘플 수: {len(rows)}개\n")

    # remarks 있는 행 확인
    rows_with_remarks = [r for r in rows if r.get('remarks', '').strip()]
    print(f"Remarks 작성된 샘플: {len(rows_with_remarks)}개")

    # topic_gold가 비어있는 행 제외 (아직 검증 안 된 것)
    validated_rows = [r for r in rows if r.get('topic_gold', '').strip()]

    if len(validated_rows) == 0:
        print("\n아직 검증된 샘플이 없습니다. topic_gold 등을 작성해주세요.")
        return

    print(f"검증 완료된 샘플: {len(validated_rows)}개\n")

    # =============================================
    # 1. 정확도 계산
    # =============================================
    print(f"{'=' * 70}")
    print(f"1) 정확도 (Accuracy)")
    print(f"{'=' * 70}\n")

    accuracy_results = {}

    for field in ['topic', 'intent', 'tone']:
        field_gold = f"{field}_gold"

        # 정확히 일치하는 경우 (슬래시 처리 포함)
        total_match = sum(1 for r in validated_rows
                          if is_match(r[field], r[field_gold]))

        n = len(validated_rows)

        accuracy_results[field] = {
            'total': total_match,
            'accuracy': total_match / n if n > 0 else 0
        }

        print(f"{field.upper()}")
        print(f"   정확히 일치:  {total_match:2d}/{n} ({total_match / n * 100:5.1f}%)")
        print()

    # =============================================
    # 2. Confidence vs 정확도 (conf>0만)
    # =============================================
    print(f"{'=' * 70}")
    print(f"2) Confidence vs 정확도 (conf>0만, unknown 제외)")
    print(f"{'=' * 70}\n")

    conf_match = []
    conf_mismatch = []
    conf_zero_count = 0

    for r in validated_rows:
        try:
            conf = float(r['conf'])
        except:
            continue

        # conf=0은 제외 (unknown 판단 보류)
        if conf == 0:
            conf_zero_count += 1
            continue

        # topic, intent, tone 모두 확인
        topic_correct = is_match(r['topic'], r['topic_gold'])
        intent_correct = is_match(r['intent'], r['intent_gold'])
        tone_correct = is_match(r['tone'], r['tone_gold'])

        # 세 가지 모두 맞아야 완전히 정확
        is_fully_correct = topic_correct and intent_correct and tone_correct

        if is_fully_correct:
            conf_match.append(conf)
        else:
            conf_mismatch.append(conf)

    print(f"전체 샘플: {len(validated_rows)}개")
    print(f"  - conf=0 (unknown): {conf_zero_count}개 -> 상관계수 계산에서 제외")
    print(f"  - conf>0 샘플: {len(conf_match) + len(conf_mismatch)}개")
    print()
    print(f"conf>0 중에서:")
    print(f"  완전 일치 (topic+intent+tone 모두): {len(conf_match)}개")
    print(f"  불일치 (하나라도 틀림):            {len(conf_mismatch)}개")
    print()

    if conf_match:
        print(f"완전 일치 시 (conf>0)")
        print(f"   평균 conf: {np.mean(conf_match):.3f}")
        print(f"   중앙값:    {np.median(conf_match):.3f}")
        print(f"   범위:      {min(conf_match):.3f} ~ {max(conf_match):.3f}")
        print()

    if conf_mismatch:
        print(f"불일치 시 (conf>0)")
        print(f"   평균 conf: {np.mean(conf_mismatch):.3f}")
        print(f"   중앙값:    {np.median(conf_mismatch):.3f}")
        print(f"   범위:      {min(conf_mismatch):.3f} ~ {max(conf_mismatch):.3f}")
        print()

    # 상관계수 (conf>0만)
    corr_filtered = None
    if len(conf_match) + len(conf_mismatch) > 1:
        confs = conf_match + conf_mismatch
        correct = [1] * len(conf_match) + [0] * len(conf_mismatch)

        if len(set(correct)) > 1:  # 두 클래스 모두 존재
            corr_filtered = np.corrcoef(confs, correct)[0, 1]
            print(f"상관계수 r(conf, 전체 정확도) = {corr_filtered:.3f} (conf>0만)")

            if corr_filtered > 0.5:
                print(f"   -> 강한 양의 상관: conf가 높을수록 정확도 높음")
            elif corr_filtered > 0.3:
                print(f"   -> 중간 양의 상관: conf가 어느 정도 신뢰 가능")
            elif corr_filtered > 0:
                print(f"   -> 약한 양의 상관: conf의 예측력 제한적")
            else:
                print(f"   -> 음의 상관 또는 무관: conf가 정확도와 무관")
            print()

    # =============================================
    # 2-2. 각 필드별 Confidence 분석 (conf>0만)
    # =============================================
    print(f"{'=' * 70}")
    print(f"2-2) 각 필드별 Confidence vs 정확도 (conf>0만)")
    print(f"{'=' * 70}\n")

    field_conf_results = {}

    for field in ['topic', 'intent', 'tone']:
        field_gold = f"{field}_gold"

        conf_match = []
        conf_mismatch = []
        field_conf_zero = 0

        for r in validated_rows:
            try:
                conf = float(r['conf'])
            except:
                continue

            # conf=0 제외
            if conf == 0:
                field_conf_zero += 1
                continue

            is_correct = is_match(r[field], r[field_gold])

            if is_correct:
                conf_match.append(conf)
            else:
                conf_mismatch.append(conf)

        print(f"[{field.upper()}]")
        print(f"conf>0 샘플 - 일치: {len(conf_match)}개 / 불일치: {len(conf_mismatch)}개")
        print(f"(conf=0 제외: {field_conf_zero}개)")

        if conf_match:
            print(f"  일치 시 - 평균: {np.mean(conf_match):.3f}, 중앙값: {np.median(conf_match):.3f}")

        if conf_mismatch:
            print(f"  불일치 시 - 평균: {np.mean(conf_mismatch):.3f}, 중앙값: {np.median(conf_mismatch):.3f}")

        field_corr = None
        if conf_match and conf_mismatch:
            diff = np.mean(conf_match) - np.mean(conf_mismatch)
            print(f"  차이: {diff:+.3f}")

            # 상관계수 계산 (conf>0만)
            confs = conf_match + conf_mismatch
            correct = [1] * len(conf_match) + [0] * len(conf_mismatch)

            if len(set(correct)) > 1:
                field_corr = np.corrcoef(confs, correct)[0, 1]
                print(f"  상관계수 (conf>0): {field_corr:.3f}")

                if field_corr > 0.3:
                    print(f"  -> 양의 상관: conf가 높을수록 정확도 높음")
                elif field_corr > 0:
                    print(f"  -> 약한 양의 상관")
                elif field_corr < -0.3:
                    print(f"  -> 음의 상관: 문제 있음")
                else:
                    print(f"  -> 무관: conf가 정확도 예측에 도움 안 됨")

        print()

        field_conf_results[field] = {
            'match_mean': np.mean(conf_match) if conf_match else 0,
            'mismatch_mean': np.mean(conf_mismatch) if conf_mismatch else 0,
            'correlation': field_corr
        }

    # =============================================
    # 3. 오류 유형 분석 (topic 기준)
    # =============================================
    print(f"{'=' * 70}")
    print(f"3) 주요 오류 사례 (topic)")
    print(f"{'=' * 70}\n")

    errors = []
    for r in validated_rows:
        if not is_match(r['topic'], r['topic_gold']):
            errors.append(r)

    if len(errors) == 0:
        print("오류 없음! 모든 topic 예측이 정확합니다.\n")
    else:
        print(f"총 오류: {len(errors)}개\n")

        # Confidence 높은 순으로 정렬 (확신했지만 틀린 것 우선)
        errors_sorted = sorted(errors, key=lambda x: float(x.get('conf', 0)), reverse=True)

        for i, r in enumerate(errors_sorted[:10], 1):
            print(f"{'-' * 70}")
            print(f"오류 {i}. doc_id: {r['doc_id'][:20]}...")
            print(f"   GPT 예측: {r['topic']:15s} (conf={r['conf']})")
            print(f"   정답:     {r['topic_gold']:15s}")

            # 텍스트 미리보기
            text_preview = r.get('text', '')[:100].replace('\n', ' ')
            print(f"   텍스트:   {text_preview}...")

            # Remarks 있으면 출력
            if r.get('remarks', '').strip():
                remarks_preview = r['remarks'][:150].replace('\n', ' ')
                print(f"   Note:  {remarks_preview}...")
            print()

    # =============================================
    # 4. 오류 패턴 분석
    # =============================================
    print(f"{'=' * 70}")
    print(f"4) 오류 패턴 분석")
    print(f"{'=' * 70}\n")

    if len(errors) > 0:
        # 혼동 행렬 (Confusion pairs)
        confusion_pairs = defaultdict(int)
        for r in errors:
            pred = r['topic'].strip()
            gold = r['topic_gold'].strip()
            # 슬래시 있으면 첫 번째 것 사용
            if '/' in gold:
                gold = gold.split('/')[0].strip()
            confusion_pairs[(pred, gold)] += 1

        print("혼동된 카테고리 쌍 (GPT 예측 -> 실제 정답):")
        for (pred, gold), count in sorted(confusion_pairs.items(),
                                          key=lambda x: x[1], reverse=True)[:5]:
            print(f"   {pred:15s} -> {gold:15s} : {count}회")
        print()

    # =============================================
    # 5. Unknown 분석 (conf=0 케이스 포함)
    # =============================================
    print(f"{'=' * 70}")
    print(f"5) Unknown 카테고리 분석")
    print(f"{'=' * 70}\n")

    # Unknown 예측 분석
    unknown_pred = [r for r in validated_rows if r['topic'].strip() == 'unknown']
    unknown_gold = [r for r in validated_rows if 'unknown' in r['topic_gold'].strip()]

    # conf=0 케이스 분석
    conf_zero_rows = [r for r in validated_rows if float(r.get('conf', 0)) == 0]

    print(f"GPT가 unknown으로 예측: {len(unknown_pred)}개")
    print(f"실제로 unknown:         {len(unknown_gold)}개")
    print(f"conf=0 (판단 보류):     {len(conf_zero_rows)}개")
    print()

    if len(unknown_pred) > 0:
        print(f"GPT가 unknown으로 예측한 것의 실제 라벨:")
        unknown_gold_labels = Counter([r['topic_gold'].strip() for r in unknown_pred])
        for label, count in unknown_gold_labels.most_common():
            print(f"   {label:15s}: {count}개")

        # Unknown 예측 정확도
        unknown_correct = sum(1 for r in unknown_pred if 'unknown' in r['topic_gold'].strip())
        unknown_acc = unknown_correct / len(unknown_pred) if len(unknown_pred) > 0 else 0
        print(f"\nUnknown 예측 정확도: {unknown_correct}/{len(unknown_pred)} = {unknown_acc:.1%}")
        print()

    # conf=0 케이스의 정확도
    if len(conf_zero_rows) > 0:
        print(f"conf=0 (판단 보류) 케이스 분석:")
        conf_zero_correct = 0
        for r in conf_zero_rows:
            topic_ok = is_match(r['topic'], r['topic_gold'])
            intent_ok = is_match(r['intent'], r['intent_gold'])
            tone_ok = is_match(r['tone'], r['tone_gold'])
            if topic_ok and intent_ok and tone_ok:
                conf_zero_correct += 1

        conf_zero_acc = conf_zero_correct / len(conf_zero_rows)
        print(f"  완전 일치: {conf_zero_correct}/{len(conf_zero_rows)} = {conf_zero_acc:.1%}")
        print(f"  -> 모델이 불확실할 때 적절히 판단을 보류하는지 평가")
        print()

    # =============================================
    # 6. Confidence 분포 상세 분석
    # =============================================
    print(f"{'=' * 70}")
    print(f"6) Confidence 분포 상세 분석")
    print(f"{'=' * 70}\n")

    all_confs = []
    for r in validated_rows:
        try:
            conf = float(r['conf'])
            all_confs.append(conf)
        except:
            pass

    if all_confs:
        print(f"전체 Confidence 통계:")
        print(f"   평균:   {np.mean(all_confs):.3f}")
        print(f"   중앙값: {np.median(all_confs):.3f}")
        print(f"   표준편차: {np.std(all_confs):.3f}")
        print(f"   범위:   {min(all_confs):.3f} ~ {max(all_confs):.3f}")
        print()

        # Confidence 값별 빈도
        conf_counts = Counter(all_confs)
        print(f"Confidence 값 분포:")
        for conf_val in sorted(conf_counts.keys(), reverse=True):
            count = conf_counts[conf_val]
            print(f"   {conf_val:5.0f}: {count:2d}개 {'█' * count}")
        print()

    # =============================================
    # 7. 요약 리포트
    # =============================================
    print(f"{'=' * 70}")
    print(f"요약 리포트")
    print(f"{'=' * 70}\n")

    print(f"총 샘플:          {len(rows)}개")
    print(f"검증 완료:        {len(validated_rows)}개")
    print(f"Remarks 작성:     {len(rows_with_remarks)}개")
    print()
    print(f"Topic 정확도:     {accuracy_results['topic']['accuracy'] * 100:.1f}%")
    print(f"Intent 정확도:    {accuracy_results['intent']['accuracy'] * 100:.1f}%")
    print(f"Tone 정확도:      {accuracy_results['tone']['accuracy'] * 100:.1f}%")
    print()

    if conf_match and conf_mismatch:
        print(f"평균 Confidence (conf>0만, 전체 일치 기준):")
        print(f"  완전 일치 시:   {np.mean(conf_match):.3f}")
        print(f"  불일치 시:      {np.mean(conf_mismatch):.3f}")
        print(f"  차이:           {np.mean(conf_match) - np.mean(conf_mismatch):+.3f}")
        print()

        if corr_filtered is not None:
            print(f"상관계수 (conf>0): {corr_filtered:.3f}")
            print()

    print(f"각 필드별 평균 Confidence (conf>0):")
    for field in ['topic', 'intent', 'tone']:
        if field in field_conf_results:
            res = field_conf_results[field]
            corr_str = f" / corr: {res['correlation']:.3f}" if res['correlation'] is not None else ""
            print(
                f"  {field.upper():6s} - 일치: {res['match_mean']:.3f} / 불일치: {res['mismatch_mean']:.3f} / 차이: {res['match_mean'] - res['mismatch_mean']:+.3f}{corr_str}")

    print(f"\n{'=' * 70}\n")

    return {
        'total_samples': len(rows),
        'validated_samples': len(validated_rows),
        'topic_acc': accuracy_results['topic']['accuracy'],
        'intent_acc': accuracy_results['intent']['accuracy'],
        'tone_acc': accuracy_results['tone']['accuracy'],
        'conf_match_mean': np.mean(conf_match) if conf_match else 0,
        'conf_mismatch_mean': np.mean(conf_mismatch) if conf_mismatch else 0,
        'correlation_filtered': corr_filtered,
        'error_count': len(errors),
        'conf_zero_count': conf_zero_count
    }


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    csv_file = args[0] if len(args) >= 1 else HUMAN_CSV

    print("[CONFIG] 23_e2_human_validation_fixed (conf=0 제외)")
    print(f"  input: {csv_file}\n")

    results = evaluate_human_validation(csv_file)