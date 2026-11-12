# darkweb_llm

> 학습 없이(zero-shot) LLM 프롬프트만으로 다크웹 사용자 성향을 Topic–Intent–Tone 3차원으로 분석하는 2단계 파이프라인.

## 개요

다크웹 포럼(Agora) 게시글을 대상으로 LLM(gpt-4o-mini)을 이용해 다음을 수행한다.

1. **E1 - 저자 검증(Authorship Verification)**: 두 글이 같은 저자의 글인지 문체만으로 판단하고, 같은 저자로 판단된 글을 Union-Find로 묶어 사용자 버킷을 만든다.
2. **E2 - 게시글 라벨링 / 사용자 프로파일링**: 각 글에 topic, intent, tone 라벨을 붙이고 버킷 단위로 분포를 집계한다.
3. **평가**: 3회 반복 라벨링(self-consistency)과 소표본 휴먼 검증으로 라벨 품질을 확인한다.

```
게시글 쌍 --(마스킹)--> E1 저자 검증 (LLM, 문체만) --> conf >= τ(0.30) 엣지
          --> Union-Find 버킷 (= 사용자 단위) --> E2 Topic/Intent/Tone 라벨링
          --> 버킷별 분포 + Topic 엔트로피 --> 평가 (self-consistency, 휴먼 검증)
```

## 실험 설정

| 항목 | 값 |
|---|---|
| 데이터 | VeriDark Agora test에서 5,000쌍 (라벨 1:1, 길이 3분위 층화) = 10,000문서 |
| 모델 | `gpt-4o-mini`, `temperature=0.2` |
| 전처리 | URL, IP, 지갑 주소, PGP 블록을 `<URL>`, `<IP>`, `<WALLET>`, `<PGP>`로 마스킹 (`src/common.py`) |
| E1 프롬프트 | 문체만 근거로 판단하고 식별자 사용 금지, `{"same": true/false/"unknown", "confidence": 0-100}` JSON 출력 |
| E2 프롬프트 | 식별자 사용 금지, `{"topic", "intent", "tone", "confidence": 0-100, "evidence": [...]}` JSON 출력 |
| shot 수 | E1, E2 모두 zero-shot (프롬프트에 예시 없음) |
| E1 비교 구간 | 문서당 앞부분 최대 200단어 1개 구간 (K=1, `src/common.py`의 `to_snippets`) |
| 엣지 임계값 | τ = 0.30 (val 300쌍 스윕으로 결정, 아래 결과 참고) |

### 라벨 스키마

| 항목 | 값 |
|---|---|
| topic | hacking, drugs, marketplace, financial, arms, pornography, electronics, gambling, violence, security, other, unknown |
| intent | buy, sell, ask_help, share_info, recruit, warn, brag, other, unknown |
| tone | transactional, neutral, hostile, persuasive, urgent, other, unknown |

### 사용자 프로파일 지표

Topic 다양성: $H = -\sum_t p(t)\log_2 p(t)$ ($p(t)$: 주제 출현 확률)

값이 높으면 관심 주제가 다양하고, 낮으면 특정 주제에 집중된 사용자다.
test 결과에서는 대부분의 버킷이 H = 0이고, 글 2개의 주제가 서로 다른 버킷(17~22개)만 H = 1이다.

## 결과

### E1: τ 스윕 (val 300쌍)

| τ | kept | P | R | F1 | BalAcc | MCC |
|---|---|---|---|---|---|---|
| 0.30 | 16 | 1.000 | 0.107 | 0.193 | 0.553 | 0.237 |
| 0.35 | 16 | 1.000 | 0.107 | 0.193 | 0.553 | 0.237 |
| 0.40 | 16 | 1.000 | 0.107 | 0.193 | 0.553 | 0.237 |
| 0.45 | 16 | 1.000 | 0.107 | 0.193 | 0.553 | 0.237 |
| 0.50 | 16 | 1.000 | 0.107 | 0.193 | 0.553 | 0.237 |
| 0.55 | 16 | 1.000 | 0.107 | 0.193 | 0.553 | 0.237 |

- F1, MCC 기준 모두 τ = 0.30을 추천했다.
- val은 true 150 / false 150으로 균형이 맞지만, 모델이 300쌍 중 16쌍만 `same=true`로 예측했고 그 conf가 모두 0.85 이상이었다. 그래서 0.30~0.55 구간에서는 τ가 아무것도 걸러내지 못해 결과가 같다.
- test에 적용한 결과 10,000문서가 9,905버킷으로 묶였다. 거의 1문서 = 1버킷이다.

### E2: Self-consistency (같은 문서 3회 분류, 9,905버킷)

| | Topic | Intent | Tone | 평균 | 3필드 모두 |
|---|---|---|---|---|---|
| 3회 완전 일치 | 90.3% | 87.4% | 86.9% | 88.2% | 78.3% |

- 다수결 일치율은 평균 99.7%다.
- 문서의 81.6%가 conf ≥ 80, 89.9%가 conf > 70으로 나왔다. 신뢰도가 실제보다 높게 나오는 경향(confidence inflation)이 있다.

### E2: 휴먼 검증 (40샘플)

conf 구간(low/mid/high)별 최소 개수를 보장하고 나머지는 실제 분포대로 뽑는 하이브리드 샘플링을 썼다.

| Metric | Topic | Intent | Tone |
|---|---|---|---|
| Accuracy | 72.5% | 67.5% | 62.5% |
| 평균 conf (정답) | 62.9 | 65.9 | 70.4 |
| 평균 conf (오답) | 77.7 | 69.2 | 61.3 |
| conf–정확도 상관 r | −0.210 | −0.049 | +0.140 |

- 세 필드 평균 정확도는 67.5%다.
- Tone에서만 conf와 정확도가 양의 상관을 보였다. 다만 표본이 작아 통계적으로 유의하다고 보기는 어렵다.

### 주요 오류 패턴

- `marketplace` ↔ `security`, `drugs` ↔ `marketplace` 혼동이 잦다.
- 여러 주제가 섞인 글에서 주된 주제(primary focus)를 잘못 고르는 경우가 많다.

## 한계 및 향후 과제

- **E1 재현율이 낮다**: val 재현율이 0.107이라 test에서 버킷이 거의 묶이지 않았고, E2 프로파일 대부분은 글 1개짜리다.
- **신뢰도 인플레이션**: conf 값을 보정된 확률로 해석하면 안 된다.
- **단일 라벨 분류**: 여러 주제가 섞인 글을 제대로 표현하지 못한다.
- **휴먼 검증 규모가 작다**: 40샘플이고 검증자도 비전문가다. 상관계수 |r| ≤ 0.21은 n=40 기준으로 유의하지 않다(p > 0.05).
- **향후 과제**: 프롬프트 개선, 다중 라벨 분류, 전문가 검증, 은어 사전 통합.

## 실행 방법

### 환경

```bash
conda env create -f env.yml      # 또는 pip install -r requirements.txt
conda activate darkweb_llm
export OPENAI_API_KEY=...        # Windows PowerShell: $env:OPENAI_API_KEY="..."
python src/check_api_key.py
```

### 데이터

`data/raw/agora_val.jsonl`, `data/raw/agora_test.jsonl`을 직접 넣어야 한다 (저장소에는 포함하지 않음).
각 줄은 `{"id", "pair": [A, B], "same": bool, "authors": [a, b]}` 형식이다.

### 실행 순서

모든 스크립트는 인자 없이 실행하면 코드 상단의 기본 경로를 쓰고, 인자를 주면 덮어쓴다.

**0) 데이터 준비**

```bash
python src/00_jsonl_to_pairs_csv.py data/raw/agora_test.jsonl data_csv/ag_E1_pairs_test.csv test
python src/01_make_test_sample.py      # 라벨 1:1, 길이 3분위 층화로 5,000쌍 추출
python src/02_check_val_sample.py      # (선택) val 300쌍 층화 샘플링이 가능한지 분포 확인
```

**1) E1 저자 검증**

```bash
# τ 정하기 (val)
python src/10_e1_av_predict.py data_csv/ag_E1_pairs_val_300.csv results/E1/ag_E1_preds_val_300.csv
python src/09_e1_val_sweep.py          # τ별 P / R / F1 / Balanced Acc / MCC

# test
python src/10_e1_av_predict.py         # 인자: [in] [out] [K] [model] [workers]
python src/11_e1_build_edges.py        # 인자: [pairs] [preds] [out] [tau]
python src/12_e1_unionfind_buckets.py  # -> results/E1/ag_E1_buckets_with_text_test.csv
```

**2) E2 라벨링과 집계**

```bash
python src/20_e2_label_posts.py        # 중단돼도 *_checkpoint.csv 에서 이어서 진행
python src/21_e2_aggregate_on.py       # 버킷별 topic/intent/tone 분포 + topic 엔트로피
python src/22_e2_label_stats.py        # unknown 비율, 라벨 분포, conf 통계
```

**3) 평가**

```bash
python src/23_e2_conf_distribution.py  # conf 분포 확인 (샘플링 구간 결정용)
python src/24_e2_sample_human_val.py   # conf 구간별로 휴먼 검증 샘플 40개 추출
# results/val/human_sample_val_labels.csv 에 topic_gold / intent_gold / tone_gold 를 직접 작성
#   -> results/val/human_sample_val_labels_gold.csv 로 저장
python src/25_e2_human_val_summary.py  # 정확도 + 필드별 conf-정확도 상관 (conf>0, unknown 제외)
python src/25_e2_human_val_all.py      # 전체 샘플 기준 상세 분석
python src/25_e2_human_val_conf_gt0.py # conf=0 샘플을 뺀 상세 분석

# 20번을 3회 실행해 ag_E2_labels_test{,_2,_3}.csv 와 user_profile_on_test{,_2,_3}.csv 를 만든 뒤
python src/26_e2_self_consistency.py          # bucket 수준 3회 일치율 / 다수결 일치율
python src/26_e2_self_consistency_by_conf.py  # + conf 구간별 일관성
```

## 데이터 및 윤리

- 데이터셋: VeriDark (Manolache et al., NeurIPS 2022 Datasets & Benchmarks)의 Agora 서브셋. 이 저장소에는 원본을 넣지 않았으니 원 배포처의 이용 조건을 따른다.
- 모델 호출 전에 식별자를 마스킹하고, 프롬프트에서도 식별자 사용을 금지한다.
- 이 코드는 연구·CTI 분석용이며, 특정 개인을 식별하거나 추적하는 용도로 쓰지 않는다.

## 인용

```bibtex
@inproceedings{lee2026darkwebprofiling,
  title     = {프롬프트 기반 다크웹 성향 분석},
  author    = {이예은 and 배유민 and 신건윤},
  booktitle = {KIIS},
  year      = {2025}
}
```

## 감사의 글

이 연구는 2023년도 정부(교육부)의 재원으로 한국연구재단의 지원을 받아 수행된 기초연구사업임 (No. RS-2023-00248132).

## 참고문헌

1. Jin et al., *DarkBERT: A Language Model for the Dark Side of the Internet*, ACL 2023.
2. Alshahrani et al., *Shedding New Light on the Language of the Dark Web*, arXiv:2204.06885, 2022.
3. Manolache et al., *VeriDark: A Large-Scale Benchmark for Authorship Verification on the Dark Web*, NeurIPS 2022.
