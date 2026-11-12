# src/23_e2_conf_distribution.py
# E2 라벨 confidence 분포 확인 (휴먼 검증 샘플링 구간 결정용)
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

SRC  = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
LABEL_CSV = os.path.join(ROOT, "results", "E2", "ag_E2_labels_test_3.csv")
OUT_PNG = os.path.join(ROOT, "results", "val", "conf_distribution_analysis.png")

# --- 데이터 로드 ---
df = pd.read_csv(LABEL_CSV)

if "conf" not in df.columns:
    raise KeyError("conf 컬럼이 필요합니다.")

# --- 기술통계량 출력 ---
print("\n" + "="*50)
print("Confidence 분포 분석")
print("="*50)
print(f"\n총 데이터 개수: {len(df):,}")
print(f"\n[기술통계]")
print(f"  평균(Mean):     {df['conf'].mean():.2f}")
print(f"  중앙값(Median):  {df['conf'].median():.2f}")
print(f"  표준편차(Std):   {df['conf'].std():.2f}")
print(f"  최소값(Min):     {df['conf'].min():.2f}")
print(f"  최대값(Max):     {df['conf'].max():.2f}")
print(f"  25% 백분위:      {df['conf'].quantile(0.25):.2f}")
print(f"  50% 백분위:      {df['conf'].quantile(0.50):.2f}")
print(f"  75% 백분위:      {df['conf'].quantile(0.75):.2f}")

# --- 구간별 개수 ---
print(f"\n[구간별 분포]")
bins = [0, 10, 30, 50, 70, 90, 100]
labels_txt = ['0-10', '10-30', '30-50', '50-70', '70-90', '90-100']
df['conf_range'] = pd.cut(df['conf'], bins=bins, labels=labels_txt, include_lowest=True)

for label in labels_txt:
    count = (df['conf_range'] == label).sum()
    pct = count / len(df) * 100
    bar = '█' * int(pct / 2)  # 막대 그래프
    print(f"  {label:>8}: {count:>6,} ({pct:>5.1f}%) {bar}")

# --- 제안 구간별 분포 ---
print(f"\n[제안 구간 (0-30-70-100)]")
df['conf_bin'] = pd.cut(df['conf'], bins=[0, 30, 70, 100],
                         labels=['low', 'mid', 'high'], include_lowest=True)
for bin_name in ['low', 'mid', 'high']:
    count = (df['conf_bin'] == bin_name).sum()
    pct = count / len(df) * 100
    bar = '█' * int(pct / 2)
    print(f"  {bin_name:>4}: {count:>6,} ({pct:>5.1f}%) {bar}")

# --- 시각화 ---
matplotlib.rcParams['font.family'] = 'Malgun Gothic'
matplotlib.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# (1) 히스토그램 - 전체
axes[0, 0].hist(df["conf"], bins=50, edgecolor='black', alpha=0.7, color='steelblue')
axes[0, 0].axvline(30, color='red', linestyle='--', linewidth=2, label='Low/Mid (30)')
axes[0, 0].axvline(70, color='orange', linestyle='--', linewidth=2, label='Mid/High (70)')
axes[0, 0].set_xlabel('Confidence Score', fontsize=11)
axes[0, 0].set_ylabel('Frequency', fontsize=11)
axes[0, 0].set_title('(1) Confidence 분포 (히스토그램)', fontsize=13, fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# (2) 박스플롯
bp = axes[0, 1].boxplot(df["conf"], vert=True, patch_artist=True,
                         boxprops=dict(facecolor='lightblue', alpha=0.7),
                         medianprops=dict(color='red', linewidth=2),
                         whiskerprops=dict(linewidth=1.5),
                         capprops=dict(linewidth=1.5))
axes[0, 1].axhline(30, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
axes[0, 1].axhline(70, color='orange', linestyle='--', linewidth=1.5, alpha=0.7)
axes[0, 1].set_ylabel('Confidence Score', fontsize=11)
axes[0, 1].set_title('(2) 박스플롯 (중앙값, 사분위수)', fontsize=13, fontweight='bold')
axes[0, 1].set_xticklabels(['Confidence'])
axes[0, 1].grid(alpha=0.3, axis='y')

# (3) 구간별 막대그래프
range_counts = df['conf_range'].value_counts().sort_index()
axes[1, 0].bar(range(len(range_counts)), range_counts.values,
               color=['#ff6b6b', '#feca57', '#48dbfb', '#1dd1a1', '#5f27cd', '#341f97'],
               edgecolor='black', alpha=0.8)
axes[1, 0].set_xticks(range(len(range_counts)))
axes[1, 0].set_xticklabels(range_counts.index, rotation=0)
axes[1, 0].set_xlabel('Confidence 구간', fontsize=11)
axes[1, 0].set_ylabel('개수', fontsize=11)
axes[1, 0].set_title('(3) 구간별 데이터 개수', fontsize=13, fontweight='bold')
axes[1, 0].grid(alpha=0.3, axis='y')

# 값 표시
for i, v in enumerate(range_counts.values):
    axes[1, 0].text(i, v + max(range_counts.values)*0.02, f'{v:,}',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

# (4) 제안 구간 파이차트
bin_counts = df['conf_bin'].value_counts()
colors_pie = ['#ff6b6b', '#feca57', '#1dd1a1']
axes[1, 1].pie(bin_counts.values, labels=bin_counts.index, autopct='%1.1f%%',
               colors=colors_pie, startangle=90, textprops={'fontsize': 11, 'fontweight': 'bold'})
axes[1, 1].set_title('(4) 제안 구간 비율 (low/mid/high)', fontsize=13, fontweight='bold')

plt.tight_layout()
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
plt.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
print(f"\n시각화 저장: {OUT_PNG}")
print("="*50)

plt.show()