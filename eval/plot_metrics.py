"""eval/metrics.csv를 화면에 표로 표시 (구역 × 방식별 R², MAE, ±20% 적중 표)

python eval/plot_metrics.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parent
table = pd.read_csv(OUT / "metrics.csv", encoding="utf-8-sig")

METHODS = {"평균실거래가": "평균\n실거래가", "면적고려평균실거래가": "면적 고려\n평균 실거래가", "선형회귀": "선형회귀", "신경망": "신경망"}
GROUPS = [  # (열 접미사, 제목, 표시 형식, 큰 값이 좋은가)
    ("R2", "R²", "{:.2f}", True),
    ("MAE", "MAE (만원)", "{:.1f}", False),
    ("±20%적중(%)", "±20% 적중 (%)", "{:.0f}", True),
]
INK, SUB, LINE, ACCENT = "#16181d", "#7b8089", "#d9dce1", "#123c7a"

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})

# 열 위치 (단위: 표 좌표)
AREA_W, N_W, CELL_W, GAP = 2.5, 0.9, 1.3, 0.3
ROW_H, HEAD_H = 0.52, 1.25
n_rows = len(table)
group_x = [AREA_W + N_W + GAP + g * (4 * CELL_W + GAP) for g in range(len(GROUPS))]
width = group_x[-1] + 4 * CELL_W
height = HEAD_H + n_rows * ROW_H

fig, ax = plt.subplots(figsize=(width * 0.82, height * 0.82 + 0.2))
ax.set_xlim(0, width)
ax.set_ylim(height + 0.05, -0.05)
ax.axis("off")


def text(x, y, s, **kw):
    ax.text(x, y, s, va="center", fontsize=kw.pop("size", 11), color=kw.pop("color", INK), **kw)


# 머리글
text(0.05, HEAD_H - 0.32, "구역", weight="bold", size=10.5, color=SUB)
text(AREA_W + N_W - 0.05, HEAD_H - 0.32, "건수", ha="right", weight="bold", size=10.5, color=SUB)
for x0, (_, title, _, _) in zip(group_x, GROUPS):
    text(x0 + 2 * CELL_W, 0.22, title, ha="center", weight="bold", size=12.5)
    ax.plot([x0 + 0.05, x0 + 4 * CELL_W - 0.05], [0.45, 0.45], color=INK, lw=1.2)
    for i, label in enumerate(METHODS.values()):
        text(x0 + (i + 1) * CELL_W - 0.08, HEAD_H - 0.38, label, ha="right", size=9.5,
             color=INK if i >= 2 else SUB, weight="bold" if i >= 2 else "normal", linespacing=1.15)
ax.plot([0, width], [HEAD_H, HEAD_H], color=INK, lw=1.6)

# 본문: 그룹마다 가장 좋은 값은 파란 글씨
for r, row in table.iterrows():
    y = HEAD_H + (r + 0.5) * ROW_H
    first = r == 0
    text(0.05, y, row["구역"], weight="bold" if first else "normal")
    text(AREA_W + N_W - 0.05, y, f"{row['건수']:,}", ha="right", color=SUB, size=10)
    for x0, (suffix, _, fmt, higher) in zip(group_x, GROUPS):
        vals = [row[f"{m}_{suffix}"] for m in METHODS]
        best = max(vals) if higher else min(vals)
        for i, v in enumerate(vals):
            text(x0 + (i + 1) * CELL_W - 0.12, y, fmt.format(v), ha="right", size=11,
                 color=ACCENT if v == best else (SUB if i < 2 else INK), weight="bold" if v == best else "normal")
    y_line = HEAD_H + (r + 1) * ROW_H
    ax.plot([0, width], [y_line, y_line], color=INK if first else LINE, lw=1.0 if first else 0.7)

fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
plt.show()
