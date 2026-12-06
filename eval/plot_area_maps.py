"""대학가 6곳 지도: test 건물별 예측 오차 (잘 맞음 / 높게 / 낮게)

python eval/plot_area_maps.py              # 신경망, 선형회귀, 평균 실거래가 3장
python eval/plot_area_maps.py 선형회귀     # 한 장만
배경 지도: OpenStreetMap 타일을 흑백으로 옅게 (© OpenStreetMap contributors)
"""

import io
import math
import sys
import urllib.request
from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TOL = 0.2  # ±20% 이내면 잘 맞음
ZOOM = 15
TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"

# 방식: (전환월세 열, 제목)
METHODS = {
    "신경망": ("신경망_전환월세", "신경망"),
    "선형회귀": ("선형회귀_전환월세", "선형회귀"),
    "평균실거래가": ("평균실거래가_전환월세", "평균 실거래가 (같은 동, 같은 건물유형)"),
}
AREAS = {  # 구역: 표시할 대학
    "외대, 경희대, 시립대": ["한국외국어대학교", "경희대학교", "서울시립대학교"],
    "서울대": ["서울대학교"],
    "건대": ["건국대학교"],
    "홍대": ["홍익대학교"],
    "연대, 이대": ["연세대학교", "이화여자대학교"],
    "고려대": ["고려대학교"],
}
STYLE = {  # 분류: (색, 범례)
    "낮게": ("tab:blue", f"과소예측 (-{TOL:.0%} 미만)"),
    "적중": ("tab:green", f"적중 (±{TOL:.0%} 이내)"),
    "높게": ("tab:red", f"과대예측 (+{TOL:.0%} 초과)"),
}
TABLE = [("실제", "실제"), ("평균", "평균 실거래가"), ("선형", "선형회귀"), ("신경", "신경망")]  # 아래 표 열


def tile_xy(lat, lon):
    """위경도를 줌 ZOOM의 타일 좌표로 바꾼다 (Web Mercator, y는 아래로 증가)"""
    n = 2 ** ZOOM
    lat = np.radians(lat)
    return (np.asarray(lon) / 360 + 0.5) * n, (1 - np.log(np.tan(lat) + 1 / np.cos(lat)) / math.pi) / 2 * n


@cache
def tile(x, y):
    req = urllib.request.Request(TILE_URL.format(z=ZOOM, x=x, y=y), headers={"User-Agent": "rent-eval-map"})
    with urllib.request.urlopen(req, timeout=20) as res:
        return np.asarray(Image.open(io.BytesIO(res.read())).convert("RGB"))


def basemap(ax, x0, x1, y0, y1):
    """범위를 덮는 타일을 이어 붙여 흑백으로 옅게 깐다"""
    tx = range(int(x0), int(x1) + 1)
    ty = range(int(y0), int(y1) + 1)
    img = np.vstack([np.hstack([tile(x, y) for x in tx]) for y in ty])
    gray = img.mean(axis=2, keepdims=True).repeat(3, axis=2) / 255
    ax.imshow(0.55 + 0.45 * gray, extent=(tx[0], tx[-1] + 1, ty[-1] + 1, ty[0]), zorder=0, interpolation="lanczos")


pred = pd.read_csv(ROOT / "eval/area_predictions.csv", encoding="utf-8-sig")
coords = pd.read_csv(ROOT / "data/dataset/test/test.csv", encoding="utf-8-sig", low_memory=False,
                     usecols=["source_row", "latitude", "longitude"])
pred = pred.merge(coords, on="source_row")

unis = pd.read_csv(ROOT / "data/processed/facilities.csv")
unis = unis[unis["facility_type"].eq("university") & unis["campus_or_line"].eq("본교")].set_index("name")
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})


def buildings_for(col):
    """건물 단위: 오차율 = (예측 − 실제) / 실제 의 건물 내 중앙값, 월세(보증금 1000만원)는 건물 내 중앙값"""
    p = pred.assign(오차율=(pred[col] - pred["정답_전환월세"]) / pred["정답_전환월세"])
    b = p.groupby(["지역구분", "주소"]).agg(
        lat=("latitude", "first"), lon=("longitude", "first"), 오차율=("오차율", "median"), 건수=("오차율", "size"),
        실제=("정답_월세", "median"), 평균=("평균실거래가_월세", "median"),
        선형=("선형회귀_월세", "median"), 신경=("신경망_월세", "median"),
    ).reset_index()
    b["분류"] = np.select([b["오차율"] < -TOL, b["오차율"] > TOL], ["낮게", "높게"], "적중")
    b["x"], b["y"] = tile_xy(b["lat"], b["lon"])
    return b


def draw(method):
    col, title = METHODS[method]
    buildings = buildings_for(col)
    fig, axes = plt.subplots(2, 3, figsize=(15, 12.5))

    for i, (ax, (area, uni_names)) in enumerate(zip(axes.flat, AREAS.items())):
        b = buildings[buildings["지역구분"].eq(area)]
        u = unis.loc[uni_names]
        ux, uy = tile_xy(u["latitude"].to_numpy(), u["longitude"].to_numpy())
        xs, ys = np.r_[b["x"], ux], np.r_[b["y"], uy]
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + 0.25
        x0, x1, y0, y1 = cx - half, cx + half, cy - half, cy + half
        basemap(ax, x0, x1, y0, y1)

        for cls in ["적중", "높게", "낮게"]:
            s = b[b["분류"].eq(cls)]
            ax.scatter(s["x"], s["y"], s=22, color=STYLE[cls][0], zorder=3)
        ax.scatter(ux, uy, marker="^", s=70, color="black", zorder=5)
        for name, x, y in zip(uni_names, ux, uy):
            ax.annotate(name, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=9, zorder=6)

        # 분류마다 거래가 가장 많은 건물 1곳: 지도에 번호, 아래 표에 월세(보증금 1000만원, 만원)
        picks = [b[b["분류"].eq(c)].nlargest(1, "건수") for c in ["적중", "높게", "낮게"]]
        picks = pd.concat([p for p in picks if not p.empty])
        rows = []
        for k, (_, r) in enumerate(picks.iterrows(), start=1):
            ax.annotate(str(k), (r["x"], r["y"]), xytext=(4, -10), textcoords="offset points", fontsize=9,
                        fontweight="bold", zorder=6)
            rows.append([str(k), r["주소"].split(" ", 2)[2]] + [f"{r[key]:.0f}" for key, _ in TABLE])
        table = ax.table(cellText=rows, colLabels=["", "주소"] + [h for _, h in TABLE], loc="bottom",
                         bbox=[0, -0.3, 1, 0.26], colWidths=[0.05, 0.31, 0.12, 0.2, 0.16, 0.16])
        table.auto_set_font_size(False)
        table.set_fontsize(9)

        hit = b["분류"].eq("적중").mean()
        ax.set_title(f"({'abcdef'[i]}) {area} (건물 {len(b)}개, 적중 {hit:.0%})", fontsize=11, loc="left")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_xticks([])
        ax.set_yticks([])

    handles = [plt.Line2D([], [], ls="", marker="o", markersize=6, color=c, label=l) for c, l in STYLE.values()]
    handles.append(plt.Line2D([], [], ls="", marker="^", markersize=7, color="black", label="대학"))
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=10, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(f"{title} 예측 오차 (표: 보증금 1000만원 기준 월세, 만원)", fontsize=13, y=0.995)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.1, wspace=0.08, hspace=0.45)
    return fig


for method in sys.argv[1:] or list(METHODS):
    draw(method)
plt.show()
