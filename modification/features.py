"""팀 train/test 거래에 계약 조건(계약기간, 신규/갱신)을 붙이고 모델 변수를 만든다.

python modification/features.py
결과: modification/data/features.pkl

입력
- data/dataset/train/fold1~5.csv, data/dataset/test/test.csv  (팀 분할, 건드리지 않음)
- modification/data/seoul_rent_2026.csv     서울 열린데이터광장 "서울시 부동산 전월세가 정보" (2026년 접수분)
- modification/data/rtms_rowhouse_2025.csv  국토부 연립다세대 전월세 API (2025년 9~12월, fetch_rtms.py)
- modification/data/rtms_officetel_2025.csv 국토부 오피스텔 전월세 API (2025년 9~12월, fetch_rtms.py)

매칭 기준: 자치구, 법정동, 본번, 부번, 층, 계약일, 임대면적, 보증금, 월세가 모두 같은 거래.
그 건물의 다른 거래 정보(건물 이력)는 쓰지 않는다. 처음 보는 건물에도 쓸 수 있게 하기 위해서다.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "modification" / "data"
TARGET = "전환월세_공표(만원)"


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def term_months(text):
    """'25.12~27.12'이면 24"""
    m = re.match(r"(\d+)\.(\d+)~(\d+)\.(\d+)", str(text).strip())
    return np.nan if not m else (int(m[3]) - int(m[1])) * 12 + int(m[4]) - int(m[2])


# ── 팀 데이터 (fold 0 = test) ──
parts = [read(ROOT / f"data/dataset/train/fold{k}.csv").assign(fold=k) for k in range(1, 6)]
parts.append(read(ROOT / "data/dataset/test/test.csv").assign(fold=0))
d = pd.concat(parts, ignore_index=True)
for c in ["자치구코드", "법정동코드", "본번", "부번", "층", "계약일", "보증금(만원)", "임대료(만원)"]:
    d[c] = pd.to_numeric(d[c], errors="coerce")
d["임대면적"] = d["임대면적"].round(2)

# ── 1) 서울시 원자료(2026년 접수): 법정동코드로 매칭 ──
raw = pd.read_csv(DATA / "seoul_rent_2026.csv", encoding="cp949", low_memory=False)
raw = raw[raw["전월세 구분"] == "월세"].rename(columns={"임대면적(㎡)": "임대면적"})
KEY_CODE = ["자치구코드", "법정동코드", "본번", "부번", "층", "계약일", "임대면적", "보증금(만원)", "임대료(만원)"]
for c in KEY_CODE:
    raw[c] = pd.to_numeric(raw[c], errors="coerce")
raw["임대면적"] = raw["임대면적"].round(2)
raw["계약기간_개월"] = raw["계약기간"].map(term_months)
raw["갱신"] = (raw["신규갱신여부"] == "갱신").astype(float).where(raw["신규갱신여부"].notna())
seoul = raw.groupby(KEY_CODE)[["계약기간_개월", "갱신"]].median().reset_index()
d[KEY_CODE] = d[KEY_CODE].astype(float)
seoul[KEY_CODE] = seoul[KEY_CODE].astype(float)
d = d.merge(seoul, on=KEY_CODE, how="left")

# ── 2) 국토부 API(2025년 9~12월): 법정동명으로 매칭, 1)에서 빈 행만 채움 ──
api = []
for name in ["rowhouse", "officetel"]:
    r = pd.read_csv(DATA / f"rtms_{name}_2025.csv", encoding="utf-8-sig", dtype=str)
    rent = pd.to_numeric(r["monthlyRent"].str.replace(",", ""), errors="coerce")
    r = r[rent > 0]
    jibun = r["jibun"].fillna("").str.split("-", expand=True)
    api.append(pd.DataFrame({
        "자치구코드": r["gu"].astype(int),
        "법정동명": r["umdNm"].str.strip(),
        "본번": pd.to_numeric(jibun[0], errors="coerce"),
        "부번": pd.to_numeric(jibun[1], errors="coerce").fillna(0) if 1 in jibun else 0,
        "층": pd.to_numeric(r["floor"], errors="coerce"),
        "계약일": (r["dealYear"] + r["dealMonth"].str.zfill(2) + r["dealDay"].str.zfill(2)).astype(int),
        "임대면적": pd.to_numeric(r["excluUseAr"], errors="coerce").round(2),
        "보증금(만원)": pd.to_numeric(r["deposit"].str.replace(",", ""), errors="coerce"),
        "임대료(만원)": pd.to_numeric(r["monthlyRent"].str.replace(",", ""), errors="coerce"),
        "기간_api": r["contractTerm"].map(term_months),
        "갱신_api": (r["contractType"].str.strip() == "갱신").astype(float),
    }))
KEY_NAME = ["자치구코드", "법정동명", "본번", "부번", "층", "계약일", "임대면적", "보증금(만원)", "임대료(만원)"]
api = pd.concat(api).groupby(KEY_NAME)[["기간_api", "갱신_api"]].median().reset_index()
NUM = [c for c in KEY_NAME if c != "법정동명"]
api[NUM] = api[NUM].astype(float)
d = d.merge(api, on=KEY_NAME, how="left")
d["계약기간_개월"] = d["계약기간_개월"].fillna(d["기간_api"])
d["갱신"] = d["갱신"].fillna(d["갱신_api"])
d = d.drop(columns=["기간_api", "갱신_api"])
print(f"계약기간 매칭: {d['계약기간_개월'].notna().mean():.1%}")

# ── 3) 모델 변수 ──
t = d["계약기간_개월"]
dep = d["보증금(만원)"]
office = d["건물_오피스텔"]
d["연식2"] = d["연식"] ** 2
d["반지하"] = (d["층"] <= 0).astype(float)
d["1층"] = (d["층"] == 1).astype(float)
d["log역거리"] = np.log1p(d["최근접역거리_m"])
d["log보증금"] = np.log(dep.clip(lower=1))
# 보증금 구간 (기준: 300~1000만원)
d["보증금_300이하"] = (dep <= 300).astype(float)
d["보증금_1000_3000"] = ((dep > 1000) & (dep <= 3000)).astype(float)
d["보증금_3000_1억"] = ((dep > 3000) & (dep <= 10000)).astype(float)
d["보증금_1억초과"] = (dep > 10000).astype(float)
# 계약기간 구간 (기준: 12개월, 24개월)
d["기간_6이하"] = (t <= 6).astype(float)
d["기간_7_11"] = ((t > 6) & (t < 12)).astype(float)
d["기간_13_23"] = ((t > 12) & (t < 24)).astype(float)
d["기간_25이상"] = (t > 24).astype(float)
d["기간_없음"] = t.isna().astype(float)
d["기간_개월"] = t.fillna(12).clip(upper=48)
d["갱신"] = (d["갱신"] >= 0.5).astype(float)  # 매칭 안 되면 0(신규)
d["장기x저보증금"] = d["기간_25이상"] * d["보증금_300이하"]
d["오피x log보증금"] = office * d["log보증금"]
d["오피x연식"] = office * d["연식"]

d.to_pickle(DATA / "features.pkl")
print(f"저장: {len(d):,}행")
