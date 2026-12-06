"""개선한 선형회귀를 단계별로 학습하고 train 5-fold CV와 test로 평가한다.

python modification/model.py
결과: 화면 출력, modification/results/steps.csv, modification/results/areas.csv

모델: log(전환월세) OLS
- train 잔차가 3 표준편차를 넘는 거래를 빼고 다시 추정
- Duan smearing으로 만원 단위 복원
- 주변잔차: 1단계 모델의 train 건물별 평균 잔차 중, 가장 가까운 건물 30개(자기 건물 제외)의 평균
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "modification" / "data"
OUT = ROOT / "modification" / "results"
OUT.mkdir(exist_ok=True)

TARGET = "전환월세_공표(만원)"
K_NEIGHBORS = 30
TRIM_SD = 3

d = pd.read_pickle(DATA / "features.pkl")
d["ly"] = np.log(d[TARGET])

GU = [c for c in d.columns if c.startswith("구_") and c != "구_강서구"]
BASE = ["임대면적", "연식", "층", "건물_오피스텔", "최근접역거리_m", "최근접대학거리_m", "최근접업무지구거리_m"] + GU
DEPOSIT = ["보증금_300이하", "보증금_1000_3000", "보증금_3000_1억", "보증금_1억초과", "log보증금"]
TERM = ["기간_6이하", "기간_7_11", "기간_13_23", "기간_25이상", "기간_없음", "갱신"]
EXTRA = ["연식2", "반지하", "1층", "log역거리", "기간_개월", "장기x저보증금", "오피x log보증금", "오피x연식"]

STEPS = [  # (이름, 변수, 이상치 제거, 주변잔차)
    ("기존 모델", BASE, False, False),
    ("+ 보증금 구간", BASE + DEPOSIT, False, False),
    ("+ 계약기간, 신규/갱신", BASE + DEPOSIT + TERM, False, False),
    ("+ 보조 변수", BASE + DEPOSIT + TERM + EXTRA, False, False),
    ("+ 이상치 제거 후 재추정", BASE + DEPOSIT + TERM + EXTRA, True, False),
    ("+ 주변잔차 (최종)", BASE + DEPOSIT + TERM + EXTRA, True, True),
]

AREAS = {
    "외대, 경희대, 시립대": ("동대문구", ["이문동", "회기동", "휘경동", "전농동"]),
    "서울대": ("관악구", ["신림동", "봉천동"]),
    "건대": ("광진구", ["화양동", "자양동"]),
    "홍대": ("마포구", ["서교동", "동교동", "상수동", "합정동"]),
    "연대, 이대": ("서대문구", ["신촌동", "창천동", "대현동", "연희동"]),
    "고려대": ("성북구", ["안암동", "보문동"]),
}


def ols(frame, cols, trim):
    X = sm.add_constant(frame[cols].astype(float))
    fit = sm.OLS(frame["ly"], X).fit()
    if trim:
        keep = np.abs(fit.resid) < TRIM_SD * fit.resid.std()
        fit = sm.OLS(frame["ly"][keep], X[keep]).fit()
    return fit


def predict_log(fit, frame, cols):
    return fit.predict(sm.add_constant(frame[cols].astype(float), has_constant="add"))


def neighbor_residual(buildings, frame, exclude_own):
    """frame 각 거래에서 가장 가까운 건물 K개의 평균 잔차"""
    tree = BallTree(np.radians(buildings[["lat", "lon"]].to_numpy()), metric="haversine")
    k = K_NEIGHBORS + 1 if exclude_own else K_NEIGHBORS
    _, idx = tree.query(np.radians(frame[["latitude", "longitude"]].to_numpy()), k=k)
    names = buildings.index.to_numpy()
    res = buildings["res"].to_numpy()
    if not exclude_own:
        return res[idx].mean(axis=1)
    own = frame["matched_address"].to_numpy()
    out = np.empty(len(frame))
    for i, row in enumerate(idx):
        row = row[names[row] != own[i]][:K_NEIGHBORS]
        out[i] = res[row].mean()
    return out


def fit_predict(train, valid, cols, trim, use_lag):
    """train으로 학습해서 valid의 전환월세(만원)를 예측"""
    if use_lag:
        first = ols(train, cols, trim)
        resid = train["ly"] - predict_log(first, train, cols)
        buildings = (train.assign(res=resid).groupby("matched_address")
                     .agg(lat=("latitude", "mean"), lon=("longitude", "mean"), res=("res", "mean")))
        train = train.assign(주변잔차=neighbor_residual(buildings, train, exclude_own=True))
        valid = valid.assign(주변잔차=neighbor_residual(buildings, valid, exclude_own=False))
        cols = cols + ["주변잔차"]
    fit = ols(train, cols, trim)
    return np.exp(predict_log(fit, valid, cols)) * np.mean(np.exp(fit.resid)), fit


def score(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"R2": 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
            "MAE": np.abs(y - p).mean(),
            "적중20": (np.abs(y - p) / y <= 0.2).mean() * 100}


TRAIN = d[d["fold"] > 0]
TEST = d[d["fold"] == 0]
FINAL = BASE + DEPOSIT + TERM + EXTRA


if __name__ == "__main__":
    train_all = d[d["fold"] > 0]
    test = d[d["fold"] == 0]
    area = pd.Series("", index=test.index)
    for name, (gu, dongs) in AREAS.items():
        area[test["자치구명"].eq(gu) & test["법정동명"].str.startswith(tuple(dongs))] = name

    steps, areas = [], []
    for name, cols, trim, use_lag in STEPS:
        cv = [score(train_all[train_all["fold"] == k][TARGET],
                    fit_predict(train_all[train_all["fold"] != k], train_all[train_all["fold"] == k], cols, trim, use_lag)[0])
              for k in range(1, 6)]
        cv = pd.DataFrame(cv).mean()
        pred, fit = fit_predict(train_all, test, cols, trim, use_lag)
        te = score(test[TARGET], pred)
        steps.append({"단계": name, "CV_R2": cv["R2"], "CV_MAE": cv["MAE"], "CV_적중20": cv["적중20"],
                      "test_R2": te["R2"], "test_MAE": te["MAE"], "test_적중20": te["적중20"]})
        for a in AREAS:
            m = area == a
            areas.append({"단계": name, "구역": a, "건수": int(m.sum())} | score(test.loc[m, TARGET], pred[m]))
        print(f"{name:24s} CV R2 {cv['R2']:.3f}  test R2 {te['R2']:.3f}  MAE {te['MAE']:.1f}  적중 {te['적중20']:.1f}%")

    pd.DataFrame(steps).round(3).to_csv(OUT / "steps.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(areas).round(3).to_csv(OUT / "areas.csv", index=False, encoding="utf-8-sig")

    # 최종 모델 계수 (train 전체)
    coef = pd.DataFrame({"계수": fit.params, "p값": fit.pvalues}).drop(index=GU)
    coef["효과(%)"] = (np.exp(coef["계수"]) - 1) * 100
    coef.round(4).to_csv(OUT / "final_coefficients.csv", encoding="utf-8-sig")
    print(coef.round(3).to_string())
