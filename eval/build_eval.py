"""대학가 6개 구역의 test 예측값과 지표를 만든다.

python eval/build_eval.py
결과: eval/area_predictions.csv  구역별 test 거래의 정답, 모델 예측, 평균 실거래가
지표(전체 test와 구역별 R², MAE, ±20% 적중 비율)는 화면에만 출력한다. eval/metrics.csv는 쓰지 않는다
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval"

TARGET = "전환월세_공표(만원)"
BASE_DEPOSIT = 1000  # 월세 환산 기준 보증금(만원)
BUILDING = ["임대면적", "연식", "층", "건물_오피스텔"]
DISTANCE = ["최근접역거리_m", "최근접대학거리_m", "최근접업무지구거리_m"]
BASE_GU = "강서구"  # 선형회귀 기준범주 (modeling/ols/ols.ipynb)

# 구역: (자치구, 법정동 접두어). 안암동1~5가, 보문동1~7가는 접두어로 묶인다
AREAS = {
    "외대, 경희대, 시립대": ("동대문구", ["이문동", "회기동", "휘경동", "전농동"]),
    "서울대": ("관악구", ["신림동", "봉천동"]),
    "건대": ("광진구", ["화양동", "자양동"]),
    "홍대": ("마포구", ["서교동", "동교동", "상수동", "합정동"]),
    "연대, 이대": ("서대문구", ["신촌동", "창천동", "대현동", "연희동"]),
    "고려대": ("성북구", ["안암동", "보문동"]),
}


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


train = pd.concat([read(ROOT / f"data/dataset/train/fold{k}.csv") for k in range(1, 6)], ignore_index=True)
test = read(ROOT / "data/dataset/test/test.csv")
DISTRICTS = [c for c in train.columns if c.startswith("구_")]
FEATURES = BUILDING + DISTANCE + DISTRICTS  # KNN, 결정트리, 신경망 32개
OLS_COLS = BUILDING + DISTANCE + [c for c in DISTRICTS if c != f"구_{BASE_GU}"]


# ── 모델: 각 노트북에서 선택된 설정으로 train 전체(55,375건) 학습 ──
def predict_ols():
    """log(전환월세) OLS 모델 3, Duan smearing으로 만원 단위 복원"""
    fit = sm.OLS(np.log(train[TARGET]), sm.add_constant(train[OLS_COLS].astype(float))).fit()
    log_pred = fit.predict(sm.add_constant(test[OLS_COLS].astype(float), has_constant="add"))
    return np.exp(log_pred) * np.mean(np.exp(fit.resid))


def predict_mlp():
    """modeling/MLP_Regression.ipynb: 은닉층 (64,), alpha=0.1"""
    model = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64,), alpha=0.1, activation="relu", solver="adam",
                     early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
                     max_iter=200, random_state=42),
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        model.fit(train[FEATURES], train[TARGET])
    return model.predict(test[FEATURES])


def predict_knn():
    """modeling/KNN_Regression.ipynb: K=75, 표준화"""
    model = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=75))
    return model.fit(train[FEATURES], train[TARGET]).predict(test[FEATURES])


def predict_tree():
    """modeling/DecisionTree_Regression.ipynb: max_depth=6, min_samples_leaf=20"""
    model = DecisionTreeRegressor(max_depth=6, min_samples_leaf=20, random_state=42)
    return model.fit(train[FEATURES], train[TARGET]).predict(test[FEATURES])


# ── 기준선: train 실거래의 단순 평균 ──
def group_mean(values, keys, fallback_keys):
    """같은 (자치구, 법정동, 건물용도) train 평균. 그 동에 train 거래가 없으면 (자치구, 건물용도) 평균"""
    frame = train.assign(_v=values)
    fine = test[keys].merge(frame.groupby(keys)["_v"].mean().rename("v").reset_index(), on=keys, how="left")["v"]
    coarse = test[fallback_keys].merge(frame.groupby(fallback_keys)["_v"].mean().rename("v").reset_index(), on=fallback_keys, how="left")["v"]
    return fine.fillna(coarse).to_numpy()


KEYS = ["자치구명", "법정동명", "건물용도"]
FALLBACK = ["자치구명", "건물용도"]

pred = pd.DataFrame({
    "선형회귀": predict_ols(),
    "신경망": predict_mlp(),
    "KNN": predict_knn(),
    "결정트리": predict_tree(),
    "평균실거래가": group_mean(train[TARGET], KEYS, FALLBACK),
    "면적고려평균실거래가": group_mean(train[TARGET] / train["임대면적"], KEYS, FALLBACK) * test["임대면적"].to_numpy(),
})  # 면적고려 = ㎡당 평균 전환월세 × 임대면적

# 전환율: 계약월, 건물용도별 한국부동산원 공표값 (전환월세 계산에 쓴 값과 동일)
rates = read(ROOT / "data/sources/reb_monthly_conversion_rates.csv").set_index(["계약월", "건물용도"])["공표전월세전환율_pct"]
month = pd.to_datetime(test["계약일"].astype(str), format="%Y%m%d").dt.strftime("%Y-%m")
rate = rates.reindex(pd.MultiIndex.from_arrays([month, test["건물용도"]])).to_numpy()


def to_rent(converted):
    """전환월세를 보증금 1000만원일 때 월세로 바꾼다"""
    return converted - BASE_DEPOSIT * rate / 1200


area = pd.Series(pd.NA, index=test.index, dtype="object")
for name, (gu, dongs) in AREAS.items():
    area[test["자치구명"].eq(gu) & test["법정동명"].str.startswith(tuple(dongs))] = name

# ── 1) 구역별 예측 파일 ──
rows = pd.DataFrame({
    "source_row": test["source_row"],
    "주소": test["address"],
    "지역구분": area,
    "건물용도": test["건물용도"],
    "임대면적": test["임대면적"],
    "층": test["층"],
    "연식": test["연식"],
    "계약일": test["계약일"],
    "실제_보증금": test["보증금(만원)"],
    "실제_월세": test["임대료(만원)"],
    "전환율_pct": rate,
    "정답_전환월세": test[TARGET],
    "정답_월세": to_rent(test[TARGET]),
})
for model in ["선형회귀", "신경망", "KNN", "결정트리", "평균실거래가", "면적고려평균실거래가"]:
    rows[f"{model}_전환월세"] = pred[model]
    rows[f"{model}_월세"] = to_rent(pred[model])

order = {name: i for i, name in enumerate(AREAS)}
rows = rows[rows["지역구분"].notna()].sort_values(["지역구분", "주소"], key=lambda s: s.map(order) if s.name == "지역구분" else s)
rows.round(2).to_csv(OUT / "area_predictions.csv", index=False, encoding="utf-8-sig")


# ── 2) 지표 파일: 전환월세(만원) 기준 ──
def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"R2": r2, "MAE": np.abs(y - p).mean(), "적중20": (np.abs(y - p) / y <= 0.2).mean() * 100}


COMPARE = ["평균실거래가", "면적고려평균실거래가", "선형회귀", "신경망"]
scopes = {"전체 test": pd.Series(True, index=test.index)} | {name: area.eq(name) for name in AREAS}
table = []
for scope, mask in scopes.items():
    row = {"구역": scope, "건수": int(mask.sum())}
    for model in COMPARE:
        m = metrics(test.loc[mask, TARGET], pred.loc[mask, model])
        row |= {f"{model}_R2": m["R2"], f"{model}_MAE": m["MAE"], f"{model}_±20%적중(%)": m["적중20"]}
    table.append(row)
table = pd.DataFrame(table)

print(rows["지역구분"].value_counts().reindex(list(AREAS)).to_string())
print(table.round(3).to_string(index=False))
