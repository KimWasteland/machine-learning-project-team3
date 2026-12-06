"""최종 선형회귀가 같은 데이터에서 가장 좋은 모델인지 다른 모델과 비교한다.

python modification/compare.py
결과: 화면 출력, modification/results/compare.csv

모든 모델은 같은 train으로 학습하고 같은 test(처음 보는 건물)로 평가한다.
- 기존 변수: 팀 노트북의 32개 변수
- 개선 변수: modification/model.py 최종 모델의 변수 + 주변잔차
신경망, KNN, 결정트리는 팀 노트북 설정 그대로 쓰고,
랜덤포레스트와 그래디언트 부스팅은 이번에 추가한 비교 대상이다.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from model import (BASE, FINAL, OUT, TARGET, TEST, TRAIN, fit_predict, neighbor_residual, ols,
                   predict_log, score)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

OLD = BASE + ["구_강서구"]  # 팀 노트북 32개 변수 (선형회귀만 강서구를 기준범주로 뺌)


def add_lag(train, test, cols):
    """선형회귀 1단계 잔차로 주변잔차를 만들어 train, test에 붙인다"""
    first = ols(train, cols, trim=True)
    resid = train["ly"] - predict_log(first, train, cols)
    buildings = (train.assign(res=resid).groupby("matched_address")
                 .agg(lat=("latitude", "mean"), lon=("longitude", "mean"), res=("res", "mean")))
    return (train.assign(주변잔차=neighbor_residual(buildings, train, exclude_own=True)),
            test.assign(주변잔차=neighbor_residual(buildings, test, exclude_own=False)))


def sklearn_models():
    return {
        "신경망 (팀 설정)": make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64,), alpha=0.1, early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=10, max_iter=200, random_state=42)),
        "KNN (K=75)": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=75)),
        "결정트리 (깊이 6)": DecisionTreeRegressor(max_depth=6, min_samples_leaf=20, random_state=42),
        "랜덤포레스트": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5,
                                         n_jobs=-1, random_state=42),
        "그래디언트 부스팅": HistGradientBoostingRegressor(max_iter=1000, learning_rate=0.05,
                                                   early_stopping=True, random_state=42),
    }


def run_sklearn(model, train, test, cols, log_target):
    y = np.log(train[TARGET]) if log_target else train[TARGET]
    model.fit(train[cols].astype(float), y)
    p = model.predict(test[cols].astype(float))
    if log_target:  # smearing은 train 예측 잔차로
        resid = y - model.predict(train[cols].astype(float))
        p = np.exp(p) * np.mean(np.exp(resid))
    return p


rows = []
train_lag, test_lag = add_lag(TRAIN, TEST, FINAL)
NEW = FINAL + ["주변잔차"]
for feats, cols, tr, te in [("기존 변수", OLD, TRAIN, TEST), ("개선 변수", NEW, train_lag, test_lag)]:
    if feats == "기존 변수":
        p, _ = fit_predict(TRAIN, TEST, BASE, trim=False, use_lag=False)
    else:
        p, _ = fit_predict(TRAIN, TEST, FINAL, trim=True, use_lag=True)
    rows.append({"변수": feats, "모델": "선형회귀"} | score(TEST[TARGET], p))
    print(feats, "선형회귀", {k: round(v, 3) for k, v in rows[-1].items() if k not in ("변수", "모델")}, flush=True)
    for name, model in sklearn_models().items():
        log_target = name in ("랜덤포레스트", "그래디언트 부스팅")
        p = run_sklearn(model, tr, te, cols, log_target)
        rows.append({"변수": feats, "모델": name} | score(TEST[TARGET], p))
        print(feats, name, {k: round(v, 3) for k, v in rows[-1].items() if k not in ("변수", "모델")}, flush=True)

pd.DataFrame(rows).round(3).to_csv(OUT / "compare.csv", index=False, encoding="utf-8-sig")
