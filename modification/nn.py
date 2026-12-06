"""개선 변수로 신경망(MLP)을 학습하고 선형회귀와 같은 방식으로 평가한다.

python modification/nn.py
결과: 화면 출력, modification/results/nn_grid.csv, modification/results/nn.csv

- 입력: 최종 선형회귀 변수 + 구_강서구 + 주변잔차 (주변잔차는 선형회귀 1단계 잔차로 만든다)
- 출력: log(전환월세). 만원 단위는 선형회귀처럼 smearing으로 복원
- 입력은 train 평균, 표준편차로 표준화
- 은닉층 크기와 L2 규제(alpha)는 train 5-fold CV로 고른다
- 시드만 다르게 한 신경망 여러 개의 log 예측을 평균한다
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from model import FINAL, OUT, TARGET, TEST, TRAIN, fit_predict, neighbor_residual, ols, predict_log, score

warnings.filterwarnings("ignore", category=ConvergenceWarning)

COLS = FINAL + ["구_강서구", "주변잔차"]
GRID = [((64,), 0.1), ((64,), 1.0), ((64,), 3.0),
        ((64, 32), 0.1), ((64, 32), 1.0), ((64, 32), 3.0),
        ((128, 64), 0.1), ((128, 64), 1.0), ((128, 64), 3.0)]
# GRID에서는 은닉층 (64, 32)가 가장 좋았다. alpha 0.1과 1.0은 시드에 따라 순위가 바뀌어서(차이 0.01 이내)
# 규제가 더 강한 1.0을 쓴다
HIDDEN, ALPHA = (64, 32), 1.0
SEEDS = 5


def add_lag(train, valid):
    """선형회귀 1단계 잔차로 주변잔차를 만들어 train, valid에 붙인다. 건물별 평균 잔차도 돌려준다"""
    first = ols(train, FINAL, trim=True)
    resid = train["ly"] - predict_log(first, train, FINAL)
    buildings = (train.assign(res=resid).groupby("matched_address")
                 .agg(lat=("latitude", "mean"), lon=("longitude", "mean"), res=("res", "mean")))
    return (train.assign(주변잔차=neighbor_residual(buildings, train, exclude_own=True)),
            valid.assign(주변잔차=neighbor_residual(buildings, valid, exclude_own=False)),
            buildings)


def fit_nn(train, hidden=HIDDEN, alpha=ALPHA, seeds=SEEDS):
    scaler = StandardScaler().fit(train[COLS].astype(float))
    X = scaler.transform(train[COLS].astype(float))
    nets = [MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, early_stopping=True, validation_fraction=0.1,
                         n_iter_no_change=10, max_iter=300, random_state=s).fit(X, train["ly"])
            for s in range(seeds)]
    log_train = np.mean([n.predict(X) for n in nets], axis=0)
    smearing = float(np.mean(np.exp(train["ly"] - log_train)))
    return scaler, nets, smearing


def nn_log(fitted, frame):
    scaler, nets, _ = fitted
    X = scaler.transform(frame[COLS].astype(float))
    return np.mean([n.predict(X) for n in nets], axis=0)


def nn_predict(fitted, frame):
    return np.exp(nn_log(fitted, frame)) * fitted[2]


if __name__ == "__main__":
    folds = [add_lag(TRAIN[TRAIN["fold"] != k], TRAIN[TRAIN["fold"] == k])[:2] for k in range(1, 6)]

    grid = []
    for hidden, alpha in GRID:
        cv = pd.DataFrame([score(va[TARGET], nn_predict(fit_nn(tr, hidden, alpha, seeds=1), va))
                           for tr, va in folds]).mean()
        grid.append({"은닉층": str(hidden), "alpha": alpha} | cv.to_dict())
        print(hidden, alpha, cv.round(3).to_dict(), flush=True)
    pd.DataFrame(grid).round(3).to_csv(OUT / "nn_grid.csv", index=False, encoding="utf-8-sig")

    rows = []
    cv = pd.DataFrame([score(va[TARGET], fit_predict(tr, va, FINAL, trim=True, use_lag=True)[0])
                       for tr, va in ((TRAIN[TRAIN["fold"] != k], TRAIN[TRAIN["fold"] == k]) for k in range(1, 6))]).mean()
    te = score(TEST[TARGET], fit_predict(TRAIN, TEST, FINAL, trim=True, use_lag=True)[0])
    rows.append({"모델": "선형회귀 (최종)"} | {f"CV_{k}": v for k, v in cv.items()} | {f"test_{k}": v for k, v in te.items()})

    cv = pd.DataFrame([score(va[TARGET], nn_predict(fit_nn(tr), va)) for tr, va in folds]).mean()
    train_lag, test_lag, _ = add_lag(TRAIN, TEST)
    te = score(TEST[TARGET], nn_predict(fit_nn(train_lag), test_lag))
    rows.append({"모델": f"신경망 {HIDDEN}, alpha {ALPHA}, {SEEDS}개 평균"}
                | {f"CV_{k}": v for k, v in cv.items()} | {f"test_{k}": v for k, v in te.items()})

    result = pd.DataFrame(rows).round(3)
    result.to_csv(OUT / "nn.csv", index=False, encoding="utf-8-sig")
    print(result.to_string(index=False))
