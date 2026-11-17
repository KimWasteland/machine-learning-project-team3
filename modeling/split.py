"""WBS 3.1 분할·검증 설계.

python -m modeling.split build   # features.csv → data/dataset/train/fold1~5.csv, data/dataset/test/test.csv
python -m modeling.split apply --input <새 features>  # 기존 배정표로 같은 분할 재생성

- 층화: 자치구명 × 건물용도
- 그룹: matched_address (같은 지번의 거래는 한 조각으로만 이동)
- 1단계: StratifiedGroupKFold(5)의 첫 분할만 사용해 test 20%를 고정
- 2단계: 나머지 80% 안에서 같은 기준으로 5-fold

split_index.csv(source_row, split, fold)가 분할의 기준이다. 열만 바뀐 새 features에는
apply로 같은 배정을 붙인다. 행이 바뀌면 배정이 맞지 않으므로 build로 다시 분할한다.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from preprocessing.common import fingerprint, read_csv, require_columns, save_csv, save_json

ROW_ID = "source_row"
GROUP = "matched_address"
STRATA = ("자치구명", "건물용도")
TARGET = "전환월세_공표(만원)"
SEED = 42
N_SPLITS = 5

CHECK_NUMERIC = (
    TARGET,
    "임대면적",
    "연식",
    "층",
    "최근접역거리_m",
    "최근접대학거리_m",
    "최근접업무지구거리_m",
)


def strata_labels(frame):
    return frame[list(STRATA)].astype(str).agg("_".join, axis=1)


def assign_splits(frame, seed=SEED, n_splits=N_SPLITS):
    """행마다 split(train/test)과 fold(1..n, test는 결측)를 배정한다."""
    require_columns(frame, [ROW_ID, GROUP, *STRATA])
    if frame[ROW_ID].duplicated().any():
        raise ValueError(f"{ROW_ID} 중복")
    if frame[GROUP].isna().any():
        raise ValueError(f"{GROUP} 결측")

    frame = frame.reset_index(drop=True)
    labels = strata_labels(frame)
    groups = frame[GROUP]

    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, test_idx = next(outer.split(frame, labels, groups))

    fold = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    inner = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for number, (_, val) in enumerate(
        inner.split(train_idx, labels.iloc[train_idx], groups.iloc[train_idx]), start=1
    ):
        fold.iloc[train_idx[val]] = number

    split = pd.Series("train", index=frame.index)
    split.iloc[test_idx] = "test"
    index = pd.DataFrame({ROW_ID: frame[ROW_ID], "split": split, "fold": fold})
    return index.sort_values(ROW_ID, ignore_index=True)


def check_groups_disjoint(frame, index):
    """조각(test, fold1..n) 사이에 같은 그룹이 없으면 빈 목록을 돌려준다."""
    merged = frame[[ROW_ID, GROUP]].merge(index, on=ROW_ID, validate="one_to_one")
    part = merged["split"].where(merged["split"] == "test", "fold" + merged["fold"].astype(str))
    spread = merged.assign(part=part).groupby(GROUP)["part"].nunique()
    return spread[spread > 1].index.tolist()


def attach_index(frame, index):
    """새 features에 기존 배정을 붙인다. source_row 집합이 정확히 같아야 한다."""
    require_columns(frame, [ROW_ID])
    rows, assigned = set(frame[ROW_ID]), set(index[ROW_ID])
    if rows != assigned or len(frame) != len(index):
        missing, extra = len(assigned - rows), len(rows - assigned)
        raise ValueError(
            f"행 구성이 분할 배정과 다르다(배정에만 {missing}행, 입력에만 {extra}행). "
            "열만 바뀐 경우에만 apply를 쓰고, 행이 바뀌었으면 build로 다시 분할한다."
        )
    return frame.merge(index, on=ROW_ID, validate="one_to_one")


def parts(frame, index):
    """{'test': DataFrame, 'fold1': ...} 원래 열 순서, source_row 순."""
    merged = attach_index(frame, index)
    columns = list(frame.columns)
    out = {"test": merged.loc[merged["split"] == "test", columns]}
    for number in sorted(index["fold"].dropna().unique()):
        out[f"fold{number}"] = merged.loc[merged["fold"] == number, columns]
    return {name: part.sort_values(ROW_ID, ignore_index=True) for name, part in out.items()}


def cv_folds(train, index):
    """train 80% DataFrame에 대해 sklearn cv= 로 넘길 (학습 위치, 검증 위치) 목록."""
    fold = train[[ROW_ID]].merge(index, on=ROW_ID, how="left", validate="one_to_one")["fold"]
    if fold.isna().any():
        raise ValueError("test 행이나 배정이 없는 행이 train에 섞여 있다")
    fold = fold.to_numpy()
    return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in sorted(set(fold))]


def _smd(part, rest):
    """표준화 평균차. |SMD| < 0.1이면 균형으로 본다."""
    pooled = np.sqrt((part.var() + rest.var()) / 2)
    return 0.0 if pooled == 0 else float((part.mean() - rest.mean()) / pooled)


def balance_report(frame, index):
    """조각별 분할 타당성 점검표와 자치구별 비율표."""
    merged = attach_index(frame, index)
    merged["part"] = merged["split"].where(merged["split"] == "test", "fold" + merged["fold"].astype(str))
    merged["계약월"] = merged["계약일"].astype(str).str[:6] if "계약일" in merged else "NA"
    total = len(merged)
    base = {col: merged[col].value_counts(normalize=True) for col in (*STRATA, "계약월")}
    office = (merged["건물용도"] == "오피스텔").mean()

    rows = []
    for name in ["전체", "train", "test"] + [f"fold{k}" for k in range(1, N_SPLITS + 1)]:
        if name == "전체":
            mask = pd.Series(True, index=merged.index)
        elif name == "train":
            mask = merged["split"] == "train"
        else:
            mask = merged["part"] == name
        sub, rest = merged[mask], merged[~mask]
        row = {
            "조각": name,
            "행수": len(sub),
            "전체대비비율": round(len(sub) / total, 4),
            "건물수": sub[GROUP].nunique(),
            "오피스텔비율": round((sub["건물용도"] == "오피스텔").mean(), 4),
            "오피스텔비율차_%p": round(((sub["건물용도"] == "오피스텔").mean() - office) * 100, 2),
        }
        for col in ("자치구명", "계약월"):
            share = sub[col].value_counts(normalize=True).reindex(base[col].index, fill_value=0)
            row[f"{col}비율_최대차_%p"] = round(float((share - base[col]).abs().max() * 100), 2)
        row["자치구_누락수"] = int((sub["자치구명"].value_counts().reindex(base["자치구명"].index, fill_value=0) == 0).sum())
        for col in CHECK_NUMERIC:
            if col not in sub:
                continue
            row[f"{col}_평균"] = round(sub[col].mean(), 2)
            row[f"{col}_중앙값"] = round(sub[col].median(), 2)
            row[f"{col}_SMD"] = round(_smd(sub[col], rest[col]), 4) if len(rest) else 0.0
        q = sub[TARGET].quantile([0.1, 0.9]) if TARGET in sub else None
        if q is not None:
            row[f"{TARGET}_P10"], row[f"{TARGET}_P90"] = round(q.iloc[0], 2), round(q.iloc[1], 2)
        rows.append(row)
    summary = pd.DataFrame(rows)

    order = ["test"] + [f"fold{k}" for k in range(1, N_SPLITS + 1)]
    district = (
        pd.crosstab(merged["자치구명"], merged["part"], normalize="columns")[order].mul(100).round(2)
    )
    district.insert(0, "전체", (base["자치구명"] * 100).round(2))
    district = district.sort_values("전체", ascending=False).reset_index()
    return summary, district


def piece_path(output_dir, name):
    """학습용 fold는 train/, 최종 평가용은 test/ 아래에 둔다."""
    return Path(output_dir) / ("test" if name == "test" else "train") / f"{name}.csv"


def build(input_path, output_dir, seed=SEED, n_splits=N_SPLITS):
    frame = read_csv(input_path)
    index = assign_splits(frame, seed=seed, n_splits=n_splits)
    overlap = check_groups_disjoint(frame, index)
    if overlap:
        raise AssertionError(f"조각 사이에 겹친 그룹 {len(overlap)}개: {overlap[:5]}")

    output_dir = Path(output_dir)
    save_csv(index, output_dir / "split_index.csv")
    pieces = parts(frame, index)
    for name, part in pieces.items():
        save_csv(part, piece_path(output_dir, name))
    summary, district = balance_report(frame, index)
    save_json(
        {
            "input": Path(input_path).as_posix(),
            "input_sha256": fingerprint(input_path),
            "input_rows": len(frame),
            "seed": seed,
            "n_splits": n_splits,
            "method": "StratifiedGroupKFold: 첫 분할을 test로 고정, 나머지에서 같은 기준으로 5-fold",
            "strata": list(STRATA),
            "group": GROUP,
            "rows": {name: len(part) for name, part in pieces.items()},
            "groups": {name: int(part[GROUP].nunique()) for name, part in pieces.items()},
            "overlapping_groups": len(overlap),
        },
        output_dir / "split_summary.json",
    )
    return index, summary, district


def apply(input_path, index_path, output_dir):
    frame, index = read_csv(input_path), read_csv(index_path)
    index["fold"] = index["fold"].astype("Int64")
    for name, part in parts(frame, index).items():
        save_csv(part, piece_path(output_dir, name))


def print_report(summary, district):
    """분할 타당성 점검표를 화면에 출력한다. docs/split.md의 표는 이 출력으로 갱신한다."""
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print("[크기·층화]")
        print(summary[["조각", "행수", "전체대비비율", "건물수", "자치구명비율_최대차_%p",
                       "오피스텔비율차_%p", "계약월비율_최대차_%p", "자치구_누락수"]].to_string(index=False))
        smd = ["조각"] + [c for c in summary.columns if c.endswith("_SMD")]
        print("\n[SMD: |값| < 0.1이면 균형]")
        print(summary[smd].to_string(index=False))
        target = ["조각"] + [c for c in summary.columns if c.startswith(TARGET)]
        print("\n[전환월세 분포]")
        print(summary[target].to_string(index=False))
        print("\n[자치구 비율(%)]")
        print(district.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="WBS 3.1 분할·검증 설계")
    commands = parser.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build", help="features.csv를 test 20%% + 5-fold로 분할")
    b.add_argument("--input", default="data/processed/features.csv")
    b.add_argument("--output-dir", default="data/dataset")
    b.add_argument("--seed", type=int, default=SEED)
    a = commands.add_parser("apply", help="기존 split_index.csv로 새 features를 같은 분할로 저장")
    a.add_argument("--input", required=True)
    a.add_argument("--index", default="data/dataset/split_index.csv")
    a.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    if args.command == "build":
        _, summary, district = build(args.input, args.output_dir, seed=args.seed)
        print_report(summary, district)
    else:
        apply(args.input, args.index, args.output_dir)
        print(f"{args.output_dir}에 test/fold CSV를 저장했다")


if __name__ == "__main__":
    main()
