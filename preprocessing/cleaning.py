"""WBS 2.1. 기존 EDA 필터와 Notion 2.1의 240배 기준을 재현한다."""

import numpy as np
import pandas as pd

from .common import require_columns

COLUMNS = [
    "자치구코드", "자치구명", "법정동코드", "법정동명", "본번", "부번",
    "층", "건축년도", "건물용도", "계약일", "전월세구분", "임대면적", "보증금(만원)", "임대료(만원)",
]
NUMERIC = ["자치구코드", "법정동코드", "본번", "부번", "층", "건축년도", "임대면적", "보증금(만원)", "임대료(만원)"]
INTEGER = ["자치구코드", "법정동코드", "본번", "부번", "층", "건축년도"]


def normalize_columns(frame):
    data = frame.copy()
    data.columns = data.columns.str.strip()
    data = data.rename(columns={"전월세 구분": "전월세구분", "임대면적(㎡)": "임대면적"})
    if data.columns.duplicated().any():
        raise ValueError("열 이름 정규화 후 중복 열이 있습니다.")
    require_columns(data, COLUMNS)
    # upstream의 source_row를 재사용하면 재실행/지오코딩 조인 시 행 식별자가 유지된다.
    selected = (["source_row"] if "source_row" in data else []) + COLUMNS
    data = data[selected].copy().reset_index(drop=True)
    if "source_row" not in data:
        data.insert(0, "source_row", np.arange(2, len(data) + 2))
    if data["source_row"].isna().any() or data["source_row"].duplicated().any():
        raise ValueError("source_row는 결측/중복 없는 원본 CSV 행 번호여야 합니다.")
    for col in data.select_dtypes(include=["object", "string"]):
        data[col] = data[col].astype("string").str.strip().replace("", pd.NA)
    for col in NUMERIC:
        text = data[col].astype("string").str.replace(",", "", regex=False)
        data[col] = pd.to_numeric(text, errors="coerce").replace([np.inf, -np.inf], np.nan)
    date_text = data["계약일"].astype("string").str.replace(r"\.0$", "", regex=True)
    dates = pd.to_datetime(date_text, format="%Y%m%d", errors="coerce")
    iso_dates = pd.to_datetime(date_text, format="%Y-%m-%d", errors="coerce")
    data["계약일"] = dates.fillna(iso_dates)
    return data


RENT = "임대료(만원)"
RENT_CORRECTION_COLUMNS = ["source_row", "original_rent", "corrected_rent", "comparison_source_rows", "review_reason", "reviewed_at"]


def apply_rent_corrections(data, corrections):
    """검토한 임대료 표기 오류만 source_row로 찾아 바꾼다.

    현재 값이 original_rent이면 corrected_rent로 바꾸고, 이미 corrected_rent이면 그대로 둔다.
    둘 다 아니면 원본이 바뀐 것이므로 멈춘다.
    """
    require_columns(corrections, RENT_CORRECTION_COLUMNS)
    if corrections["source_row"].duplicated().any():
        raise ValueError("임대료 보정표에 중복 source_row가 있습니다.")
    data = data.copy()
    data[RENT] = data[RENT].astype("float64")
    position = pd.Series(data.index, index=data["source_row"])
    for row in corrections.itertuples(index=False):
        if row.source_row not in position.index:
            raise ValueError(f"임대료 보정 대상 source_row {row.source_row}가 입력에 없습니다.")
        at = position[row.source_row]
        current = data.at[at, RENT]
        if np.isclose(current, row.original_rent):
            data.at[at, RENT] = float(row.corrected_rent)
        elif not np.isclose(current, row.corrected_rent):
            raise ValueError(f"source_row {row.source_row}의 임대료 {current}가 보정표의 원값 {row.original_rent}와 다릅니다.")
    return data


def clean_transactions(frame, rent_corrections=None):
    data = normalize_columns(frame)
    if rent_corrections is not None:
        data = apply_rent_corrections(data, rent_corrections)
    stages, rejected = [], []

    def keep(mask, reason):
        nonlocal data
        mask = mask.fillna(False)
        removed = data.loc[~mask].copy()
        removed["exclusion_reason"] = reason
        rejected.append(removed)
        stages.append({"stage": reason, "before": len(data), "removed": len(removed), "after": int(mask.sum())})
        data = data.loc[mask].copy()

    # 먼저 EDA의 연구대상 필터를 그대로 적용. 이미 필터된 입력에도 같은 결과다.
    keep(data["전월세구분"].eq("월세"), "월세만 선택")
    keep(data["임대면적"].between(13.22, 33.06), "면적 13.22~33.06㎡")
    keep(data["계약일"].between("2025-09-01", "2026-08-31"), "계약일 2025-09~2026-08")
    keep(data["건물용도"].isin(["연립다세대", "오피스텔"]), "연립다세대, 오피스텔")
    keep(data[COLUMNS].notna().all(axis=1), "필수 변수 결측 제외(건축년도 포함)")
    valid = (
        data["보증금(만원)"].ge(0) & data["임대료(만원)"].gt(0)
        & data["본번"].gt(0) & data["부번"].ge(0)
        & data["건축년도"].gt(0) & data["건축년도"].le(data["계약일"].dt.year)
        & data[INTEGER].mod(1).eq(0).all(axis=1)
        & data["자치구코드"].between(11000, 11999)
        & data["법정동코드"].between(10000, 99999)
    )
    keep(valid, "논리 오류 제외(음수 금액, 월세 0, 지번, 건축년도 등)")
    # Notion 2.1에서 팀이 정한 기준. 동일 단위(만원)로 비교하며 경계값은 포함.
    keep(data["보증금(만원)"].le(240 * data["임대료(만원)"]), "보증금 ≤ 월세 × 240")
    for col in INTEGER:
        data[col] = data[col].astype("int64")
    data["계약일"] = data["계약일"].dt.strftime("%Y%m%d").astype("int64")

    # IQR은 검토용이다. 전체 자료에서 구한 분위수로 학습/평가 자료를 잘라내지 않는다.
    review = data[["source_row"]].copy()
    statistics = []
    for col in ["임대면적", "보증금(만원)", "임대료(만원)"]:
        q1, q3 = data[col].quantile([0.25, 0.75])
        lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        flag = data[col].lt(lower) | data[col].gt(upper)
        review[f"{col}_IQR검토"] = flag
        statistics.append({"column": col, "q1": q1, "q3": q3, "lower": lower, "upper": upper, "flagged": int(flag.sum())})
    review["동일14개변수중복_검토"] = data.duplicated(COLUMNS, keep=False)
    flagged = review.drop(columns="source_row").any(axis=1)
    review = data.merge(review.loc[flagged], on="source_row", how="inner", validate="one_to_one")
    nonempty = [rows for rows in rejected if not rows.empty]
    excluded = pd.concat(nonempty, ignore_index=True) if nonempty else rejected[0]
    return data.reset_index(drop=True), excluded, pd.DataFrame(stages), review, pd.DataFrame(statistics)
