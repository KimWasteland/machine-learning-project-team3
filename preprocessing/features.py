"""Generate distance and derived features from WBS 2.1–2.3 outputs."""

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.neighbors import BallTree


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "결과물" / "preprocessing"
FEATURES_FILENAME = "features.csv"
REB_RATES_PATH = REPO_ROOT / "data" / "sources" / "reb_monthly_conversion_rates.csv"


def make_features(data_dir=None, include_month=False, *, output_dir=None):
    if output_dir is None:
        output_dir = DEFAULT_OUTPUT_DIR if data_dir is None else data_dir
    if data_dir is None:
        data_dir = DEFAULT_DATA_DIR

    geo = pd.read_csv(data_dir / "clean_geocoded.csv", encoding="utf-8-sig", low_memory=False)
    facilities = pd.read_csv(data_dir / "facilities.csv")
    date = pd.to_datetime(geo['계약일'].astype(str), format= "%Y%m%d")
    reb_rates = pd.read_csv(REB_RATES_PATH).set_index(
        ["계약월", "건물용도"], verify_integrity=True
    )["공표전월세전환율_pct"]
    rate_keys = pd.MultiIndex.from_arrays([date.dt.strftime("%Y-%m"), geo["건물용도"]])
    published_rates = reb_rates.reindex(rate_keys).to_numpy()
    geo["전환월세_공표(만원)"] = (
        geo["임대료(만원)"] + geo["보증금(만원)"] * published_rates / 1200
    )
    geo["연식"] = date.dt.year - geo["건축년도"]
    geo["건물_오피스텔"] = geo["건물용도"].eq("오피스텔").astype("int8")

    districts = pd.get_dummies(geo["자치구명"], prefix="구", dtype="int8")
    geo = geo.join(districts)

    if include_month:
        month = pd.get_dummies(date.dt.month, prefix="월", dtype="int8")
        geo = geo.join(month.drop(columns="월_1", errors="ignore"))

    coordinate = ["latitude", "longitude"]
    valid = geo["status"].eq("ok") & geo[coordinate].notna().all(axis=1)
    home_rad = np.radians(geo.loc[valid, coordinate].to_numpy())
    distance_columns = {
        "subway": "최근접역거리_m", "university": "최근접대학거리_m", "business": "최근접업무지구거리_m"
    }
    geo[list(distance_columns.values())] = np.nan
    if valid.any():
        for kind, column in distance_columns.items():
            point = facilities.loc[facilities["facility_type"].eq(kind), coordinate]
            tree = BallTree(np.radians(point.to_numpy()), metric = "haversine")
            angles, _ = tree.query(home_rad, k =1)
            geo.loc[valid,column] = angles[:,0] * 6_371_000

    output_dir.mkdir(parents=True, exist_ok=True)
    geo.to_csv(output_dir / FEATURES_FILENAME, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    make_features()
