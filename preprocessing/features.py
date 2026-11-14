#features

from pathlib import Path
import pandas as pd
from haversine import haversine, Unit
import numpy as np
from sklearn.neighbors import BallTree


#extract data

def make_features(data_dir, include_month =False):
    geo = pd.read_csv(data_dir / "clean_geocoded.csv", encoding ="utf-8-sig")
    facilities = pd.read_csv(data_dir / "facilities.csv")
    date = pd.to_datetime(geo['계약일'].astype(str), format= "%Y%m%d")
    geo["연식"] = date.dt.year - geo["건축년도"]
    geo["건물_오피스텔"] = geo["건물용도"].eq("오피스텔").astype("int8")

    districts = pd.get_dummies(geo["자치구명"], prefix="구", dtype="int8")
    geo = geo.join(districts.drop(columns="구_강남구", errors="ignore"))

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

    geo.to_csv(data_dir / "features.csv", index=False, encoding = "utf-8-sig")


if __name__ == "__main__":
    make_features(Path(__file__).resolve().parent, include_month=False)
