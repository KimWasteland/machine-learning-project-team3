"""WBS 2.3. 공식 XLSX에서 시설 좌표 테이블과 검토 목록을 만든다."""

import pandas as pd

from .common import require_columns

STATION_SOURCE = "https://data.kric.go.kr/rips/M_01_01/detail.do?id=32"
UNIVERSITY_SOURCE = "https://www.data.go.kr/data/15138981/fileData.do"
FIELDS = ["facility_id", "facility_type", "name", "campus_or_line", "address", "latitude", "longitude", "source_url", "source_date"]


def metro_coordinates(frame):
    return frame["latitude"].between(36.5, 38.5) & frame["longitude"].between(126.0, 128.5)


def build_facilities(stations, universities, corrections=None):
    require_columns(stations, ["역번호", "역사명", "노선번호", "노선명", "역위도", "역경도", "역사도로명주소", "데이터기준일자"])
    require_columns(universities, ["학교구분", "학교코드", "학교명", "본분교", "학제", "지역", "학교상태", "법인명", "도로명 주소", "위도", "경도"])
    # 서울·인천·경기 및 수도권 전철의 충남 연장 구간. 주소로 자르면 춘천/천안 등이 빠진다.
    subway = stations.loc[stations["노선번호"].astype(str).str.match(r"^[SIL](11|28|41|44)")].copy()
    subway["source_date"] = pd.to_datetime(subway["데이터기준일자"].astype(str), format="mixed", errors="coerce")
    subway = subway.sort_values("source_date", na_position="first", kind="stable")
    keys = ["노선번호", "역번호", "노선명"]
    duplicates = subway.duplicated(keys, keep="last")
    duplicate_count = int(duplicates.sum())
    subway = subway.loc[~duplicates].copy()
    s = pd.DataFrame({
        "facility_id": "subway:" + subway["노선번호"].astype(str) + ":" + subway["역번호"].astype(str) + ":" + subway["노선명"].astype(str),
        "facility_type": "subway", "name": subway["역사명"], "campus_or_line": subway["노선명"],
        "address": subway["역사도로명주소"], "latitude": pd.to_numeric(subway["역위도"], errors="coerce"),
        "longitude": pd.to_numeric(subway["역경도"], errors="coerce"), "source_url": STATION_SOURCE,
        "source_date": subway["source_date"].dt.strftime("%Y-%m-%d").fillna(""),
    })
    correction_review = []
    if corrections is not None:
        require_columns(corrections, ["facility_id", "latitude", "longitude", "source_url", "source_date", "review_reason"])
        if corrections["facility_id"].duplicated().any():
            raise ValueError("시설 보정 ID가 중복됩니다.")
        if not set(corrections["facility_id"]).issubset(set(s["facility_id"])):
            raise ValueError("시설 보정 대상이 원자료에 없습니다.")
        if not metro_coordinates(corrections).all():
            raise ValueError("시설 보정 좌표가 수도권 전철 범위 밖입니다.")
        for correction in corrections.to_dict("records"):
            selected = s["facility_id"].eq(correction["facility_id"])
            original = s.loc[selected].iloc[0].to_dict()
            original.update(review_reason=correction["review_reason"], resolution="corrected")
            correction_review.append(original)
            for col in ["latitude", "longitude", "source_url", "source_date"]:
                s.loc[selected, col] = correction[col]
    s_valid = metro_coordinates(s)
    # 서울 주소인데 타 지역 좌표인 경우도 검출한다.
    seoul = s["address"].fillna("").str.startswith("서울")
    s_valid &= ~seoul | (s["latitude"].between(37.35, 37.75) & s["longitude"].between(126.7, 127.25))
    station_review = s.loc[~s_valid].assign(review_reason="주소/좌표 범위 불일치: 확인 전 제외", resolution="excluded")
    s = s.loc[s_valid].copy()

    # 통학 입지 분석: 원격대학/전문대/대학원/폐교 제외, 교대와 한예종 예술사 포함.
    u = universities.loc[
        universities["학교구분"].eq("대학") & universities["지역"].isin(["서울", "경기", "인천"])
        & universities["학교상태"].eq("기존")
        & (universities["학제"].isin(["대학교", "교육대학", "산업대학"])
           | universities["학교명"].eq("한국예술종합학교"))
    ].copy()
    u = pd.DataFrame({
        "facility_id": "university:" + u["학교코드"].astype(str), "facility_type": "university",
        "name": u["학교명"], "campus_or_line": u["본분교"], "address": u["도로명 주소"],
        "latitude": pd.to_numeric(u["위도"], errors="coerce"), "longitude": pd.to_numeric(u["경도"], errors="coerce"),
        "source_url": UNIVERSITY_SOURCE, "source_date": "2025-11-26", "법인명": u["법인명"],
    })
    confirmed_school = ~u["법인명"].fillna("").str.contains("미확정", regex=False)
    university_review = u.loc[~confirmed_school | ~metro_coordinates(u)].copy()
    university_review["review_reason"] = "좌표 또는 학교 실체 확인 필요(미확정코드 포함): 확인 전 제외"
    university_review["resolution"] = "excluded"
    u = u.loc[confirmed_school & metro_coordinates(u), FIELDS].copy()

    # WBS가 정한 대표역. 환승역에서는 명시한 노선의 좌표 하나를 고정한다.
    business = []
    for district, station, line in [("강남", "강남", "2호선"), ("광화문", "광화문", "5호선"), ("여의도", "여의도", "5호선")]:
        names = s["name"].str.replace(r"\(.*\)", "", regex=True).str.removesuffix("역").str.strip()
        selected = s.loc[names.eq(station) & s["campus_or_line"].eq(line)]
        if len(selected) != 1:
            raise ValueError(f"업무지구 대표역을 유일하게 찾을 수 없습니다: {station} {line}")
        record = selected.iloc[0].to_dict()
        record.update(facility_id=f"business:{district}", facility_type="business", name=district, campus_or_line=f"{station}역 {line}")
        business.append(record)

    facilities = pd.concat([s[FIELDS], u[FIELDS], pd.DataFrame(business)[FIELDS]], ignore_index=True)
    if facilities["facility_id"].duplicated().any():
        raise ValueError("시설 ID 중복: 원자료를 확인하세요.")
    review = pd.concat([station_review, university_review, pd.DataFrame(correction_review)], ignore_index=True).reindex(columns=FIELDS + ["review_reason", "resolution"])
    summary = {
        "station_source_rows": len(stations), "university_source_rows": len(universities),
        "duplicate_station_records_removed": duplicate_count,
        "facility_counts": facilities["facility_type"].value_counts().to_dict(),
        "unresolved_source_records": int(review["resolution"].eq("excluded").sum()),
        "coordinate_corrections": len(correction_review),
        "station_records_without_source_date": int(s["source_date"].eq("").sum()),
        "scope": "수도권 전철(춘천·천안 등 연장 포함), 서울·경기·인천 4년제 오프라인 대학, 업무지구 대표역 3곳",
        "limitations": [
            "원자료에 없는 분산 캠퍼스·신설역은 자동 보완하지 않음. 완전한 전체 시설 목록으로 간주하지 말 것.",
            "원자료 기관별 기준일이 달라 계약 당시 개통/폐지 여부를 모두 반영하지 못함.",
            "원자료의 역/주소 대표점 사용. 출입구·대학 정문 위치 또는 도보거리가 아님.",
            "검토 목록의 오류 좌표/학교는 확인 전 제외했으므로 후속 거리 계산 전에 검토할 것.",
        ],
    }
    return facilities.sort_values(["facility_type", "facility_id"]).reset_index(drop=True), review, summary
