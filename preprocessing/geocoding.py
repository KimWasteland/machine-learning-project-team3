"""WBS 2.2. 고유 지번주소, 엄격한 일치 검사, 재시작 가능한 CSV 캐시."""

from datetime import datetime, timezone
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
import math
import re
import time
import threading

import pandas as pd
import requests

from .common import read_csv, require_columns, save_csv

CACHE_COLUMNS = ["address", "latitude", "longitude", "status", "matched_address", "provider", "detail", "updated_at"]
SUCCESS = {"ok"}
STATUSES = SUCCESS | {"pending", "not_found", "address_mismatch", "ambiguous", "invalid_coordinates", "incomplete_response"}


def build_addresses(frame):
    require_columns(frame, ["자치구명", "법정동명", "본번", "부번"])
    result = frame.copy()
    for col in ["자치구명", "법정동명"]:
        value = result[col].astype("string").str.strip()
        if value.isna().any() or value.eq("").any():
            raise ValueError(f"주소 구성 열 {col}에 결측이 있습니다.")
        result[col] = value
    for col in ["본번", "부번"]:
        value = pd.to_numeric(result[col], errors="coerce")
        if (~value.ge(0) | value.isna() | value.mod(1).ne(0)).any():
            raise ValueError(f"{col}은 결측 없는 0 이상의 정수여야 합니다.")
        result[col] = value.astype("int64")
    if result["본번"].eq(0).any():
        raise ValueError("본번 0은 지번주소로 확정할 수 없습니다.")
    parcel = result["본번"].astype(str)
    parcel = parcel + result["부번"].map(lambda n: f"-{n}" if n else "")
    result["address"] = "서울특별시 " + result["자치구명"] + " " + result["법정동명"] + " " + parcel
    return result


def valid_seoul_coordinate(lat, lon):
    try:
        return math.isfinite(float(lat)) and math.isfinite(float(lon)) and 37.35 <= float(lat) <= 37.75 and 126.7 <= float(lon) <= 127.25
    except (TypeError, ValueError):
        return False


def interpret_address_response(query, payload):
    """행정동 중심점/유사 지번을 성공으로 채택하지 않는다."""
    base = {"address": query, "latitude": None, "longitude": None, "status": "not_found", "matched_address": "", "provider": "kakao", "detail": "", "updated_at": datetime.now(timezone.utc).isoformat()}
    documents = payload.get("documents")
    if not isinstance(documents, list) or not isinstance(payload.get("meta"), dict):
        raise ValueError("카카오 응답에 documents/meta가 없습니다.")
    if not payload["meta"].get("is_end", False):
        return {**base, "status": "incomplete_response", "detail": "응답이 한 페이지를 초과하여 수동 확인 필요"}
    if not documents:
        return base
    matches = []
    for document in documents:
        address = document.get("address") or {}
        if document.get("address_type") not in {"REGION_ADDR", "ROAD_ADDR"}:
            continue
        main = str(address.get("main_address_no", ""))
        sub = str(address.get("sub_address_no") or "0")
        if not main.isdigit() or not sub.isdigit() or address.get("mountain_yn") != "N":
            continue
        province = address.get("region_1depth_name", "")
        if province not in {"서울", "서울특별시"}:
            continue
        parcel = str(int(main)) + (f"-{int(sub)}" if int(sub) else "")
        matched = f"서울특별시 {address.get('region_2depth_name', '')} {address.get('region_3depth_name', '')} {parcel}"
        if re.sub(r"\s+", " ", matched).strip() == query:
            matches.append((address.get("y"), address.get("x"), matched))
    if not matches:
        return {**base, "status": "address_mismatch", "detail": "자치구·법정동·본번·부번이 모두 일치하는 지번 없음"}
    if any(not valid_seoul_coordinate(lat, lon) for lat, lon, _ in matches):
        return {**base, "status": "invalid_coordinates", "detail": "좌표 결측 또는 서울 외곽 검증 범위 밖"}
    unique = {(float(lat), float(lon), address) for lat, lon, address in matches}
    if len(unique) != 1:
        return {**base, "status": "ambiguous", "detail": "일치 주소에 서로 다른 좌표가 존재함"}
    lat, lon, matched = unique.pop()
    return {**base, "status": "ok", "latitude": lat, "longitude": lon, "matched_address": matched}


class KakaoClient:
    def __init__(self, key, session=None, retries=3, min_interval=0.1):
        if not key:
            raise ValueError(".env의 KAKAO_REST_API_KEY가 필요합니다.")
        self.key = key
        self.session = session
        self.retries = retries
        self.min_interval = min_interval
        self._local = threading.local()
        self._lock = threading.Lock()
        self._last_request = 0.0

    def _request(self, address):
        # 세션은 스레드별로 분리하고, 요청 시작 간격은 전체 스레드에 걸쳐 제한한다.
        if not hasattr(self._local, "session"):
            self._local.session = self.session or requests.Session()
        with self._lock:
            wait_for = self.min_interval - (time.monotonic() - self._last_request)
            if wait_for > 0:
                time.sleep(wait_for)
            self._last_request = time.monotonic()
        return self._local.session.get(
            "https://dapi.kakao.com/v2/local/search/address.json",
            headers={"Authorization": f"KakaoAK {self.key}"},
            params={"query": address, "analyze_type": "exact", "size": 30},
            timeout=(10, 30),
        )

    def lookup(self, address):
        for attempt in range(self.retries + 1):
            try:
                response = self._request(address)
            except requests.RequestException:
                if attempt == self.retries:
                    raise RuntimeError("카카오 연결 실패. 저장된 캐시에서 재시작하세요.") from None
                time.sleep(2 ** attempt)
                continue
            if response.status_code in {401, 403}:
                raise RuntimeError("카카오 인증/권한 오류. REST 키와 카카오맵 사용 설정을 확인하세요.")
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == self.retries:
                    raise RuntimeError(f"카카오 HTTP {response.status_code}: 호출 중단. 할당량/서버 상태 확인 후 재시작하세요.")
                time.sleep(2 ** attempt)
                continue
            if response.status_code != 200:
                raise RuntimeError(f"카카오 HTTP {response.status_code}: 요청 설정을 확인하세요.")
            try:
                return interpret_address_response(address, response.json())
            except (ValueError, TypeError, KeyError):
                raise RuntimeError("카카오 응답 형식 오류. 캐시는 보존되며 확인 후 재시작할 수 있습니다.") from None


def with_verified_address_changes(lookup, changes):
    """공식 지번 변경표의 실패 주소만 현재 지번으로 재조회한다. 원주소는 보존한다."""
    fields = ["address", "replacement_address", "evidence_url", "change_date"]
    require_columns(changes, fields)
    if changes[fields].isna().any().any() or changes[fields].astype(str).eq("").any().any():
        raise ValueError("지번 변경표의 주소·근거·변경일자는 필수입니다.")
    if changes["address"].duplicated().any():
        raise ValueError("지번 변경표의 원주소가 중복됩니다.")
    mapping = changes.set_index("address").to_dict("index")

    def corrected_lookup(query):
        original = lookup(query)
        change = mapping.get(query)
        if original["status"] not in {"not_found", "address_mismatch"} or change is None:
            return original
        replacement = change["replacement_address"]
        corrected = lookup(replacement)
        if corrected["status"] not in SUCCESS:
            return original
        if corrected["address"] != replacement or corrected["matched_address"] != replacement:
            raise ValueError("변경 지번의 API 응답이 정확히 일치하지 않습니다.")
        return {**corrected, "address": query, "provider": "kakao_verified_parcel_change",
                "detail": f"공식 지번 변경 {change['change_date']}: {query} → {replacement}; {change['evidence_url']}; 현재 필지 대표점 사용"}

    return corrected_lookup


def prepare_cache(addresses, path):
    if Path(path).exists():
        cache = read_csv(path).fillna("")
        require_columns(cache, CACHE_COLUMNS)
        if cache["address"].duplicated().any() or cache["address"].eq("").any():
            raise ValueError("캐시에 중복/빈 주소가 있습니다. 확인 후 다시 실행하세요.")
        if not cache["status"].isin(STATUSES).all():
            raise ValueError("캐시에 알 수 없는 status가 있습니다.")
        successes = cache["status"].isin(SUCCESS)
        for row in cache.loc[successes].itertuples():
            if not valid_seoul_coordinate(row.latitude, row.longitude):
                raise ValueError(f"성공 캐시의 좌표가 잘못되었습니다: {row.address}")
    else:
        cache = pd.DataFrame(columns=CACHE_COLUMNS)
    known = set(cache["address"])
    new = [{**dict.fromkeys(CACHE_COLUMNS, ""), "address": address, "status": "pending"} for address in sorted(set(addresses) - known)]
    if new:
        cache = pd.concat([cache, pd.DataFrame(new)], ignore_index=True)
    return cache[CACHE_COLUMNS].astype(object)


def geocode_transactions(frame, cache_path, lookup=None, limit=None, retry_failed=False, delay=0.1, workers=1):
    if limit is not None and limit < 0:
        raise ValueError("limit은 0 이상이어야 합니다.")
    if delay < 0:
        raise ValueError("delay는 0 이상이어야 합니다.")
    if not 1 <= workers <= 8:
        raise ValueError("workers는 1~8이어야 합니다.")
    addressed = build_addresses(frame)
    cache = prepare_cache(addressed["address"], cache_path)
    current = cache["address"].isin(addressed["address"])
    pending = current & (cache["status"].eq("pending") | (retry_failed & ~cache["status"].isin(SUCCESS)))
    indices = list(cache.index[pending])
    if limit is not None:
        indices = indices[:limit]
    calls = 0
    save_csv(cache, cache_path)

    def record(idx, row):
        nonlocal calls
        cache.loc[idx, CACHE_COLUMNS] = [row[col] for col in CACHE_COLUMNS]
        calls += 1
        if calls % 25 == 0:
            save_csv(cache, cache_path)
        if calls % 500 == 0:
            print(f"지오코딩 진행: {calls:,}/{len(indices):,} 고유주소", flush=True)
        if delay:
            time.sleep(delay)

    try:
        if lookup is not None and workers == 1:
            for idx in indices:
                record(idx, lookup(cache.at[idx, "address"]))
        elif lookup is not None:
            executor = ThreadPoolExecutor(max_workers=workers)
            iterator = iter(indices)
            futures = {}

            def submit_one():
                idx = next(iterator, None)
                if idx is not None:
                    futures[executor.submit(lookup, cache.at[idx, "address"])] = idx

            try:
                for _ in range(workers):
                    submit_one()
                while futures:
                    completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                    for future in completed:
                        idx = futures.pop(future)
                        record(idx, future.result())
                        submit_one()
            finally:
                executor.shutdown(wait=True, cancel_futures=True)
    finally:
        save_csv(cache, cache_path)
    active_cache = cache.loc[current].copy()
    for col in ["latitude", "longitude"]:
        active_cache[col] = pd.to_numeric(active_cache[col], errors="coerce")
        active_cache.loc[~active_cache["status"].isin(SUCCESS), col] = float("nan")
    joined = addressed.merge(active_cache[["address", "latitude", "longitude", "status", "matched_address", "provider", "detail"]], on="address", how="left", validate="many_to_one")
    review = active_cache.loc[~active_cache["status"].isin(SUCCESS)]
    summary = {"transactions": len(joined), "unique_addresses": len(active_cache), "calls_this_run": calls, "address_status_counts": active_cache["status"].value_counts().to_dict(), "geocoded_transactions": int(joined["status"].isin(SUCCESS).sum())}
    summary["verified_parcel_changes"] = int(active_cache["provider"].eq("kakao_verified_parcel_change").sum())
    return joined, review, summary
