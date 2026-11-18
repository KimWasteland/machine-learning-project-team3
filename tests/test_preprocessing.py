"""경계값, 오주소 채택 방지, 캐시 복구, 시설 대상 범위를 검증한다."""

import copy
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from preprocessing.cleaning import clean_transactions
from preprocessing.common import read_csv
from preprocessing.facilities import build_facilities
from preprocessing.geocoding import build_addresses, geocode_transactions, interpret_address_response, KakaoClient, with_verified_address_changes


def transactions():
    return pd.DataFrame([{"자치구코드": 11500, "자치구명": "강서구", "법정동코드": 10500, "법정동명": "마곡동", "본번": 739.0, "부번": 2.0, "층": 12, "건축년도": 2015, "건물용도": "오피스텔", "계약일": 20260831, "전월세구분": "월세", "임대면적": 20.24, "보증금(만원)": 100, "임대료(만원)": 70}])


QUERY = "서울특별시 강서구 마곡동 739-2"


def response():
    return {"meta": {"is_end": True}, "documents": [{"address_type": "REGION_ADDR", "address": {"region_1depth_name": "서울", "region_2depth_name": "강서구", "region_3depth_name": "마곡동", "main_address_no": "739", "sub_address_no": "2", "mountain_yn": "N", "x": "126.83", "y": "37.56"}}]}


class CleaningTests(unittest.TestCase):
    def test_ratio_boundary_and_zero_deposit_are_preserved(self):
        data = pd.concat([transactions()] * 5, ignore_index=True)
        data["보증금(만원)"] = [24000, 24001, 0, 100, 0]
        data["임대료(만원)"] = [100, 100, 100, 0, 0]
        clean, excluded, *_ = clean_transactions(data)
        self.assertEqual(clean["source_row"].tolist(), [2, 4])
        self.assertEqual(len(clean) + len(excluded), 5)

    def test_missing_invalid_numbers_and_future_year_are_excluded(self):
        data = pd.concat([transactions()] * 5, ignore_index=True).astype(object)
        data.loc[0, "건축년도"] = " "
        data.loc[1, "건축년도"] = 2027
        data.loc[2, "본번"] = 2.5
        data.loc[3, "보증금(만원)"] = float("inf")
        data.loc[4, "임대료(만원)"] = -1
        clean, excluded, *_ = clean_transactions(data)
        self.assertTrue(clean.empty)
        self.assertEqual(len(excluded), 5)

    def test_alias_dates_and_idempotence_without_removing_duplicate_contracts(self):
        data = pd.concat([transactions()] * 2, ignore_index=True)
        data = data.rename(columns={"전월세구분": "전월세 구분", "임대면적": "임대면적(㎡)"})
        data["계약일"] = ["2026-08-31", "20260831.0"]
        clean, _, _, review, _ = clean_transactions(data)
        again, *_ = clean_transactions(clean)
        pd.testing.assert_frame_equal(clean, again)
        self.assertEqual(len(clean), 2)
        self.assertTrue(review["동일14개변수중복_검토"].all())


    def test_rent_corrections_apply_once_and_reject_changed_source(self):
        data = pd.concat([transactions()] * 2, ignore_index=True)
        data["임대료(만원)"] = [698, 77]
        corrections = pd.DataFrame([{"source_row": 2, "original_rent": 698, "corrected_rent": 69.8,
                                     "comparison_source_rows": "3", "review_reason": "소수점 누락", "reviewed_at": "2026-11-18"}])
        clean, *_ = clean_transactions(data, corrections)
        self.assertEqual(clean["임대료(만원)"].tolist(), [69.8, 77.0])
        again, *_ = clean_transactions(clean, corrections)
        pd.testing.assert_frame_equal(clean, again)
        data.loc[0, "임대료(만원)"] = 700
        with self.assertRaisesRegex(ValueError, "원값"):
            clean_transactions(data, corrections)
        with self.assertRaisesRegex(ValueError, "입력에 없습니다"):
            clean_transactions(data.iloc[1:].assign(source_row=3), corrections)

    def test_repository_rent_corrections_match_processed_data(self):
        root = Path(__file__).resolve().parents[1]
        corrections = read_csv(root / "data/corrections/rent_corrections.csv")
        geocoded = read_csv(root / "data/processed/clean_geocoded.csv").set_index("source_row")
        rents = geocoded.loc[corrections["source_row"], "임대료(만원)"].astype(float).to_numpy()
        self.assertEqual(rents.tolist(), corrections["corrected_rent"].astype(float).tolist())


class GeocodingTests(unittest.TestCase):
    def test_address_format_and_invalid_parcels(self):
        data = transactions()
        self.assertEqual(build_addresses(data).iloc[0]["address"], QUERY)
        data["부번"] = 0
        self.assertTrue(build_addresses(data).iloc[0]["address"].endswith("739"))
        data["부번"] = None
        with self.assertRaises(ValueError):
            build_addresses(data)

    def test_exact_match_and_coordinate_order(self):
        actual = interpret_address_response(QUERY, response())
        self.assertEqual(actual["status"], "ok")
        self.assertEqual((actual["latitude"], actual["longitude"]), (37.56, 126.83))

    def test_fuzzy_missing_mountain_and_truncated_responses_not_accepted(self):
        cases = []
        for field, value in [("main_address_no", "740"), ("sub_address_no", ""), ("mountain_yn", "Y"), ("region_3depth_name", "화곡동")]:
            payload = response()
            payload["documents"][0]["address"][field] = value
            cases.append(payload)
        payload = response()
        payload["meta"]["is_end"] = False
        cases.append(payload)
        for payload in cases:
            with self.subTest(payload=payload):
                self.assertNotEqual(interpret_address_response(QUERY, payload)["status"], "ok")

    def test_ambiguous_and_swapped_coordinates_are_rejected(self):
        payload = response()
        second = copy.deepcopy(payload["documents"][0])
        second["address"]["y"] = "37.57"
        payload["documents"].append(second)
        self.assertEqual(interpret_address_response(QUERY, payload)["status"], "ambiguous")
        payload = response()
        payload["documents"][0]["address"].update(x="37.56", y="126.83")
        self.assertEqual(interpret_address_response(QUERY, payload)["status"], "invalid_coordinates")

    def test_cache_calls_each_unique_address_once_and_preserves_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.csv"
            lookup = Mock(side_effect=lambda query: interpret_address_response(query, response()))
            data = pd.concat([transactions()] * 3, ignore_index=True)
            joined, review, summary = geocode_transactions(data, path, lookup, delay=0)
            self.assertEqual(lookup.call_count, 1)
            self.assertEqual(len(joined), 3)
            self.assertTrue(review.empty)
            self.assertEqual(summary["geocoded_transactions"], 3)
            geocode_transactions(data, path, lookup, delay=0)
            self.assertEqual(lookup.call_count, 1)

    def test_interruption_checkpoints_completed_address_and_leaves_pending(self):
        data = pd.concat([transactions()] * 2, ignore_index=True)
        data.loc[1, "본번"] = 740
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.csv"
            lookup = Mock(side_effect=[interpret_address_response(QUERY, response()), RuntimeError("server unavailable")])
            with self.assertRaises(RuntimeError):
                geocode_transactions(data, path, lookup, delay=0)
            self.assertEqual(read_csv(path)["status"].tolist(), ["ok", "pending"])
            joined, _, summary = geocode_transactions(data, path, lookup=None)
            self.assertEqual(summary["geocoded_transactions"], 1)
            self.assertTrue(joined.loc[joined["status"].eq("pending"), "latitude"].isna().all())

    def test_auth_errors_stop_and_temporary_errors_retry(self):
        session = Mock()
        session.get.return_value = Mock(status_code=401)
        with self.assertRaisesRegex(RuntimeError, "인증"):
            KakaoClient("test-key", session=session).lookup(QUERY)
        self.assertEqual(session.get.call_count, 1)
        session = Mock()
        session.get.side_effect = [Mock(status_code=503), Mock(status_code=200, json=lambda: response())]
        with patch("preprocessing.geocoding.time.sleep"):
            self.assertEqual(KakaoClient("test-key", session=session).lookup(QUERY)["status"], "ok")
        self.assertEqual(session.get.call_count, 2)

    def test_parallel_limit_resume_and_failed_address_retry(self):
        data = pd.concat([transactions()] * 7, ignore_index=True)
        data["본번"] = range(739, 746)
        calls = []
        lock = threading.Lock()

        def lookup(query):
            with lock:
                calls.append(query)
            payload = response()
            payload["documents"][0]["address"]["main_address_no"] = query.split()[-1].split("-")[0]
            if query.endswith("740-2"):
                payload["documents"] = []
            return interpret_address_response(query, payload)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.csv"
            _, _, first = geocode_transactions(data, path, lookup, limit=4, delay=0, workers=3)
            self.assertEqual(first["calls_this_run"], 4)
            self.assertEqual(first["address_status_counts"], {"ok": 3, "pending": 3, "not_found": 1})
            joined, _, second = geocode_transactions(data, path, lookup, delay=0, workers=3)
            self.assertEqual(second["calls_this_run"], 3)
            self.assertEqual(len(calls), len(set(calls)))
            self.assertEqual(len(joined), len(data))
            _, _, third = geocode_transactions(data, path, lookup, retry_failed=True, delay=0, workers=3)
            self.assertEqual(third["calls_this_run"], 1)
            self.assertEqual(calls.count("서울특별시 강서구 마곡동 740-2"), 2)

    def test_verified_parcel_change_preserves_original_and_resolved_addresses(self):
        old = "서울특별시 강서구 마곡동 1-2"
        changes = pd.DataFrame([{"address": old, "replacement_address": QUERY,
                                 "evidence_url": "https://example.org/parcel-history", "change_date": "2026-02-27"}])
        failed = interpret_address_response(old, {"meta": {"is_end": True}, "documents": []})
        success = interpret_address_response(QUERY, response())
        lookup = Mock(side_effect=[failed, success])
        actual = with_verified_address_changes(lookup, changes)(old)
        self.assertEqual(actual["address"], old)
        self.assertEqual(actual["matched_address"], QUERY)
        self.assertEqual(actual["status"], "ok")
        self.assertEqual(actual["provider"], "kakao_verified_parcel_change")
        self.assertIn("2026-02-27", actual["detail"])
        lookup = Mock(return_value=failed)
        self.assertEqual(with_verified_address_changes(lookup, changes)(QUERY)["status"], "not_found")
        self.assertEqual(lookup.call_count, 1)  # 변경표에 없는 주소는 추정으로 보정하지 않는다.


class FacilityTests(unittest.TestCase):
    def test_region_scope_bad_coordinates_and_four_year_universities(self):
        stations = pd.DataFrame([
            ["1", "강남", "S1102", "2호선", 37.498, 127.028, "서울특별시 강남구", "2025-01-01"],
            ["2", "광화문(세종문화회관)", "S1105", "5호선", 37.572, 126.977, "서울특별시 종로구", "2025-01-01"],
            ["3", "여의도", "S1105", "5호선", 37.522, 126.924, "서울특별시 영등포구", "2025-01-01"],
            ["4", "천안", "I4401", "경부선", 36.81, 127.15, "충남 천안시", "2025-01-01"],
            ["5", "부산", "S2601", "1호선", 35.1, 129.1, "부산광역시", "2025-01-01"],
            ["6", "오류역", "I4108", "경의중앙선", 36.96, 129.09, "서울특별시 중랑구", "2025-01-01"],
        ], columns=["역번호", "역사명", "노선번호", "노선명", "역위도", "역경도", "역사도로명주소", "데이터기준일자"])
        universities = pd.DataFrame([
            ["대학", "1", "테스트대", "본교", "대학교", "서울", "기존", "학교법인", "서울특별시", 37.5, 127.0],
            ["전문대학", "2", "전문대", "본교", "전문대학", "서울", "기존", "학교법인", "서울특별시", 37.5, 127.0],
            ["대학", "3", "폐교", "본교", "대학교", "서울", "폐교", "학교법인", "서울특별시", 37.5, 127.0],
            ["대학", "4", "미확정대", "본교", "대학교", "서울", "기존", "미확정코드", "서울특별시", 37.5, 127.0],
        ], columns=["학교구분", "학교코드", "학교명", "본분교", "학제", "지역", "학교상태", "법인명", "도로명 주소", "위도", "경도"])
        facilities, review, summary = build_facilities(stations, universities)
        self.assertEqual(summary["facility_counts"], {"subway": 4, "business": 3, "university": 1})
        self.assertEqual(set(review["name"]), {"오류역", "미확정대"})
        self.assertIn("천안", set(facilities["name"]))
        self.assertNotIn("부산", set(facilities["name"]))
        corrections = pd.DataFrame([{
            "facility_id": "subway:I4108:6:경의중앙선", "latitude": 37.6, "longitude": 127.1,
            "source_url": "https://example.org/verified-station", "source_date": "2026-11-12",
            "review_reason": "원자료 주소와 공식 역 이름 대조 후 확인",
        }])
        corrected, audit, summary = build_facilities(stations, universities, corrections)
        self.assertEqual(summary["facility_counts"]["subway"], 5)
        self.assertEqual(summary["coordinate_corrections"], 1)
        self.assertEqual(corrected.loc[corrected["name"].eq("오류역"), "longitude"].item(), 127.1)
        self.assertEqual(audit.loc[audit["name"].eq("오류역"), "longitude"].item(), 129.09)
        self.assertEqual(audit.loc[audit["name"].eq("오류역"), "resolution"].item(), "corrected")


if __name__ == "__main__":
    unittest.main()
