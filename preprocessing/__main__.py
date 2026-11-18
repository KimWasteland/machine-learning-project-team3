"""python -m preprocessing {clean,geocode,facilities}"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from .cleaning import clean_transactions
from .common import fingerprint, read_csv, save_csv, save_json
from .facilities import build_facilities
from .geocoding import KakaoClient, geocode_transactions, with_verified_address_changes


def main():
    parser = argparse.ArgumentParser(description="WBS 2.1~2.3 전처리")
    commands = parser.add_subparsers(dest="command", required=True)
    clean = commands.add_parser("clean", help="팀 합의 기준 적용/검증")
    clean.add_argument("--input", required=True)
    clean.add_argument("--output-dir", default="결과물/preprocessing")
    clean.add_argument("--rent-corrections", default="data/corrections/rent_corrections.csv", help="검토한 임대료 표기 오류 보정표; 빈 문자열은 미사용")
    geo = commands.add_parser("geocode", help="고유주소 지오코딩, 캐시에서 재시작")
    geo.add_argument("--input", default="결과물/preprocessing/clean.csv")
    geo.add_argument("--output-dir", default="결과물/preprocessing")
    geo.add_argument("--plan-only", action="store_true", help="API 호출 없이 주소/미처리 캐시 생성")
    geo.add_argument("--limit", type=int, help="이번 실행의 최대 고유주소 호출 수")
    geo.add_argument("--retry-failed", action="store_true", help="실패 건도 다시 호출")
    geo.add_argument("--delay", type=float, default=0.1)
    geo.add_argument("--workers", type=int, default=4, help="동시 요청 수; 전체 호출 간격은 delay로 제한")
    geo.add_argument("--address-changes", default="data/corrections/address_changes.csv", help="공식 근거로 검토한 지번 변경표; 빈 문자열은 미사용")
    facility = commands.add_parser("facilities", help="공식 원자료에서 시설 좌표 구성")
    facility.add_argument("--stations", default="data/sources/stations.xlsx")
    facility.add_argument("--universities", default="data/sources/universities.xlsx")
    facility.add_argument("--corrections", default="data/corrections/station_corrections.csv", help="확인된 좌표 보정표; 빈 문자열은 보정 생략")
    facility.add_argument("--output-dir", default="결과물/preprocessing")
    args = parser.parse_args()
    output = Path(args.output_dir)
    if args.command == "clean":
        if Path(args.input).resolve() == (output / "clean.csv").resolve():
            parser.error("입력 원본을 덮어쓸 수 없습니다. 다른 출력 폴더를 선택하세요.")
        rent_corrections = read_csv(args.rent_corrections) if args.rent_corrections else None
        cleaned, excluded, log, review, statistics = clean_transactions(read_csv(args.input), rent_corrections)
        for frame, name in [(cleaned, "clean"), (excluded, "excluded_rows"), (log, "cleaning_log"), (review, "outlier_review"), (statistics, "iqr_statistics")]:
            save_csv(frame, output / f"{name}.csv")
        summary = {"input": str(args.input), "sha256": fingerprint(args.input), "input_rows": int(log.iloc[0]["before"]), "clean_rows": len(cleaned), "excluded_rows": len(excluded), "review_rows": len(review), "iqr_policy": "검토 표시만; 자동 삭제/대체 없음"}
        if args.rent_corrections:
            summary["rent_corrections"] = {"path": args.rent_corrections, "sha256": fingerprint(args.rent_corrections), "rows": len(rent_corrections)}
        save_json(summary, output / "cleaning_summary.json")
    elif args.command == "geocode":
        load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
        lookup = None
        if not args.plan_only:
            if args.delay < 0:
                parser.error("delay는 0 이상이어야 합니다.")
            lookup = KakaoClient(os.getenv("KAKAO_REST_API_KEY"), min_interval=args.delay).lookup
            if args.address_changes:
                lookup = with_verified_address_changes(lookup, read_csv(args.address_changes))
        joined, review, summary = geocode_transactions(read_csv(args.input), output / "geocode_cache.csv", lookup=lookup, limit=args.limit, retry_failed=args.retry_failed, delay=0, workers=args.workers)
        save_csv(joined, output / "clean_geocoded.csv")
        save_csv(review, output / "geocode_review.csv")
        save_json(summary, output / "geocoding_summary.json")
    else:
        corrections = read_csv(args.corrections) if args.corrections else None
        facilities, review, summary = build_facilities(pd.read_excel(args.stations), pd.read_excel(args.universities), corrections)
        save_csv(facilities, output / "facilities.csv")
        save_csv(review, output / "facilities_review.csv")
        summary["source_sha256"] = {args.stations: fingerprint(args.stations), args.universities: fingerprint(args.universities)}
        if args.corrections:
            summary["source_sha256"][args.corrections] = fingerprint(args.corrections)
        save_json(summary, output / "facilities_summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
