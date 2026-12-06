"""국토부 전월세 실거래가 API에서 2025년 9~12월 연립다세대, 오피스텔 거래를 받는다.

python modification/fetch_rtms.py
결과: modification/data/rtms_rowhouse_2025.csv, modification/data/rtms_officetel_2025.csv

서비스 키는 레포 루트 .env.local 의 DATA_GO_KR_KEY 에서 읽는다.
data.go.kr에서 "국토교통부_연립다세대 전월세 실거래가 자료", "국토교통부_오피스텔 전월세 실거래가 자료"
두 API를 활용신청해야 한다. 자치구 25개 x 4개월 x 2종류로 200번 정도 호출한다.
"""

import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "modification" / "data"
KEY = re.search(r"DATA_GO_KR_KEY=(\S+)", (ROOT / ".env.local").read_text()).group(1)
BASE = "https://apis.data.go.kr/1613000/"
SERVICES = {
    "rowhouse": "RTMSDataSvcRHRent/getRTMSDataSvcRHRent",
    "officetel": "RTMSDataSvcOffiRent/getRTMSDataSvcOffiRent",
}
MONTHS = ["202509", "202510", "202511", "202512"]
GU_CODES = [11110, 11140, 11170, 11200, 11215, 11230, 11260, 11290, 11305, 11320, 11350, 11380, 11410,
            11440, 11470, 11500, 11530, 11545, 11560, 11590, 11620, 11650, 11680, 11710, 11740]


def get_page(service, gu, ym, page):
    params = dict(serviceKey=KEY, LAWD_CD=str(gu), DEAL_YMD=ym, numOfRows=1000, pageNo=page)
    for attempt in range(6):
        r = requests.get(BASE + service, params=params, timeout=60)
        if r.status_code == 200 and "<resultCode>000" in r.text:
            return ET.fromstring(r.content)
        if "LIMITED_NUMBER_OF_SERVICE_REQUESTS_EXCEEDS" in r.text or "NOT_REGISTERED" in r.text:
            sys.exit("API 오류: 하루 한도 초과 또는 활용신청 안 된 키")
        time.sleep(2 * (attempt + 1))
    sys.exit(f"API 응답 없음: {service} {gu} {ym}")


for name, service in SERVICES.items():
    rows = []
    for gu in GU_CODES:
        for ym in MONTHS:
            page = 1
            while True:
                root = get_page(service, gu, ym, page)
                items = [{c.tag: (c.text or "").strip() for c in item} for item in root.iter("item")]
                for item in items:
                    item["gu"] = gu
                rows += items
                if page * 1000 >= int(root.findtext(".//totalCount") or 0):
                    break
                page += 1
            time.sleep(0.2)
        print(name, gu, len(rows))
    pd.DataFrame(rows).to_csv(OUT / f"rtms_{name}_2025.csv", index=False, encoding="utf-8-sig")
