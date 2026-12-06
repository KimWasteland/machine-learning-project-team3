# WBS 2.1–2.3 전처리

[WBS](https://docs.google.com/document/d/1ijQy4YJ5a8kp2hjtmU4pcg0gnryKdNzD6x0Zbb6QV3Y/edit), [2.1 작업](https://www.notion.so/116e93f3774d424cb214549b485f71a6), [3차 회의](https://www.notion.so/40c3558f2ae180928949cdab16b85cf3)를 기준으로 기존 `EDA.ipynb` 작업을 이어간다. 담당 범위는 정제, 주택 지오코딩, 시설 좌표 구축이다. 2.4 거리 계산과 2.5 파생 변수 생성은 포함하지 않는다.

## 실행

저장소 루트에서 실행한다. Python 3.10 이상을 사용한다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m preprocessing clean --input data/team_clean.csv
python -m preprocessing facilities
python -m preprocessing geocode --plan-only
```

실행 결과와 설명은 [Preprocessing_2_1_2_3.ipynb](../notebooks/preprocessing/Preprocessing_2_1_2_3.ipynb)에서 확인한다. 노트북의 지오코딩 기본값은 API 호출 없이 기존 캐시를 읽는 모드다. 같은 출력 폴더를 사용하는 CLI와 노트북은 동시에 실행하지 않는다.

`data/team_clean.csv`는 [팀이 공유한 final.csv](https://drive.google.com/file/d/1qdKrQC3W_3olCuGlhG1stP9H69FoKbYZ/view)를 이름만 바꿔 저장한 원본이다. 이미 건축년도 결측과 보증금 240배 조건을 적용한 **69,215행, 14열**이다. 다운로드 파일명 `final.csv`가 WBS 2.5의 파생변수 생성 완료를 뜻하지는 않는다. 이번 구현에서 같은 기준을 재검증해 이어서 사용한다.

정제 전 `raw.csv`는 확인한 저장소, 노션에서 파일을 확보하지 못했다. 원본을 받으면 `--input data/raw.csv`로 동일 코드를 실행한다. 기존 EDA의 99,371행 → 건축년도 결측 1,914행 제거 → 97,457행 → 240배 초과 28,242행 제거 → 69,215행이라는 숫자는 **팀의 기록**이며 이번 실행에서 다시 산출한 수치는 아니다.

## 2.4–2.5 거리, 파생 변수 실행

저장소 루트에서 `python -m preprocessing.features`를 실행한다. 저장소에 포함된 `data/processed/clean_geocoded.csv`와 `data/processed/facilities.csv`를 읽고 `결과물/preprocessing/features.csv`를 생성한다. 생성한 모델링용 데이터는 [data/processed/features.csv](../data/processed/features.csv)에도 포함했다. [Preprocessing_2_4_2_5.ipynb](../notebooks/preprocessing/Preprocessing_2_4_2_5.ipynb)에서도 같은 모듈을 실행하며, 거리 분포 그래프를 `거리분포.png`로 저장한다.

`전환월세_공표(만원)`에는 계약월과 건물용도가 일치하는 서울 전체의 한국부동산원 R-ONE 월별 공표 전환율을 적용한다. 월세에 보증금 × 연 전환율(%) ÷ 1,200을 더해 월 만원 단위로 계산한다. 2025년 9월~2026년 8월의 공표치 24개는 [전환율 CSV](../data/sources/reb_monthly_conversion_rates.csv)에 저장했다. 이 자료에서 일치하는 공표치가 없는 거래는 공표 전환월세를 결측으로 남긴다. [서울 연립다세대](https://www.reb.or.kr/r-one/portal/stat/easyStatPage/A_2024_00157.do), [서울 오피스텔 전체 면적](https://www.reb.or.kr/r-one/portal/stat/easyStatPage/T241163133546529.do)

## 2.1 처리 기준

| 항목 | 적용 기준 |
| --- | --- |
| 입력 열 | 기존 EDA의 `전월세구분`, `임대면적` 사용. `전월세 구분`, `임대면적(㎡)`도 지원 |
| 연구 대상 | 월세, 13.22–33.06㎡, 계약일 2025-09-01–2026-08-31, 연립다세대, 오피스텔 |
| 결측 | 공백, 비수치, 무한대를 결측으로 보고 필수 14개 열의 결측 행 제외. 건축년도 대체 없음 |
| 논리 오류 | 음수 금액, 월세 0, 비정상 지번, 계약연도보다 큰 건축년도 등 제외 |
| 보증금 비율 | 팀 합의에 따라 `보증금(만원) <= 임대료(만원) * 240`. 경계 포함 |
| 정상적인 0/음수 | 보증금 0은 유지. 지하층을 나타내는 음수 층수는 유지 |
| 통계적 극단값 | IQR 1.5배 바깥 값은 검토표에 표시하고 유지 |
| 같은 값의 거래 | 14개 값이 같아도 서로 다른 계약일 수 있어 일괄 중복 제거하지 않음 |
| 임대료 표기 오류 | 검토해 확정한 행만 `data/corrections/rent_corrections.csv`로 보정. 정제 규칙보다 먼저 적용 |

**임대료 표기 오류 보정.** 같은 건물에서 보증금이 같은 다른 거래와 비교해 월세가 약 10배이고, 소수점이 빠진 것으로 볼 수 있는 3건을 보정했다. 698 → 69.8, 545 → 54.5, 530 → 53.0만원이다. 보정표에는 `source_row`, 원값, 보정값, 비교한 거래의 `source_row`, 근거를 적는다. 현재 값이 원값과 같을 때만 바꾸고, 이미 보정값이면 그대로 둔다. 둘 다 아니면 원본이 바뀐 것이므로 실행을 멈춘다. `clean` 실행 시 기본으로 적용하며 `--rent-corrections ""`로 끌 수 있다. IQR 기준으로 자동 보정하지 않으며, 검토로 확정한 행만 보정표에 추가한다.

팀은 검토 후 통계적 극단치를 유지한 채 분석을 진행하기로 했다. 정제본의 극단값을 무조건 오류로 간주하지 않고 분포, 검토표를 함께 제공한다. 분위수에 의한 절단이나 대체를 모델링에 추가할 때에는 **훈련 데이터에서만 기준을 산출**하고 검증, 테스트 자료를 이용해 기준을 정하지 않는다. 이 단계에서는 평균/중앙값 대체, 스케일링, 타깃 생성도 수행하지 않는다.

`source_row`는 입력 CSV의 헤더를 포함한 원본 행 번호(첫 데이터 행=2)다. 재실행 시 유지하며, 모델 입력 피처에는 포함하지 않는다. 주소 및 좌표 검토 후에도 계약 행의 식별자로 사용한다.

## 2.2 지오코딩

`서울특별시 + 자치구명 + 법정동명 + 본번[-부번]`으로 주소를 만든다. `.0`을 없애고 부번 0은 생략한다. 원래 EDA 14개 열에는 산 여부가 없으므로 일반 지번을 전제로 한다. 산 지번 결과는 자동 채택하지 않는다.

1. 고유주소만 요청하고 `geocode_cache.csv`에 저장한다.
2. [카카오 주소 API](https://developers.kakao.com/docs/ko/local/dev-guide)의 `address` 필드에서 자치구, 법정동, 본번, 부번을 모두 검증한다. 첫 검색 결과를 그대로 채택하지 않는다.
3. `x`는 경도, `y`는 위도이며 WGS84 십진도 단위다. 서울 외곽 검증 범위 밖 좌표, 산 지번, 여러 좌표가 나온 주소, 잘린 응답은 수동 검토 대상으로 둔다.
4. 25건마다 원자적으로 캐시를 저장한다. 완료한 주소는 재시작 시 다시 호출하지 않는다. 실패 주소의 재시도는 `--retry-failed`로 명시한다.
5. 401/403은 즉시 중단하고 429/5xx/일시 연결 실패는 제한된 횟수만 재시도한다. 오류 응답의 주소를 성공으로 저장하지 않는다.

6. 실패 주소 중 **공식 근거로 검토한 지번 변경**만 `data/corrections/address_changes.csv`에 등록한다. 원주소 조회가 실패하면 변경 지번을 엄격한 일치 기준으로 다시 조회하며, 임의의 주변 좌표나 유사 주소를 채택하지 않는다.

수동 검토 결과 `서울특별시 동대문구 용두동 26-14`는 [동대문구 공식 기록](https://www.ddm.go.kr/www/selectLnmSearchWebList.do?key=991&pageIndex=2&pageUnit=10&searchCnd=all)의 261817번 레코드에서 2026-02-27 `용두동 799`로 변경된 것을 확인했다. 확인한 기록은 `data/sources/yongdu_parcel_history.json`, 현재 지번의 정확 일치 응답은 `data/sources/yongdu_parcel_kakao.json`에 보존한다. 현재 필지 대표점으로 해당 거래 5건의 좌표를 보완하며 과거 필지 경계 자체를 복원한 좌표는 아니다.

보정된 성공 건은 `provider=kakao_verified_parcel_change`로 구분한다. `address`는 거래 당시 원주소, `matched_address`는 API에서 검증한 현재 주소, `detail`은 변경 근거다. 계약별 결과에도 이 열들을 전달한다. 후속 학습/검증의 주소 그룹은 `matched_address`를 기준으로 묶어 옛 지번과 새 지번으로 같은 건물이 분리되지 않게 한다. 원래 거래 자료의 지번은 덮어쓰지 않는다.

키는 `.env`의 `KAKAO_REST_API_KEY`로 읽는다. `.env`, 원본 거래 자료, 지오코딩 결과는 Git에서 제외된다. 키 내용을 노트북, 로그, 커밋에 넣지 않는다.

```bash
# 키 발급 후 실제 호출. --limit을 빼면 아직 처리하지 않은 전체 주소를 처리한다.
python -m preprocessing geocode --limit 10
python -m preprocessing geocode
# 주소 수정/서비스 정상화 후 실패한 주소만 재시도
python -m preprocessing geocode --retry-failed
# 중단된 실행의 현재 캐시를 계약 자료에 다시 결합 (API 호출 없음)
python -m preprocessing geocode --plan-only
```

기본값은 작업 스레드 4개, 전체 요청 간격 0.1초다. 유료 API는 활성화하지 않는다. 무료 쿼터 적용 여부는 [카카오맵 설정](https://developers.kakao.com/docs/ko/kakaomap/common)에서 확인한다.

실행 요약의 `calls_this_run`은 이번에 처리한 **고유주소 수**다. HTTP 재시도나 공식 변경 지번 재조회는 추가 요청이므로 실제 HTTP 호출 수와는 다르다.

`clean_geocoded.csv`는 **모든 거래 행을 유지**한다. `status=ok`인 행만 좌표가 확정된 상태다. `pending`, `not_found`, `address_mismatch`, `ambiguous`, `invalid_coordinates`, `incomplete_response` 행은 `geocode_review.csv`에서 확인한다. 결측 좌표를 0으로 대체하지 않는다. 성공 주소가 하나 있어도 전체 지오코딩 완료를 뜻하지 않는다.

## 2.3 시설 좌표

원자료는 아래 이름으로 저장한다. 수집일, 행 수, SHA-256은 `data/sources/source_manifest.json`에 기록한다.

| 로컬 파일 | 공식 출처 | 기준 |
| --- | --- | --- |
| `data/sources/stations.xlsx` | [국가철도공단 도시광역철도 역사정보](https://data.kric.go.kr/rips/M_01_01/detail.do?id=32) | 원자료 1,099행, 기관별 기준일 상이 |
| `data/sources/universities.xlsx` | [교육부 대학교 주소기반 좌표정보](https://www.data.go.kr/data/15138981/fileData.do) | 원자료 2,142행, 2025-11-26 버전 |

- **지하철역:** 서울, 인천, 경기와 수도권 전철의 충남 연장 노선 코드를 선택한다. 주소가 서울인 역만 선택하지 않으므로 춘천, 천안 등의 연장 구간도 포함된다. 같은 노선번호, 역번호, 노선명의 중복은 최신 기준일 행을 사용하고, 환승역의 서로 다른 노선 좌표는 보존한다. `subway` 행 수는 물리적인 역 건물 수가 아닌 노선별 역 레코드 수다.
- **대학:** 서울, 경기, 인천의 운영 중인 대학교, 교육대학, 산업대학, [한국예술종합학교 4년제 예술사 과정](https://karts.ac.kr/cmm/fms/FileDown.do?accAt=&atchFileId=FILE_000000000146477&bbsId=BBSMSTR_000000000010&fileSn=3&nttId=65281&trgetId=SYSTEM_DEFAULT_BOARD)을 대상으로 한다. 전문대, 대학원, 원격대학, 폐교와 미확정코드는 제외한다. 원자료가 구분하는 캠퍼스는 별도 행으로 유지한다.
- **업무지구:** WBS대로 강남역 2호선, 광화문역 5호선, 여의도역 5호선의 원자료 좌표를 고정해 사용한다.
- **검증:** 좌표 범위, 서울 주소와 좌표 일치 여부, 시설 ID 유일성, 업무지구 3곳을 검사한다. 확인되지 않은 오류 좌표를 추측으로 교체하지 않는다.

공식 원자료에도 오류와 누락이 있다. 양원역은 서울 주소인데 경도가 129.091321로 기록되어 있었다. [카카오 양원역 경의중앙선](http://place.map.kakao.com/21160860)의 역 이름, 노선, 도로명주소 `서울 중랑구 송림길 147` 일치를 확인하고, 위도 37.6066060557557, 경도 127.107946139148로 보정했다. 원응답은 `data/sources/yangwon_kakao.json`, 보정표는 `data/corrections/station_corrections.csv`에 보존한다. 원자료 값은 수정하지 않는다.

`KCUE대학교`에는 법인명 `미확정코드`가 있어 확인 전 제외한다. `facilities_review.csv`에는 원래 좌표와 처리 상태(`corrected`/`excluded`)가 남는다. 최종 시설은 지하철 노선별 역 795건, 대학 87건, 업무지구 3건으로 총 885건이다. 다른 버전의 원자료로 바꿀 때에는 보정 대상도 다시 확인한다. 보정표를 사용하지 않으려면 `--corrections ''`로 실행한다.

원자료에 없는 추가 캠퍼스, 신설역은 자동 보완하지 않았다. 원자료 기준일이 2022~2026년으로 섞여 있어 계약 당시 시설 운영 여부를 완전히 보장하지 않는다. 정문/출입구가 아닌 원자료 대표점의 직선거리 분석용 좌표다. 후속 거리 분석에 이 범위와 한계를 함께 명시해야 한다.

## 산출물과 검증

출력 기본 위치: `결과물/preprocessing/`.

2026-11-12 실제 실행 결과:

- 팀 정제본 69,215행을 재검증해 전부 유지했다. 이번 실행에서 추가로 제거한 행은 0건이며, IQR/동일값 검토 표시는 5,476행이다.
- 고유주소 14,071건을 처리했다. 직접 정확 일치 14,070건과 공식 지번 변경 확인 1건으로, 69,215개 거래 모두에 좌표를 결합했다. 미처리/미해결 주소는 0건이다.
- 시설 좌표 885건(노선별 역 795, 대학 87, 업무지구 3)을 구성했다. 양원역 좌표를 보정하고 미확정 대학 레코드 1건을 제외했다. 시설 목록의 완전성, 운영 시점에 관한 위의 한계는 남는다.
- 합성 사례 테스트 13개와 실제 자료를 사용하는 노트북 전체 실행을 통과했다.

| 산출물 | 내용 |
| --- | --- |
| `clean.csv` | 검증된 거래 자료와 `source_row` |
| `cleaning_log.csv`, `cleaning_summary.json` | 단계별 제거 건수, 입력 해시 |
| `excluded_rows.csv` | 제거한 행과 첫 제거 사유 |
| `outlier_review.csv`, `iqr_statistics.csv` | 극단값/중복 검토 목록, IQR 범위 |
| `geocode_cache.csv` | 고유주소별 좌표, 상태, 응답 주소, 출처, 시각 |
| `clean_geocoded.csv`, `geocode_review.csv` | 계약별 좌표 조인과 미해결 주소 |
| `facilities.csv`, `facilities_review.csv` | 시설 좌표 및 원자료 오류 검토 |
| `*_summary.json` | 실행된 결과의 건수와 미완료 항목 |

```bash
python -m unittest discover -s tests -v
```

테스트는 합성 사례로 240배 경계, 결측/오류 처리, 주소 정확 일치, 위경도 순서, 병렬 호출 제한, 중복 호출 방지, 중단 후 캐시 복구, 인증 오류/재시도, 시설 대상 범위와 좌표 보정 이력을 검증한다. 노트북은 실제 공유 CSV와 공식 시설 원자료로 실행한다.
