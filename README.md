# machine-learning-project-team3
한국외국어대학교 26-2학기 기계학습 3조 팀 프로젝트 공간입니다.
![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Version](https://img.shields.io/badge/version-1.0.0-green.svg)

## 프로젝트 소개(Overview)
- **프로젝트명**: 서울시 원룸 가격 예측 모델
- **개발 기간**: 26.10.10 ~
- **한 줄 설명**: 서울시 원룸 월세를 결정하는 요소를 건물 내부 요인과 지리적 요인으로 나누어 분석하고, 월세를 예측하는 모델을 만드는 프로젝트입니다.

### 웹 앱: S-CORE (Seoul Cost of One-room Rent Estimation)
https://seoul-oneroom-rent.vercel.app/

주소, 건물 유형, 면적, 층, 연식, 계약기간, 보증금을 입력하면 최종 선형회귀 모델로 예상 월세와 99% 신뢰구간을 보여 줍니다.

## 주요 결과

타깃은 log(전환월세)이고, 예측값은 Duan smearing으로 만원 단위로 되돌렸습니다. test는 학습에 쓰지 않은 20%(13,840건)입니다.

| 모델 | CV R² | test R² | test MAE (만원) | ±20% 적중 |
|---|---|---|---|---|
| 기존 선형회귀 (모델 3) | 0.415 | 0.425 | 14.97 | 68.5% |
| 개선 선형회귀 (최종) | 0.659 | 0.672 | 11.01 | 79.5% |

개선 단계별 효과는 아래와 같습니다. 가장 크게 오른 단계는 계약기간과 신규/갱신 정보를 붙인 단계입니다.

| 단계 | test R² | test MAE |
|---|---|---|
| 기존 모델 | 0.425 | 14.97 |
| + 보증금 구간 | 0.502 | 14.08 |
| + 계약기간, 신규/갱신 | 0.626 | 12.15 |
| + 보조 변수 (연식 제곱, 반지하, 1층 등) | 0.652 | 11.58 |
| + 이상치 제거 후 재추정 | 0.653 | 11.36 |
| + 주변잔차 (최종) | 0.672 | 11.01 |

같은 개선 변수로 다른 모델도 비교했습니다(test 기준). 그래디언트 부스팅 R² 0.726, 랜덤포레스트 0.703, 신경망 0.704로 선형회귀보다 조금 높지만, 해석과 신뢰구간 계산을 위해 앱에는 선형회귀를 썼습니다. 자세한 내용은 [modification/README.md](modification/README.md)에 있습니다.

## 데이터 세트(Dataset)
- **거래 자료**: 국토교통부 전월세 실거래가 중 서울 연립다세대, 오피스텔 월세 거래 (계약일 2025.09~2026.08, 전용 13.22~33.06㎡)
- **데이터 크기**: 정제 후 69,215건 (train 55,375건, test 13,840건, 같은 건물은 한쪽에만 들어가도록 분할)
- **추가 자료**: 서울 열린데이터광장 전월세가 정보, 국토교통부 전월세 실거래가 API (계약기간, 신규/갱신 매칭용)
- **시설 좌표**: 국가철도공단 역사정보, 교육부 대학교 좌표정보, 업무지구 3곳(강남, 광화문, 여의도)
- **타겟 변수**: 전환월세 = 월세 + 보증금 × 연 전환율 ÷ 1200 (한국부동산원 월별 공표 전환율)
- **주요 피처**: 임대면적, 연식, 층, 건물유형, 지하철역, 대학, 업무지구까지 거리, 자치구, 보증금 구간, 계약기간, 신규/갱신, 주변잔차

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `EDA/` | 탐색적 분석 노트북 |
| `preprocessing/`, `notebooks/preprocessing/` | 정제, 지오코딩, 시설 좌표, 거리와 파생변수 생성 (WBS 2.1~2.5) |
| `data/processed/` | 전처리 결과 (거래 좌표, 시설 좌표, 모델링용 변수) |
| `data/dataset/` | train 5개 fold와 test 분할 결과 |
| `modeling/split.py` | 건물 단위 분할 코드 (WBS 3.1) |
| `modeling/ols/` | 기존 선형회귀 모델 1~4, 잔차 진단 노트북 |
| `modeling/*.ipynb` | KNN, 결정트리, 신경망 노트북 |
| `modification/` | 선형회귀 개선 과정과 다른 모델 비교 |
| `eval/` | 대학가 6개 구역 평가 |
| `docs/` | 전처리, 분할 설계 문서와 WBS |
| `tests/` | 전처리, 분할 테스트 |

## 실행 방법

```bash
python -m pip install -r requirements.txt

# 전처리 (자세한 옵션은 docs/preprocessing.md)
python -m preprocessing clean --input data/team_clean.csv
python -m preprocessing facilities
python -m preprocessing.features

# 분할
python -m modeling.split build

# 개선 모델 (modification/README.md)
python modification/features.py
python modification/model.py
python modification/compare.py
```

API 키(카카오, 공공데이터포털)는 로컬 `.env`, `.env.local`에만 저장하고 커밋하지 않습니다. `.env.example`을 참고하세요.

## 기술 스택(Tech Stack)
| 구분 | 기술 스택 |
| :--- | :--- |
| **Language** | Python 3.10+, JavaScript (웹 앱) |
| **Data Analysis & EDA** | pandas, NumPy, matplotlib, Jupyter |
| **Machine Learning** | statsmodels (OLS), scikit-learn (KNN, 결정트리, 랜덤포레스트, 그래디언트 부스팅, MLP) |
| **Data Collection** | 카카오 로컬 API (지오코딩), 공공데이터포털 API |
| **Deployment** | Vercel |
| **Collaboration** | GitHub, Notion |

## 팀원(Team Members)
| 이름 | 역할 | 전공 | GitHub / Contact |
| :---: | :---: | :--- | :---: |
| **김재우** | 팀장 | ELLT학과 | [@github_id] |
| **고도현** | 팀원 | 튀르키예&아제르바이잔학과 | [@github_id] |
| **유민재** | 팀원 | 국제통상학과 | [@github_id] |
| **이나경** | 팀원 | Sosical Science & AI학과 | [@github_id] |
| **전예빈** | 팀원 | 독일어교육과 | [@github_id] |
| **최서린** | 팀원 | 융합일본지역학전공 | [@github_id] |

## 커밋 & 브랜치 규칙(Git Convention)
### 1. 커밋 메시지 컨벤션
`[Type] 한 줄 설명 (#이슈번호)` 형식으로 작성해주세요!
| Type | 설명 | 작성 예시 |
| :--- | :--- | :--- |
| **`feat`** | 새로운 기능 / 분석 로직 추가 | `feat: EDA 결측치 처리 함수 구현` |
| **`fix`** | 버그 또는 오류 수정 | `fix: 전처리 스크립트 인덱스 오류 수정` |
| **`docs`** | 문서 수정 (README, 주석 등) | `docs: README에 커밋 컨벤션 추가` |
| **`style`** | 코드 포맷팅, 주석 정리 (로직 변경 없음) | `style: PEP8 코드 스타일 적용` |
| **`refactor`** | 코드 구조 개선 (기능 동작 변경 없음) | `refactor: XGBoost 모델 학습 코드 모듈화` |
| **`chore`** | 설정 파일, 패키지 설치 (`requirements.txt`) | `chore: seaborn 패키지 추가` |

### 2. 브랜치 전략 (Branch Strategy)
* **`main`**: 개발 통합 브랜치 및 최종 제출 (직접 Push 금지)
* **`feature/작업명`**: 기능/분석 단위별 개인 작업 브랜치 (예: `feature/eda`, `feature/modeling`)

### 3. 작업 흐름 (Workflow)
```bash
# 1. main 최신 코드 동기화
git checkout main
git pull origin main

# 2. 개인 작업 브랜치 생성 및 이동
git checkout -b feature/분석내용

# 3. 작업 완료 후 커밋 및 원격 저장소 Push
git add .
git commit -m "feat: 분석 로직 추가"
git push origin feature/분석내용

# 4. GitHub에서 main 브랜치로 PR(Pull Request) 생성, 팀원 확인 후 Merge
```
