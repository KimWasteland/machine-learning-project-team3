# machine-learning-project-team3
한국외국어대학교 26-2학기 기계학습 3조 팀 프로젝트 공간입니다.
![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Version](https://img.shields.io/badge/version-1.0.0-green.svg)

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
* **`main`**: 개발 통합 브랜치 및 최종 제출 (직접 Push 금지 🚫)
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

# 4. GitHub에서 main 브랜치로 PR(Pull Request) 생성 -> 팀원 확인 후 Merge
```


## 프로젝트 소개(Overview)
- **프로젝트명**: 서울시 원룸 가격 예측 모델
- **개발 기간**: 26.10.10 ~
- **한 줄 설명**: 서울시의 원룸 가격을 결정하는 요소를 건물 내부적 요인과 지리적 요인으로 나누어 분석하고, 그 가격을 예측하는 모델을 개발하는 프로젝트입니다.

## 팀원(Team Members)
| 이름 | 역할 | 전공 | GitHub / Contact |
| :---: | :---: | :--- | :---: |
| **김재우** | 팀장 | ELLT학과 | [@github_id] |
| **고도현** | 팀원 | 튀르키예&아제르바이잔학과 | [@github_id] |
| **유민재** | 팀원 | 국제통상학과 | [@github_id] |
| **이나경** | 팀원 | Sosical Science & AI학과 | [@github_id] |
| **전예빈** | 팀원 | 독일어교육과 | [@github_id] |
| **최서린** | 팀원 | 융합일본지역학전공 | [@github_id] |

## 기술 스택(Tech Stack)
| 구분 | 기술 스택 |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **Data Analysis & EDA** | |
| **Machine Learning** | |
| **Environment** | |
| **Collaboration** | |

## 데이터 세트 소개(Dataset)
- **데이터 출처**: 
- **데이터 크기**: 
- **주요 타겟 변수(Target)**: 전환월세 (월세 + 보증금 × 연 전환율 ÷ 12)
- **주요 피처(Features)**: 대학교·지하철역·업무지구까지의 거리, 자치구, 임대면적, 연식, 층수, 건물유형(연립다세대 기준)

## 프로젝트 수행 절차(Workflow)

### WBS 2.1–2.5 전처리

[Preprocessing_2_1_2_3.ipynb](notebooks/preprocessing/Preprocessing_2_1_2_3.ipynb)에서 기존 EDA 이후의 정제·지오코딩·시설 좌표 구축을 실행하고 결과를 확인합니다.
[Preprocessing_2_4_2_5.ipynb](notebooks/preprocessing/Preprocessing_2_4_2_5.ipynb)에서 거리·파생변수를 생성합니다.
입력 자료, 처리 기준, 실행 명령과 결과 상태는 [전처리 안내](docs/preprocessing.md)를 참고하세요.
카카오 REST API 키는 로컬 `.env`에만 저장합니다.

### 후속 분석용 데이터셋

- [clean_geocoded.csv](data/processed/clean_geocoded.csv) — 좌표가 결합된 거래 69,215행
- [facilities.csv](data/processed/facilities.csv) — 지하철역·대학·업무지구 좌표 885행
- [features.csv](data/processed/features.csv) — 계약월·건물유형별 공표율로 계산한 전환월세와 독립변수 69,215행

세 CSV는 UTF-8(BOM)으로 저장했습니다. 거리 계산에는 두 파일의 `latitude`와 `longitude` 열을 사용합니다.
