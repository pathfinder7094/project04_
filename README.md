# BeforeArrive AI (미리답변 AI) — `project04_`

금융 절차·생활 법령·기업 공시 문서에 답하는 **2-LLM 하이브리드 질의응답 서비스**입니다.
개인정보는 따로 저장하지 않고 필요한 정보(목적지·비식별 질문)만 중앙 FastAPI RAG 서버(`:8090`)에 제공하며, 스마트폰 온디바이스 AI(`Gemma 4 E2B`)와 중앙 파인튜닝 모델(`Qwen3-14B` QLoRA SFT, 4,096토큰)이 목적지 도착 **10분 전·3분 전**에 **70자 구어체 음성 안내**와 **원문 근거 행동 카드**를 전달합니다.

---

## 1. 저장소 구성

| 폴더 / 파일 | 내용 |
|---|---|
| `sources/apigateway-llm-server` | FastAPI 중앙 게이트웨이: BM25 RAG 검색, Context/Prompt Engineering, 중앙 LLM(`Qwen3-14B`) 호출, Langfuse 추적, 웹 QA 시연 화면(`/qa`) |
| `sources/gemma4-ondevice-app` | Android 앱 (100% Kotlin, Jetpack Compose), 온디바이스 AI(`Gemma 4 E2B`), 도착 10분·3분 전 70자 음성 안내·근거 카드·영어 번역 |
| `contracts/` | 앱 ↔ 게이트웨이 공통 OpenAPI 계약(`openapi-contract.yaml v2.8.0`), PII 제거 테스트 케이스, 평가 스키마 |
| `docs/` | 원문 판정 기준(`03-eval-and-rubric.md`), STEP 5 최종 평가 보고서(`STEP5-최종평가.md`, `STEP5-전체답변.md`), 발표자료(`Project04_Presentation_FINAL.pptx`, `presentation-v02-script.md`) |
| `samples/` | 학습 문항 기반 정제 선호쌍 10쌍(`preference_pairs_train_curated.jsonl`, 전수 Train 문서 출처) |
| `training/` | Colab QLoRA SFT 학습 및 새 런타임 복원 검증 노트북(`qwen3_14b_sft.ipynb`) |
| `docker-compose.yml`, `run.sh`, `run.bat` | 게이트웨이 Docker 빌드 및 원클릭 실행 스크립트 |

---

## 2. 과제 제출 핵심 산출물 인덱스

### 2.1 대표 질문 서비스 시연 & Langfuse Trace (STEP 6)
- **서비스 구현:** `sources/apigateway-llm-server/` (`rag.py` `Bm25Retriever`, `qa/context_prompt.py` 3,072토큰 예산 제어 & `ChatPromptTemplate`, `main.py`, `observability.py`)
- **운영 배포 SFT 모델 실측 시연 (`qwen3-14b-sft-p4k-300-s180@159d2043`, 2026-12-11):**
  1. **기업 공시 대표 질문:** `"HMM의 주요 사업은 뭐야?"`
     - **응답 요약:** `"HMM의 주요 사업은 종합해운물류기업으로서 컨테이너 운송, 벌크화물 운송, 터미널 운영 등 다양한 물류 서비스를 제공하는 것입니다."`
     - **실행 결과:** `retrieval_status: found` · 근거 문서 3건(`findart:2001` HMM 사업보고서 등) · 전체 **12.5초**
     - **Langfuse Trace:** [`8b37d01339f84495a3a537f3068aa420`](https://jp.cloud.langfuse.com/project/cmx5peu5600lsad0gxxnt1c9e/traces/8b37d01339f84495a3a537f3068aa420)
  2. **생활 법령 대표 질문:** `"입국허가와 체류자격 외 활동허가 수수료는 얼마인가요?"`
     - **응답 요약:** `"입국허가는 5만원이며, 체류자격 외 활동허가는 12만원입니다."`
     - **실행 결과:** `retrieval_status: found` · 근거 문서 3건 · 전체 **15.2초**
     - **Langfuse Trace:** [`5cc88a9d01eb0d0aa2107cd2b19c6bce`](https://jp.cloud.langfuse.com/project/cmx5peu5600lsad0gxxnt1c9e/traces/5cc88a9d01eb0d0aa2107cd2b19c6bce)

### 2.2 학습 모델 · 비공개 HF Hub 제출 · 새 Colab 복원 검증 (STEP 3~4)
| 항목 | 확정 내용 |
|---|---|
| **기본 모델** | `Qwen/Qwen3-14B` (4bit-nf4 QLoRA, 총 **4,096토큰**: 입력 3,072 + 최대 출력 1,024) |
| **비공개 HF Hub 저장소** | `aicampusLLM/team08` (Private 확인 완료) |
| **제출 브랜치** | `prod/central-qwen3/p4k-300-s180-final` |
| **제출 커밋 (40자리 SHA)** | `159d2043afed2b84e64146652444d58c01f4f8aa` |
| **어댑터 이름** | `qwen3-14b-sft-p4k-300-s180` (`p4k-300-completion` step 180, 평가 체크포인트 `45ebbe0a6d2a68bb8b0c204ddd41da661d6c5f04`와 가중치 동일) |
| **QLoRA 학습 설정** | Colab A100 40GB · `r=16`, `alpha=32`, `dropout=0.05`, `lr=2e-4` (cosine), `max_seq_len=4096`, `loss_on=completion`, `max_steps=300` 중 **step 180** 선정 |
| **학습·복원 노트북** | [`training/qwen3_14b_sft.ipynb`](training/qwen3_14b_sft.ipynb) |
| **선호쌍 (3쌍 이상)** | [`samples/preference_pairs_train_curated.jsonl`](samples/preference_pairs_train_curated.jsonl) (**10쌍**, 전수 Train 문서 출처 · Dev/Final 문서 0건 · 원문 근거 포함) |

- **새 Colab 복원 재현 확인 (2026-12-10 22:56 KST):**
  - 새 Colab L4 런타임에서 제출 커밋 `159d2043afed2b84e64146652444d58c01f4f8aa`를 `subfolder` 없이 복원(`unsloth/Qwen3-14B-unsloth-bnb-4bit`, greedy, thinking off, `max_tokens=1024`, `torch 2.14.1+cu130`, `transformers 5.17.0`, `unsloth 2026.12.5`, `peft 0.22.0`).
  - 문항 `q000` (*"어떤 방법으로 법률 개정에 따른 위임된 조항을 규제하고자 했어"*) 실행 결과, 학습 직후 평가 실행(`eval-p4k-300-ck2-a100`, A100) 저장 답과 **글자 단위 100% 일치** 확인.

### 2.3 데이터 분할 · 원문 판정 기준 · 검수 현황
- **문서 단위(`doc_id`) 분할 (중복 0건):** Train **2,065** / Dev **258** / Final **258** 문서
- **원문 판정 기준 (3개):** [`docs/03-eval-and-rubric.md`](docs/03-eval-and-rubric.md)
  - `R-1`: 기준 답의 핵심 절차·조건·수치 포함률
  - `R-2`: `evidence_quote`의 제공 원문 지문 일치 여부
  - `R-3`: 지정 JSON 스키마 유효성 및 간결성
- **골든셋 검수 및 판정 구분:**
  - **기준 답 검수:** AI 1차 + 수행자 Admin 2차 검수 완료 — **Dev 60/60** (부적합 6건 제외 → 유효 **54문항**), **Final 60/60** (부적합 4건 제외 → 유효 **56문항**)
  - **모델 답 판정:** 위와 **100% 동일한 문항**(Dev 54/54, Final 56/56)에 대해 자동 채점 + AI 원문 대조(Final 56문항 · 대표 24문항) 수행 *(수행자 직접 모델 답 확인 칸은 미기재 상태로 투명 구분)*

### 2.4 학습 전후 비교표 (STEP 4 & STEP 5)

#### ① STEP 4 — 개발 문항 지정 원문 비교 (`gold_dev_v1.3`, 54문항, A100, 동일 프롬프트·생성 설정)
| 지표 | Base (`Qwen3-14B`) | 제출 SFT (`p4k-300-s180`) | 차이 (95% 구간) |
|---|---:|---:|---|
| **R-1 (절차·조건·수치)** | **0.898** | 0.738 | -0.160 (-0.243 ~ -0.081) |
| **R-1 중 수치만** | **0.682** | 0.352 | -0.330 |
| **R-2 (원문 인용 일치)** | 0.593 | **0.796** | **+0.204 (+0.074 ~ +0.352)** |
| **R-2 (공백 무시)** | 0.722 | **0.796** | +0.074 |
| **JSON 형식 통과** | 54/54 | 54/54 | 동일 (호출 실패 0건) |

#### ② STEP 5 — 최종 문항 검색 지문 비교 (`step5-gold-final-v2`, 56문항, 질문당 1회 BM25 Top-3 검색·동일 지문 순서)
| 지표 (유효 56문항) | Base (`Qwen3-14B`) | 제출 SFT (`p4k-300-s180`) | 차이 (95% 구간) |
|---|---:|---:|---|
| **R-1 (절차·조건·수치)** | **0.695** | 0.596 | -0.100 (-0.194 ~ -0.006) |
| **맞힌 수치** | **25/63** | 15/63 | -10 |
| **R-2 (원문 인용 일치)** | 0.393 | **0.571** | **+0.179 (+0.036 ~ +0.321)** |
| **R-2 (공백 무시)** | 0.500 | **0.589** | +0.089 (-0.036 ~ +0.214) |
| **JSON 형식 통과** | 51/56 | **53/56** | **+2** (호출 실패 0건) |

- **누수 투명 병기:** Final 56문항 중 다른 Train 문서에 정답 단서가 존재하는 **6문항을 제외한 50문항**에서도 `R-1 0.747 → 0.637`, `R-2 0.440 → 0.620`으로 방향이 동일합니다.
- **정직한 분석 & 향후 개선 인사이트** (상세: [`docs/STEP5-최종평가.md`](docs/STEP5-최종평가.md), 전체 답변: [`docs/STEP5-전체답변.md`](docs/STEP5-전체답변.md)):
  1. SFT 후 **원문 그대로 인용(R-2 +17.9%p)**·**JSON 안정성(53/56)**·**응답 간결성**은 개선되었으나, 내용 정확도(R-1)는 Base 대비 하락했습니다.
  2. **근본 원인:** 학습 데이터 생성 시 120자 요약 절단으로 기업 공시 수치 보존이 손실되고, 학습 인용 길이가 49~56자로 짧아 인용이 핵심 근거 전에 끊기는 현상 및 PDF 꼬리글(`법제처 N 국가법령정보센터`) 혼입이 확인되었습니다.
  3. **개선 방향:** 원문 표·수치 보존형 청킹 및 지문 조립, 짧은 인용·꼬리글 제거 후 학습 데이터 재구축, LoRA 강도 완화(0.25x 스케일 검증에서 Dev R-1 `0.742` > Base `0.701` 확인)로 재학습할 계획입니다.

### 2.5 발표자료 및 팀원별 기여
- **발표자료 (12장 최종본):** [`docs/Project04_Presentation_FINAL.pptx`](docs/Project04_Presentation_FINAL.pptx) · 발표 대본: [`docs/presentation-v02-script.md`](docs/presentation-v02-script.md)
- **팀원별 기여 (KANT 8팀 · 1인 수행):**
  - **노영우:** 문제 정의 및 2-LLM 아키텍처 설계, 3종 데이터셋 정제·문서 단위 분할·골든셋 검수·선호쌍 구축, Colab A100 `Qwen3-14B` QLoRA SFT 학습·복원 검증·STEP 4/5 평가 분석, FastAPI RAG 게이트웨이 및 웹 QA 시연(`/qa`) 구현, Kotlin/Compose Android 온디바이스 앱(`Gemma 4 E2B`) 구현, Langfuse 추적 연동, 시연 영상 및 발표자료 작성 전 구간 수행

---

## 3. 게이트웨이 실행 (Docker / `uv`)

필요한 것: Docker (Windows는 Docker Desktop 또는 WSL에 설치한 Docker)

```bash
cp sources/apigateway-llm-server/.env.example sources/apigateway-llm-server/.env   # 이미 있으면 건너뜁니다
bash run.sh          # 이미지 빌드와 실행
bash run.sh logs     # 로그
bash run.sh down     # 종료
```

Windows 명령 프롬프트에서는 `run.bat`을 씁니다. 더블클릭하면 빌드하고 실행합니다.

```bat
run.bat
run.bat logs
run.bat down
```

검색 문서는 저장소 루트의 `data/`에 둡니다(`data/rag_chunks.jsonl`, `data/place_index/`). 이 폴더와 `.env`는 git에 올라가지 않습니다.

Docker 없이 실행하려면 Python 3.12 이상과 [uv](https://docs.astral.sh/uv/)가 필요합니다.

```bash
cd sources/apigateway-llm-server
uv sync
RAG_DATA_DIR=../../data uv run uvicorn main:app --host 127.0.0.1 --port 8090
```

`.env`에서 확인할 값:

| 변수 | 뜻 |
|---|---|
| `MODEL_DEPLOY_ENV` | `dev`면 `DEV_CENTRAL_LLM_*`, `prod`면 `PROD_CENTRAL_LLM_*`를 씁니다 |
| `PROD_CENTRAL_LLM_URL`, `_MODEL`, `_API_KEY` | OpenAI 호환 주소(`…/v1/chat/completions`), 모델 이름, 키 |
| `PROD_CENTRAL_LLM_CONTEXT_WINDOW` | 서버의 토큰 한도 (예: `4096`) |
| `RAG_DATA_DIR` | Docker 없이 실행할 때 검색 문서 폴더. Docker는 `data/`를 씁니다 |
| `LANGFUSE_HOST`, `_PUBLIC_KEY`, `_SECRET_KEY`, `_PROJECT_ID` | 질문별 처리 기록을 Langfuse로 보내고, QA 답변에 그 기록의 링크를 보여 줍니다 |
| `TMAP_APP_KEY` | 장소와 경로 검색 |

`rag_chunks.jsonl`은 데이터셋 이용 조건 때문에 저장소에 없습니다. 없으면 서버는 켜지지만 문서 질문에 답할 수 없고 QA 화면의 예시 질문도 나오지 않습니다. 예시 질문은 지금 데이터에서 근거가 검색되는 것만 보여 줍니다.

- **QA 시연 화면:** `http://localhost:8090/qa` *(로그인 기능이 없으니 외부에 공개된 주소로 실행하지 마세요.)*
- 화면을 고쳤다면 `sources/apigateway-llm-server/web` 폴더에서 `npm ci && npm run build`로 다시 빌드합니다.

### 주요 API 라우트 (`contracts/openapi-contract.yaml v2.8.0`)
| Method | Path | 역할 |
|---|---|---|
| `GET` | `/health` | 게이트웨이 상태 및 외부 연동·코퍼스 일관성 확인 |
| `GET` | `/central-llm` | 중앙 LLM 연결 상태 및 마지막 요청 결과 조회 |
| `GET` | `/api/v1/place-index` | 장소 카테고리 인덱스 조회 (`ETag` / 304) |
| `POST` | `/api/v1/route` | 출발지·도착지 경로 좌표·소요시간·도착지 POI 조회 |
| `POST` | `/api/v1/prefetch` | Zero-PII(`extra="forbid"`) 목적지 원문 프리페치 + 연관 질문(최대 3) |
| `POST` | `/api/v1/qa` | Zero-PII(`extra="forbid"`) BM25 RAG + `Qwen3-14B` JSON 정제 응답 + 근거 링크 |
| `POST` | `/api/v1/llm/fallback` | 단말 추론 실패 시 70자 구어체 폴백 생성 |
| `POST` | `/api/v1/trace-event` | 단말 처리 단계 Span 이벤트 수집 (허용 속성만 저장·마스킹) |
| `GET` | `/api/qa/examples` | 현재 코퍼스에서 근거가 검색되는 대표 예시 질문 목록 |
| `GET` | `/api/qa/progress` | `trace_id`별 처리 단계 실시간 조회 |
| `GET` | `/qa` | 문서 QA 시연 웹 화면 (React SPA) |

---

## 4. Android 앱 실행 (에뮬레이터)

필요한 것: Android Studio, JDK 17, Android SDK 35

1. PC에서 게이트웨이를 실행합니다(`8090` 포트).
2. PC에 [Ollama](https://ollama.com)를 설치하고 `ollama pull gemma4:e2b`를 실행합니다.
3. Android Studio에서 `sources/gemma4-ondevice-app` 폴더를 엽니다.
4. Build Variants에서 `:app`을 **`devEmulatorDebug`**로 고릅니다.
5. 에뮬레이터를 켜고 Run을 누릅니다.

에뮬레이터는 `10.0.2.2`로 PC의 게이트웨이(`8090`)와 Ollama(`11434`)에 연결합니다. 주소는 빌드할 때 환경변수 `APP_GATEWAY_URL`, `APP_OLLAMA_URL`에서 읽고, 없으면 `gradle.properties`의 값을 씁니다. `http` 주소는 `10.0.2.2`만 허용되고, 다른 서버는 `https`여야 합니다.

```bash
cd sources/gemma4-ondevice-app
./gradlew assembleDevEmulatorDebug     # 명령줄 빌드
```

---

## 5. 데이터 출처

[finance-legal-mrc](https://huggingface.co/datasets/shchoice/finance-legal-mrc) (CC BY-SA 4.0), [KoRAG](https://huggingface.co/datasets/LDCC/korag), [FinDartBench](https://huggingface.co/datasets/davidkim205/FinDartBench) (CC BY-NC 4.0). 앱의 오프라인 답변 파일에는 이 데이터에서 만든 짧은 글이 들어 있습니다.
