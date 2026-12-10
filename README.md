# project04_

금융·법률·기업 공시 문서에 답하는 2-LLM 하이브리드 질의응답 프로젝트입니다. 이 저장소에는 게이트웨이 서버와 Android 앱이 들어 있습니다.

| 폴더 | 내용 |
|---|---|
| `sources/apigateway-llm-server` | FastAPI 게이트웨이: RAG 검색, 중앙 LLM(Qwen3-14B) 호출, QA 시연 화면 |
| `sources/gemma4-ondevice-app` | Android 앱 (Kotlin, Jetpack Compose), 온디바이스 AI(Gemma 4 E2B) |
| `docker-compose.yml`, `run.sh`, `run.bat` | 게이트웨이 실행 설정과 실행 스크립트 |
| `contracts` | 앱과 게이트웨이가 함께 쓰는 API 계약과 JSON 스키마 |

## 1. 게이트웨이 실행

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

QA 시연 화면: http://localhost:8090/qa

로그인 기능이 없으니 외부에 공개된 주소로 실행하지 마세요.

화면을 고쳤다면 `web` 폴더에서 `npm ci && npm run build`로 다시 빌드합니다.

## 2. Android 앱 실행 (에뮬레이터)

필요한 것: Android Studio, JDK 17, Android SDK 35

1. PC에서 게이트웨이를 실행합니다(8090 포트).
2. PC에 [Ollama](https://ollama.com)를 설치하고 `ollama pull gemma4:e2b`를 실행합니다.
3. Android Studio에서 `sources/gemma4-ondevice-app` 폴더를 엽니다.
4. Build Variants에서 `:app`을 **`devEmulatorDebug`**로 고릅니다.
5. 에뮬레이터를 켜고 Run을 누릅니다.

에뮬레이터는 `10.0.2.2`로 PC의 게이트웨이(8090)와 Ollama(11434)에 연결합니다. 주소는 빌드할 때 환경변수 `APP_GATEWAY_URL`, `APP_OLLAMA_URL`에서 읽고, 없으면 `gradle.properties`의 값을 씁니다. `http` 주소는 `10.0.2.2`만 허용되고, 다른 서버는 `https`여야 합니다.

```bash
cd sources/gemma4-ondevice-app
./gradlew assembleDevEmulatorDebug     # 명령줄 빌드
```

## 데이터 출처

[finance-legal-mrc](https://huggingface.co/datasets/shchoice/finance-legal-mrc) (CC BY-SA 4.0), [KoRAG](https://huggingface.co/datasets/LDCC/korag), [FinDartBench](https://huggingface.co/datasets/davidkim205/FinDartBench) (CC BY-NC 4.0). 앱의 오프라인 답변 파일에는 이 데이터에서 만든 짧은 글이 들어 있습니다.
