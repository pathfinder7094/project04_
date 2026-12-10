---
tags: [evaluation, rubric, project-04, sft]
updated: "2026-12-02"
owner: claude-orch
---

# 🧪 평가 기준서 및 실험 프로토콜 (`03-eval-and-rubric.md`)

> [과제 프로젝트04.md](../../project-04-ondevice-pre-simulate/requirements-review/과제%20프로젝트04.md)의 필수 평가표(STEP 1~6)와 2-LLM 온디바이스 확장 실험의 측정 기준을 정의한다.

---

## 1. 원문 기반 답변 판정 기준 (공통 필수 — 3개 기준, 최소 2개 이상 충족)

| 기준 ID | 판정 항목 | 충족 (`PASS`) 기준 | 미충족 (`FAIL`) 사례 |
|---|---|---|---|
| **R-1** | **핵심 절차·조건·수치 정확성** | 원문에 명시된 필수 절차(`action_steps`), 대상·기한·서류·수치·단위(`key_conditions`)가 누락·왜곡 없이 일치 | 신청 기한·필수 서류 누락, 단위(백만원/억원) 오기 |
| **R-2** | **원문 근거 충실도 (무환각)** | 원문에 없는 내용(일반 상식·추측)을 지어내지 않으며, `evidence_quote` 및 `citations`가 실제 원문과 일치 | 원문에 없는 기관·예외 조건 추가, 출처 불일치 |
| **R-3** | **정제 메시지 템플릿 준수** | 유효 JSON 스키마(`answer_summary`, `action_steps`, `key_conditions`, `evidence_quote`, `citations`)를 깨뜨리지 않고 반환 | JSON 파싱 실패, 필수 키 누락 |

---

## 2. 선호쌍 (Preference Pairs — 공통 필수 3쌍 이상, DPO는 선택)

- **작성 대상:** 반드시 **`Train` 분할 문서**에서만 추출 (Dev/Final 문서 절대 금지).
- **필수 기록 필드:** `pair_id`, `doc_id`, `domain_tag`, `question`, `context_excerpt`, `chosen`(선호 답변), `rejected`(비선호 답변), `evidence_sentence`(원문 근거 문장), `preference_reason`(선호 이유 — R-1/R-2/R-3 기준 명시).

---

## 3. 필수 평가 트랙 (중앙 `Qwen3-14B` Base vs SFT)

### STEP 4 — 개발 문항 지정 원문 비교 (`evaluation/dev/`)
- **통제 조건:** 검색 없이 개발 문항 전체($D$건)에 **동일 질문 + 지정 원문(`context`) + 동일 `PromptTemplate` + 동일 생성 설정**으로 `Qwen3-14B Base` vs `SFT` 실행 ($2D$건).
- **제출·복원 검증:** 비공개 HF Hub 브랜치에 LoRA 어댑터 + 수업 공통 토크나이저 업로드(**40자리 SHA 커밋 링크**) → **새 Colab**에서 복원해 1건 재현 답변 일치 확인 → 튜터 배포 요청.

### STEP 5 — 최종 평가 RAG 비교 (`evaluation/final/`)
- **통제 조건:** 학습 전 동결한 최종 문항 전체($N$건, **최소 20문항 이상, 권장 30문항 층화**)에 대해 **원본 단일 질문으로 1회만 검색**(Query Rewriting 미적용)한 지문을 **같은 순서**로 두 모델에 전달 ($2N$건).
- **층화 구성 권장:** `finance_legal_proc`(메인, 최소 20문항 단독 집계 가능) + `corporate_dart` / `legal_statute` 교차 도메인 집계 병기.
- **필수 집계 항목:** 전체 문항 수($N$), 모델별 응답 성공·호출 실패 건수, 직접 원문 대조 문항 수(분모 명시), 기준별(`R-1`~`R-3`) 충족률, 오류 유형 분류(**검색 실패 / 입력 절단 / 모델 해석 오류 / 호출 실패**).

---

## 4. 온디바이스 확장 트랙 (별도 분리 평가)

1. **한↔영 번역 SFT 검증 (`Gemma 4 E2B` Base vs SFT):**
   - **지표:** 핵심 엔티티(금액·기한·기관명·서류명) 보존율(%), 목표 언어 자연스러움, 출력 길이 준수율, Galaxy Z Flip 5 8GB RAM 기준 `TOTAL PSS` 및 추론 지연(ms).
2. **후속 질문 의도 기반 RAG 질의 고도화 (`Query Rewriting` Before vs After):**
   - **데이터:** `KoRAG` `noised_questions` + 후속 질문 테스트셋(동일 `Final` 분할 기준).
   - **지표:** 원본 노이즈 질문 vs 온디바이스 재작성 질의의 중앙 BM25 Top-K 원문 검색 적중률(Recall@K) 비교.
3. **70자 구어체 TTS 형식 준수율:**
   - **지표:** 특수기호(`**`, `#`, `|`) 0건, 70자 이내 완결 문장 비율(%).
