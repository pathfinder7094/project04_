#!/usr/bin/env bash
# 게이트웨이 실행 스크립트: bash run.sh [build|up|down|logs|status]  (기본 up)
set -euo pipefail
cd "$(dirname "$0")"
ENV_FILE=sources/apigateway-llm-server/.env

case "${1:-up}" in
  build) docker compose build ;;
  up)
    [ -f "$ENV_FILE" ] || { echo "$ENV_FILE 이 없습니다. .env.example을 복사해 값을 채우세요."; exit 1; }
    [ -f data/rag_chunks.jsonl ] || echo "주의: data/rag_chunks.jsonl이 없어 문서 질문에 답할 수 없습니다."
    docker compose up -d --build --wait
    echo "QA 화면: http://localhost:8090/qa"
    ;;
  down) docker compose down ;;
  logs) docker compose logs -f gateway ;;
  status) docker compose ps ;;
  *) echo "사용법: bash run.sh [build|up|down|logs|status]"; exit 2 ;;
esac
