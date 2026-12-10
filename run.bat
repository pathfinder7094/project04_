@echo off
rem Gateway run script for Windows: run.bat [build|up|down|logs|status]  (default: up)
rem Uses Docker Desktop when it is running, otherwise the Docker installed in WSL.
setlocal
cd /d "%~dp0"

set "ACTION=%~1"
if "%ACTION%"=="" set "ACTION=up"

set "DC=docker compose"
docker info >nul 2>nul
if errorlevel 1 set "DC=wsl docker compose"

if /i "%ACTION%"=="up" goto up
if /i "%ACTION%"=="build" goto build
if /i "%ACTION%"=="down" goto down
if /i "%ACTION%"=="logs" goto logs
if /i "%ACTION%"=="status" goto status
echo Usage: run.bat [build^|up^|down^|logs^|status]
exit /b 2

:up
if not exist "sources\apigateway-llm-server\.env" goto noenv
if not exist "data\rag_chunks.jsonl" echo WARNING: data\rag_chunks.jsonl is missing. Document questions cannot be answered.
%DC% up -d --build --wait
if errorlevel 1 goto failed
echo.
echo QA page: http://localhost:8090/qa
goto finish

:build
%DC% build
exit /b %errorlevel%

:down
%DC% down
exit /b %errorlevel%

:logs
%DC% logs -f gateway
exit /b %errorlevel%

:status
%DC% ps
exit /b %errorlevel%

:noenv
echo ERROR: sources\apigateway-llm-server\.env is missing. Copy .env.example to .env and fill in the values.
if "%~1"=="" pause
exit /b 1

:failed
echo ERROR: the gateway did not start. Check that Docker is running, then see: run.bat logs
if "%~1"=="" pause
exit /b 1

:finish
if "%~1"=="" pause
exit /b 0
