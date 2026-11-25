# =============================================================================
# Script de Inicializacao da Demonstracao Web do TCC (PhishGuard XAI)
# Inicia o Back-end FastAPI (porta 8000) e o Front-end React/Vite (porta 5173)
# =============================================================================

$rootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $rootDir

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Iniciando Ambiente de Demonstracao - PhishGuard XAI     " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

$pythonExe = Join-Path $rootDir ".venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    $pythonExe = "python"
}

Write-Host ""
Write-Host "[1/2] Iniciando Servidor Back-end FastAPI (http://127.0.0.1:8000)..." -ForegroundColor Yellow
Start-Process powershell -WorkingDirectory $rootDir -ArgumentList "-NoExit", "-Command", ".\.venv\Scripts\python.exe Src/api.py"

Write-Host "[2/2] Iniciando Aplicacao Front-end React + Tailwind (http://localhost:5173)..." -ForegroundColor Green
Set-Location (Join-Path $rootDir "frontend")
npm run dev
