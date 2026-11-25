# =============================================================================
# Script para Encerrar a Demonstracao Web do TCC (PhishGuard XAI)
# Finaliza os processos nas portas 8000 (FastAPI) e 5173 (React/Vite)
# =============================================================================

Write-Host "Encerrando servidores PhishGuard XAI (portas 8000 e 5173)..." -ForegroundColor Yellow

$ports = @(8000, 5173)
foreach ($port in $ports) {
    $connections = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue
    if ($connections) {
        $pids = $connections | Select-Object -ExpandProperty OwningProcess -Unique
        foreach ($procId in $pids) {
            if ($procId -gt 0) {
                Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
                Write-Host "[OK] Processo na porta $port (PID: $procId) finalizado." -ForegroundColor Green
            }
        }
    } else {
        Write-Host "[INFO] Nenhum processo ativo encontrado na porta $port." -ForegroundColor DarkGray
    }
}

Write-Host "Servidores encerrados com sucesso!" -ForegroundColor Cyan
