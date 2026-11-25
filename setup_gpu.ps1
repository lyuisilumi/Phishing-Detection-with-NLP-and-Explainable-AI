Write-Output "========================================"
Write-Output "1. Instalando Python 3.10 (para suporte a GPU)..."
Write-Output "========================================"
winget install -e --id Python.Python.3.10 --accept-source-agreements --accept-package-agreements --silent

Write-Output "`n========================================"
Write-Output "2. Removendo ambiente virtual antigo..."
Write-Output "========================================"
if (Test-Path .venv) {
    Remove-Item -Recurse -Force .venv
}

Write-Output "`n========================================"
Write-Output "3. Criando novo ambiente virtual com Python 3.10..."
Write-Output "========================================"
py -3.10 -m venv .venv

Write-Output "`n========================================"
Write-Output "4. Atualizando pip..."
Write-Output "========================================"
.\.venv\Scripts\python.exe -m pip install --upgrade pip

Write-Output "`n========================================"
Write-Output "5. Instalando dependencias (forçando TensorFlow 2.10.0)..."
Write-Output "========================================"
# Remove o tensorflow padrao do requirements
Get-Content requirements.txt | Where-Object { $_ -notmatch 'tensorflow' } | Set-Content requirements_tmp.txt
.\.venv\Scripts\python.exe -m pip install -r requirements_tmp.txt
.\.venv\Scripts\python.exe -m pip install tensorflow==2.10.0
Remove-Item requirements_tmp.txt

Write-Output "`n========================================"
Write-Output "6. Iniciando o Treinamento dos Modelos de Deep Learning!"
Write-Output "========================================"
.\run_dl_models.ps1
