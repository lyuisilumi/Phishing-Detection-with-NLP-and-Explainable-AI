# ========================================
Write-Output "Iniciando Treinamento dos Modelos Transformers"
Write-Output "========================================"

$python_exe = ".\.venv\Scripts\python.exe"

Write-Output ""
Write-Output "[1/4] === DistilBERT Texto ==="
& $python_exe Src/transformers/distilbert/texto/train_distilbert.py 2>&1 | Tee-Object -Append "resultados_modelos_transformers.txt"

Write-Output ""
Write-Output "[2/4] === DistilBERT Engenharia Social ==="
& $python_exe Src/transformers/distilbert/engenharia/train_distilbert_social.py 2>&1 | Tee-Object -Append "resultados_modelos_transformers.txt"

Write-Output ""
Write-Output "[3/4] === RoBERTa Texto ==="
& $python_exe Src/transformers/roberta/texto/roberta_baseline/train_roberta.py 2>&1 | Tee-Object -Append "resultados_modelos_transformers.txt"

Write-Output ""
Write-Output "[4/4] === RoBERTa Engenharia Social ==="
& $python_exe Src/transformers/roberta/engenharia/roberta_multitask/train_roberta_mt.py 2>&1 | Tee-Object -Append "resultados_modelos_transformers.txt"

Write-Output "========================================"
Write-Output "Todos os modelos Transformers finalizados!"
Write-Output "Resultados salvos em: C:\Users\lyuis\Desktop\TCC\email_phishing\resultados_modelos_transformers.txt"
