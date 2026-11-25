$output_file = "C:\Users\lyuis\Desktop\TCC\email_phishing\resultados_modelos_dl.txt"

Write-Output "========================================" | Tee-Object -FilePath $output_file
Write-Output "Iniciando Treinamento dos Modelos de Deep Learning" | Tee-Object -FilePath $output_file -Append
Write-Output "========================================" | Tee-Object -FilePath $output_file -Append

$python_exe = ".\.venv\Scripts\python.exe"

Write-Output "`n[1/4] === BiLSTM Texto ===" | Tee-Object -FilePath $output_file -Append
& $python_exe Src/deep_learning/bilstm/texto/train_bilstm.py 2>&1 | Tee-Object -FilePath $output_file -Append

Write-Output "`n[2/4] === BiLSTM Engenharia (Social) ===" | Tee-Object -FilePath $output_file -Append
& $python_exe Src/deep_learning/bilstm/engenharia/train_bilstm_social.py 2>&1 | Tee-Object -FilePath $output_file -Append

Write-Output "`n[3/4] === LSTM Texto ===" | Tee-Object -FilePath $output_file -Append
& $python_exe Src/deep_learning/lstm/texto/train_lstm.py 2>&1 | Tee-Object -FilePath $output_file -Append

Write-Output "`n[4/4] === LSTM Engenharia (Social) ===" | Tee-Object -FilePath $output_file -Append
& $python_exe Src/deep_learning/lstm/engenharia/train_lstm_social.py 2>&1 | Tee-Object -FilePath $output_file -Append

Write-Output "`n========================================" | Tee-Object -FilePath $output_file -Append
Write-Output "Todos os modelos finalizados!" | Tee-Object -FilePath $output_file -Append
Write-Output "Resultados salvos em: $output_file" | Tee-Object -FilePath $output_file -Append
