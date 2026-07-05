$ErrorActionPreference = "Stop"

Set-Location "D:\Ki-9\ThiGiacMayTinh\OnlineProctoring"
$env:PYTHONUNBUFFERED = "1"

$logDir = "runs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logPath = Join-Path $logDir "resume_training_proctor_plus_data2_960_console.log"

"==== Resume training started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ====" | Tee-Object -FilePath $logPath -Append
".\.venv\Scripts\yolo.exe detect train resume=True model=runs\detect\proctor_plus_data2_960\weights\last.pt workers=0" | Tee-Object -FilePath $logPath -Append

& ".\.venv\Scripts\yolo.exe" detect train resume=True model="runs\detect\proctor_plus_data2_960\weights\last.pt" workers=0 2>&1 |
  Tee-Object -FilePath $logPath -Append

"==== Resume training finished $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ====" | Tee-Object -FilePath $logPath -Append
