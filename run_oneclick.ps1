#!/usr/bin/env pwsh
# run_oneclick.ps1 — Pepper YOLO Detector 一键启动

$rootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $rootDir

# ── 1. 清理端口 ──
Write-Host "[INFO] check port 8765..."
try {
    $pid8765 = (netstat -ano | Select-String ":8765 ").ToString() -split '\s+' | Select-Object -Last 1
    if ($pid8765) { taskkill /f /pid $pid8765 2>$null; Write-Host "[INFO] killed PID=$pid8765" }
} catch {}

# ── 2. 找 Python ──
$py = $null
$candidates = @(
    Join-Path $rootDir ".venv\Scripts\python.exe"
)
foreach ($p in $candidates) {
    $resolved = Resolve-Path $p -ErrorAction SilentlyContinue
    if ($resolved) { $py = $resolved.Path; break }
}
if (-not $py) { $py = (Get-Command python -ErrorAction SilentlyContinue).Source }
if (-not $py) {
    Write-Host "[ERROR] Python not found"
    Write-Host "  Check paths in this script or activate venv manually, then run:"
    Write-Host "  streamlit run app.py --server.port 8501"
    Read-Host "Press Enter"
    exit 1
}
Write-Host "[OK] Python: $py"

Write-Host "="x50
Write-Host "  Pepper YOLO Detector - One Click Run"
Write-Host "="x50
Write-Host ""

# ── 3. 启动模型服务器 ──
Write-Host "[1/3] starting model server (port 8765)..."
$scriptPath = Join-Path $rootDir "scripts\start_server.py"
$serverJob = Start-Job -ScriptBlock { param($p, $s, $d) Set-Location $d; & $p $s } -ArgumentList $py, $scriptPath, $rootDir
Start-Sleep -Seconds 2

# ── 4. 等待就绪 ──
Write-Host "[2/3] waiting for model..."
$maxRetries = 30
for ($i = 1; $i -le $maxRetries; $i++) {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8765/health" -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
        $data = $resp.Content | ConvertFrom-Json
        if ($data.status -eq "ok") {
            Write-Host "[OK] model server ready ($($data.current_model))"
            break
        }
    } catch {
        Write-Host "[INFO] health check failed, retry $i/$maxRetries..."
        if ($i -eq $maxRetries) {
            Write-Host "[ERROR] start timeout"
            Stop-Job $serverJob
            Read-Host "Press Enter"
            exit 1
        }
        Start-Sleep -Seconds 2
    }
}

# ── 5. 启动 Streamlit ──
Write-Host "[3/3] starting Streamlit (http://localhost:8501)"
Write-Host ""
$env:STREAMLIT_SERVER_PORT = "8501"
& $py -m streamlit run (Join-Path $rootDir "app.py") --server.port 8501

# ── 清理 ──
Write-Host ""
Write-Host "closing model server..."
Stop-Job $serverJob -ErrorAction SilentlyContinue
Write-Host "done"
Read-Host "Press Enter"
