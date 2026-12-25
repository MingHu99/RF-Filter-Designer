<#
.SYNOPSIS
    RF Filter Designer - Offline One-Click Desktop Launcher
.DESCRIPTION
    Serves the prebuilt static bundle (frontend/dist) directly from the FastAPI/Uvicorn backend
    on http://127.0.0.1:8000 with zero Node.js runtime required once frontend/dist is built or packaged.
    Run with -RebuildFrontend on a dev machine (with pnpm or npm) to prepare the offline static bundle first,
    or run with -CheckOnly to verify offline readiness without starting the server.
#>
param(
    [int]$Port = 8000,
    [switch]$RebuildFrontend,
    [switch]$NoBrowser,
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$DistIndex = Join-Path $Root "frontend\dist\index.html"
$BackendDir = Join-Path $Root "backend"
$VenvPython = Join-Path $BackendDir ".venv\Scripts\python.exe"
$Url = "http://127.0.0.1:$Port"

function Test-TcpPortBound {
    param([int]$TargetPort)
    $client = $null
    try {
        $client = New-Object System.Net.Sockets.TcpClient
        $ar = $client.BeginConnect("127.0.0.1", $TargetPort, $null, $null)
        if (-not $ar.AsyncWaitHandle.WaitOne(250, $false)) {
            return $false
        }
        $client.EndConnect($ar)
        return $true
    } catch {
        return $false
    } finally {
        if ($client) { $client.Dispose() }
    }
}

function Test-BackendHealth {
    param([string]$TargetUrl)
    try {
        $r = Invoke-WebRequest -Uri "$TargetUrl/api/health" -UseBasicParsing -TimeoutSec 2
        if ($r.StatusCode -ne 200) { return $false }
        $body = $r.Content | ConvertFrom-Json
        return ($body.status -eq "ok" -and $null -ne $body.benchmarks_loaded)
    } catch {
        return $false
    }
}

if ($RebuildFrontend -or (-not $CheckOnly -and -not (Test-Path $DistIndex))) {
    $pkgCmd = Get-Command pnpm -ErrorAction SilentlyContinue
    if (-not $pkgCmd) {
        $pkgCmd = Get-Command npm -ErrorAction SilentlyContinue
    }
    if (-not $pkgCmd) {
        throw "Offline static bundle '$DistIndex' not found and neither 'pnpm' nor 'npm' is installed on this machine. Build 'frontend/dist' once on a dev workstation (cd frontend; pnpm install; pnpm run build) and copy it into this directory for zero-Node offline deployment."
    }
    Write-Host "[Offline Launcher] Building static frontend bundle via $($pkgCmd.Name)..." -ForegroundColor Cyan
    Push-Location (Join-Path $Root "frontend")
    try {
        & $pkgCmd.Source run build
        if ($LASTEXITCODE -ne 0) { throw "Frontend build failed (exit $LASTEXITCODE)." }
    } finally {
        Pop-Location
    }
}

if ($CheckOnly) {
    $distOk = Test-Path $DistIndex
    $venvOk = Test-Path $VenvPython
    $liveOk = Test-BackendHealth -TargetUrl $Url
    $portBound = if ($liveOk) { $true } else { Test-TcpPortBound -TargetPort $Port }
    $portState = if ($liveOk) {
        "ALREADY RUNNING (RF Filter Designer)"
    } elseif ($portBound) {
        "PORT IN USE (OTHER PROCESS)"
    } else {
        "PORT IDLE"
    }
    Write-Host "[Offline Self-Check] frontend/dist/index.html : $(if ($distOk) { 'OK' } else { 'MISSING' })" -ForegroundColor $(if ($distOk) { 'Green' } else { 'Red' })
    Write-Host "[Offline Self-Check] backend/.venv python     : $(if ($venvOk) { 'OK' } else { 'MISSING' })" -ForegroundColor $(if ($venvOk) { 'Green' } else { 'Red' })
    Write-Host "[Offline Self-Check] $Url/api/health : $portState" -ForegroundColor $(if ($portBound -and -not $liveOk) { 'Yellow' } else { 'Cyan' })
    if (-not ($distOk -and $venvOk)) {
        exit 1
    }
    exit 0
}

if (-not (Test-Path $VenvPython)) {
    throw "Backend Python venv not found at $VenvPython. Prepare it once with 'cd backend; uv sync'."
}

if (Test-BackendHealth -TargetUrl $Url) {
    Write-Host "[Offline Launcher] RF Filter Designer backend is already running at $Url." -ForegroundColor Yellow
    if (-not $NoBrowser) {
        Start-Process $Url
    }
    exit 0
}

if (Test-TcpPortBound -TargetPort $Port) {
    throw "Port 127.0.0.1:$Port is already in use by another process that did not pass /api/health. Stop that process or pass -Port <free_port>."
}

Write-Host "[Offline Launcher] Starting RF Filter Designer offline server at $Url ..." -ForegroundColor Green

Push-Location $BackendDir
try {
    if ($NoBrowser) {
        & $VenvPython -m uvicorn app.main:app --host 127.0.0.1 --port $Port
    } else {
        $proc = Start-Process -FilePath $VenvPython -ArgumentList @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$Port") -WorkingDirectory $BackendDir -NoNewWindow -PassThru
        try {
            $ready = $false
            for ($i = 0; $i -lt 30; $i++) {
                if ($proc.HasExited) { break }
                if (Test-BackendHealth -TargetUrl $Url) {
                    $ready = $true
                    break
                }
                Start-Sleep -Milliseconds 400
            }
            if ($ready) {
                Start-Process $Url
            } else {
                Write-Warning "[Offline Launcher] Backend did not report healthy on $Url within timeout."
            }
            $proc.WaitForExit()
        } finally {
            $prevEap = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            try {
                if (-not $proc.HasExited) {
                    cmd /c "taskkill /PID $($proc.Id) /T /F >nul 2>nul" | Out-Null
                }
            } finally {
                $ErrorActionPreference = $prevEap
            }
        }
    }
} finally {
    Pop-Location
}
