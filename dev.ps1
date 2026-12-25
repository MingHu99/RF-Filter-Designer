<#
.SYNOPSIS
  One-click development launcher for RF Filter Designer (Backend FastAPI + Frontend Vite).
.DESCRIPTION
  Starts the Python 3.12 backend (port 8000) and React Vite frontend (port 5173)
  together, watches backend/app and bridge_em for Python changes without triggering
  uvicorn's Windows CTRL_C_EVENT console broadcast (which would otherwise kill Vite
  and this script), and cleanly terminates both process trees on Ctrl+C.
#>

$ErrorActionPreference = "Stop"
$ScriptPath = [System.IO.Path]::GetFullPath($MyInvocation.MyCommand.Path)
$RootDir = Split-Path -Parent $ScriptPath
$BackendDir = Join-Path $RootDir "backend"
$FrontendDir = Join-Path $RootDir "frontend"
$WatchDirs = @(
    (Join-Path $BackendDir "app"),
    (Join-Path $RootDir "bridge_em")
)

function Get-LauncherLockPath {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($ScriptPath.ToLowerInvariant())
        $hash = ([System.BitConverter]::ToString($sha.ComputeHash($bytes)) -replace '-', '').Substring(0, 12).ToLowerInvariant()
    }
    finally {
        $sha.Dispose()
    }
    return (Join-Path ([System.IO.Path]::GetTempPath()) "rf-filter-dev-launcher-$hash.lock")
}

$LockPath = Get-LauncherLockPath
$InstanceToken = "$PID|$([guid]::NewGuid().ToString('N'))"

function Test-IsActiveLauncherOwner {
    try {
        if (-not (Test-Path -LiteralPath $LockPath)) { return $false }
        $raw = (Get-Content -LiteralPath $LockPath -Raw -ErrorAction SilentlyContinue)
        if ($null -eq $raw) { return $false }
        return ($raw.Trim() -eq $InstanceToken)
    }
    catch {
        return $false
    }
}

function Write-LauncherLock {
    Set-Content -LiteralPath $LockPath -Value $InstanceToken -Encoding UTF8 -NoNewline
}

function Stop-ProcessTree {
    param([int]$ProcessId)
    if ($ProcessId -le 0) { return }
    try {
        # /T terminates the specified process AND all child processes started by it
        & taskkill.exe /PID $ProcessId /T /F 2>$null | Out-Null
    }
    catch {
        Stop-Process -Id $ProcessId -Force -ErrorAction SilentlyContinue
    }
}

function Stop-ExistingDevLaunchers {
    # Prevent two dev.ps1 supervisors for THIS workspace from ping-pong killing each other's Vite/Uvicorn trees
    $protected = New-Object 'System.Collections.Generic.HashSet[int]'
    $curPid = $PID
    for ($depth = 0; $depth -lt 8 -and $curPid -gt 0; $depth++) {
        [void]$protected.Add($curPid)
        try {
            $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $curPid" -ErrorAction SilentlyContinue
            if ($proc -and $proc.ParentProcessId) {
                $curPid = [int]$proc.ParentProcessId
            }
            else {
                break
            }
        }
        catch {
            break
        }
    }

    # Read any previous owner PID from this workspace's lockfile before claiming ownership
    $previousOwnerPid = 0
    try {
        if (Test-Path -LiteralPath $LockPath) {
            $prevRaw = (Get-Content -LiteralPath $LockPath -Raw -ErrorAction SilentlyContinue)
            if ($prevRaw) {
                $parts = $prevRaw.Trim().Split('|')
                if ($parts.Length -ge 1) {
                    [void][int]::TryParse($parts[0], [ref]$previousOwnerPid)
                }
            }
        }
    }
    catch {
        $previousOwnerPid = 0
    }

    # Claim workspace ownership immediately so any older interactive/relative dev.ps1 yields on its next tick
    Write-LauncherLock

    # Terminate any older non-interactive launcher explicitly invoking THIS exact resolved script path
    $escapedPath = [regex]::Escape($ScriptPath)
    $exactInvocationPattern = "(?i)(?:(?:^|\s)-File\s+|(?:^|[;&|""'\s])[&.]\s*)['""]?$escapedPath['""]?(?:['""]?(?:\s|$))"
    try {
        $others = Get-CimInstance Win32_Process -Filter "Name='powershell.exe' OR Name='pwsh.exe'" -ErrorAction SilentlyContinue | Where-Object {
            ($_.CommandLine) -and
            ($_.CommandLine -match $exactInvocationPattern) -and
            (-not $protected.Contains([int]$_.ProcessId))
        }
        foreach ($o in $others) {
            Write-Host "[RF Filter Designer] Stopping previous dev.ps1 launcher PID $($o.ProcessId)..." -ForegroundColor DarkYellow
            Stop-ProcessTree -ProcessId ([int]$o.ProcessId)
        }
    }
    catch {
        # Ignore CIM query failures on restricted shells
    }

    # If an older interactive/relative launcher recorded in the workspace lockfile is still running,
    # wait up to 2.2s for it to observe the updated lock token and release ports 8000/5173 cleanly
    if ($previousOwnerPid -gt 0 -and -not $protected.Contains($previousOwnerPid)) {
        $prevProc = Get-Process -Id $previousOwnerPid -ErrorAction SilentlyContinue
        if ($prevProc -and ($prevProc.ProcessName -match '^(powershell|pwsh)$')) {
            Write-Host "[RF Filter Designer] Signaled previous workspace launcher PID $previousOwnerPid to yield..." -ForegroundColor DarkYellow
            for ($waitStep = 0; $waitStep -lt 11; $waitStep++) {
                Start-Sleep -Milliseconds 200
                if (-not (Test-IsActiveLauncherOwner)) { break }
                $stillAlive = Get-Process -Id $previousOwnerPid -ErrorAction SilentlyContinue
                if (-not $stillAlive) { break }
                if ((Test-TcpPortFree -Port 5173) -and (Test-TcpPortFree -Port 8000)) { break }
            }
        }
    }
}

function Test-TcpPortFree {
    param([int]$Port)
    # Pure .NET ExclusiveAddressUse bind probe (~5 ms, 500x faster than Get-NetTCPConnection WMI)
    foreach ($addr in @([System.Net.IPAddress]::Loopback, [System.Net.IPAddress]::Any)) {
        $listener = $null
        try {
            $listener = New-Object System.Net.Sockets.TcpListener($addr, $Port)
            $listener.Server.ExclusiveAddressUse = $true
            $listener.Start()
        }
        catch {
            return $false
        }
        finally {
            if ($listener) { try { $listener.Stop() } catch {} }
        }
    }
    return $true
}

function Get-TcpListenerPids {
    param([int[]]$Ports)
    $result = @{}
    foreach ($p in $Ports) { $result[$p] = New-Object 'System.Collections.Generic.HashSet[int]' }
    try {
        $lines = & netstat.exe -ano -p TCP 2>$null
        foreach ($line in $lines) {
            if ($line -match '^\s*TCP\s+\S+:(\d+)\s+\S+\s+LISTENING\s+(\d+)\s*$') {
                $portNum = [int]$matches[1]
                if ($result.ContainsKey($portNum)) {
                    [void]$result[$portNum].Add([int]$matches[2])
                }
            }
        }
    }
    catch {}
    return $result
}

function Stop-PortListeners {
    param([int[]]$Ports)
    $busyPorts = @($Ports | Where-Object { -not (Test-TcpPortFree -Port $_) })
    if ($busyPorts.Count -eq 0) { return }
    $pidMap = Get-TcpListenerPids -Ports $busyPorts
    foreach ($p in $busyPorts) {
        foreach ($ownerPid in $pidMap[$p]) {
            if ($ownerPid -gt 0 -and $ownerPid -ne $PID) {
                $procObj = Get-Process -Id $ownerPid -ErrorAction SilentlyContinue
                $pname = if ($procObj) { $procObj.ProcessName.ToLowerInvariant() } else { "" }
                # Only stop stale dev/backend processes belonging to this app (never kill external tools like FlClashCore)
                if ($pname -match '^(python|pythonw|uvicorn|node|rf-filter-backend)$') {
                    Write-Host "[RF Filter Designer] Cleaning stale listener PID $ownerPid ($pname) on port $p..." -ForegroundColor DarkYellow
                    Stop-ProcessTree -ProcessId $ownerPid
                }
                else {
                    Write-Host "[RF Filter Designer] Port $p is held by external process '$pname' (PID $ownerPid); leaving it untouched." -ForegroundColor DarkYellow
                }
            }
        }
    }
}

function Resolve-FreeBackendPort {
    param([int]$PreferredPort = 8000)
    foreach ($cand in @($PreferredPort) + (8001..8020) + (18420..18440)) {
        if (Test-TcpPortFree -Port $cand) {
            return $cand
        }
    }
    return $PreferredPort
}

function Get-BackendWatchFingerprint {
    $parts = New-Object System.Collections.Generic.List[string]
    foreach ($dir in $WatchDirs) {
        if (-not (Test-Path $dir)) { continue }
        $files = Get-ChildItem -Path $dir -Recurse -File -Filter "*.py" -ErrorAction SilentlyContinue
        foreach ($f in $files) {
            $parts.Add("$($f.FullName)|$($f.LastWriteTimeUtc.Ticks)|$($f.Length)")
        }
    }
    $parts.Sort()
    return ($parts -join "`n")
}

function Start-BackendProc {
    param([int]$Port = 8000)
    if (-not (Test-IsActiveLauncherOwner)) { return $null }
    # Run uvicorn WITHOUT --reload on Windows because uvicorn's BaseReload.restart()
    # calls os.kill(pid, signal.CTRL_C_EVENT), which broadcasts Ctrl+C to every process
    # in this console (killing both pnpm/Vite and dev.ps1). Instead, dev.ps1 watches
    # backend/app and bridge_em directly and restarts only the backend process tree.
    $venvPython = Join-Path $BackendDir ".venv\Scripts\python.exe"
    if (Test-Path $venvPython) {
        return Start-Process -FilePath $venvPython `
            -ArgumentList @(
                "-m", "uvicorn", "app.main:app",
                "--host", "127.0.0.1",
                "--port", "$Port"
            ) `
            -WorkingDirectory $BackendDir `
            -NoNewWindow -PassThru
    }
    return Start-Process -FilePath "uv" `
        -ArgumentList @(
            "run", "uvicorn", "app.main:app",
            "--host", "127.0.0.1",
            "--port", "$Port"
        ) `
        -WorkingDirectory $BackendDir `
        -NoNewWindow -PassThru
}

function Start-FrontendProc {
    if (-not (Test-IsActiveLauncherOwner)) { return $null }
    # On Windows, `pnpm` resolves to pnpm.ps1/.cmd which Start-Process cannot exec directly.
    return Start-Process -FilePath "cmd.exe" `
        -ArgumentList @("/c", "pnpm", "dev") `
        -WorkingDirectory $FrontendDir `
        -NoNewWindow -PassThru
}

$backendProc = $null
$frontendProc = $null
$backendPort = 8000
$superseded = $false

try {
    Stop-ExistingDevLaunchers
    if (-not (Test-IsActiveLauncherOwner)) {
        $superseded = $true
        return
    }
    Stop-PortListeners -Ports @(8000, 5173)

    if (-not (Test-IsActiveLauncherOwner)) {
        $superseded = $true
        return
    }
    $backendPort = Resolve-FreeBackendPort -PreferredPort 8000
    $env:VITE_BACKEND_PORT = "$backendPort"
    if ($backendPort -ne 8000) {
        Write-Host "[RF Filter Designer] Port 8000 is occupied by an external process; auto-switching Backend to http://127.0.0.1:$backendPort (Vite proxy updated automatically)." -ForegroundColor Yellow
    }
    Write-Host "[RF Filter Designer] Starting Backend (http://127.0.0.1:$backendPort)..." -ForegroundColor Cyan
    $lastBackendFp = Get-BackendWatchFingerprint
    $backendProc = Start-BackendProc -Port $backendPort
    if (-not $backendProc) {
        $superseded = $true
        return
    }

    Start-Sleep -Seconds 1

    if (-not (Test-IsActiveLauncherOwner)) {
        $superseded = $true
        return
    }
    Write-Host "[RF Filter Designer] Starting Frontend (http://localhost:5173)..." -ForegroundColor Cyan
    $frontendProc = Start-FrontendProc
    if (-not $frontendProc) {
        $superseded = $true
        return
    }

    Write-Host "[RF Filter Designer] Running at http://localhost:5173 (Press Ctrl+C to stop both)." -ForegroundColor Green

    $waitingForFixAfterCrash = $false
    while ($true) {
        Start-Sleep -Milliseconds 600

        if (-not (Test-IsActiveLauncherOwner)) {
            $superseded = $true
            Write-Host "[RF Filter Designer] Newer dev.ps1 instance took ownership; exiting this launcher cleanly." -ForegroundColor DarkYellow
            break
        }

        $currentFp = Get-BackendWatchFingerprint
        if ($currentFp -ne $lastBackendFp) {
            # Brief debounce so multi-file edits trigger a single clean backend restart
            Start-Sleep -Milliseconds 350
            if (-not (Test-IsActiveLauncherOwner)) {
                $superseded = $true
                break
            }
            $lastBackendFp = Get-BackendWatchFingerprint
            $waitingForFixAfterCrash = $false
            Write-Host "[RF Filter Designer] Python file change detected; reloading backend only (frontend stays alive)..." -ForegroundColor Cyan
            if ($backendProc -and -not $backendProc.HasExited) {
                Stop-ProcessTree -ProcessId $backendProc.Id
            }
            Stop-PortListeners -Ports @($backendPort)
            Start-Sleep -Milliseconds 250
            if (-not (Test-IsActiveLauncherOwner)) {
                $superseded = $true
                break
            }
            $backendProc = Start-BackendProc -Port $backendPort
            if (-not $backendProc) {
                $superseded = $true
                break
            }
        }
        elseif ($backendProc -and $backendProc.HasExited -and -not $waitingForFixAfterCrash) {
            if (-not (Test-IsActiveLauncherOwner)) {
                $superseded = $true
                break
            }
            Write-Host "[RF Filter Designer] Backend exited (code $($backendProc.ExitCode)); retrying once without touching frontend..." -ForegroundColor Yellow
            Stop-PortListeners -Ports @($backendPort)
            Start-Sleep -Milliseconds 1200
            if (-not (Test-IsActiveLauncherOwner)) {
                $superseded = $true
                break
            }
            $backendProc = Start-BackendProc -Port $backendPort
            if (-not $backendProc) {
                $superseded = $true
                break
            }
            Start-Sleep -Milliseconds 800
            if ($backendProc.HasExited) {
                Write-Host "[RF Filter Designer] Backend failed to start; waiting for next .py edit (frontend stays alive)." -ForegroundColor Red
                $waitingForFixAfterCrash = $true
            }
        }

        if ($frontendProc -and $frontendProc.HasExited) {
            if (-not (Test-IsActiveLauncherOwner)) {
                $superseded = $true
                break
            }
            Write-Host "[RF Filter Designer] Frontend exited (code $($frontendProc.ExitCode)); restarting frontend..." -ForegroundColor Yellow
            Stop-PortListeners -Ports @(5173)
            Start-Sleep -Milliseconds 800
            if (-not (Test-IsActiveLauncherOwner)) {
                $superseded = $true
                break
            }
            $frontendProc = Start-FrontendProc
            if (-not $frontendProc) {
                $superseded = $true
                break
            }
        }
    }
}
finally {
    if ($superseded) {
        Write-Host "`n[RF Filter Designer] Releasing superseded launcher's own child trees (keeping ports for newer instance)..." -ForegroundColor DarkYellow
        if ($frontendProc -and -not $frontendProc.HasExited) { Stop-ProcessTree -ProcessId $frontendProc.Id }
        if ($backendProc -and -not $backendProc.HasExited) { Stop-ProcessTree -ProcessId $backendProc.Id }
        Write-Host "[RF Filter Designer] Superseded launcher exited cleanly." -ForegroundColor DarkYellow
    }
    else {
        Write-Host "`n[RF Filter Designer] Shutting down service process trees..." -ForegroundColor Yellow
        if ($frontendProc) { Stop-ProcessTree -ProcessId $frontendProc.Id }
        if ($backendProc) { Stop-ProcessTree -ProcessId $backendProc.Id }
        Stop-PortListeners -Ports @($backendPort, 5173)
        if (Test-IsActiveLauncherOwner) {
            Remove-Item -LiteralPath $LockPath -Force -ErrorAction SilentlyContinue
        }
        Write-Host "[RF Filter Designer] Stopped." -ForegroundColor Yellow
    }
}
