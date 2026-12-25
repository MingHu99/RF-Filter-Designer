<#
.SYNOPSIS
    RF Filter Designer - One-Command Local Quality Assurance & CI Gate Runner
.DESCRIPTION
    Chains frontend build (tsc -b && vite build), V7 UI semantic token & CSS gates,
    backend Ruff lint, backend pytest suite, offline launcher self-check, and optional
    Tauri Rust cargo check into a single reproducible verification command.
.PARAMETER Fast
    Run a fast smoke subset of pytest (offline static + phase0 + phase1) instead of the full suite.
.PARAMETER SkipFrontend
    Skip frontend build and V7 UI static gates.
.PARAMETER SkipBackend
    Skip backend Ruff lint and pytest.
.PARAMETER SkipCargo
    Skip optional Tauri Rust cargo check.
#>
param(
    [switch]$Fast,
    [switch]$SkipFrontend,
    [switch]$SkipBackend,
    [switch]$SkipCargo
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Results = New-Object System.Collections.Generic.List[object]
$TotalWatch = [System.Diagnostics.Stopwatch]::StartNew()

function Invoke-Step {
    param(
        [string]$Name,
        [scriptblock]$Action
    )
    Write-Host ""
    Write-Host "==> $Name" -ForegroundColor Cyan
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    try {
        & $Action
        $sw.Stop()
        $Results.Add([pscustomobject]@{
            Step   = $Name
            Status = "PASS"
            Time   = "{0:N1}s" -f $sw.Elapsed.TotalSeconds
        })
        Write-Host "[PASS] $Name ($("{0:N1}s" -f $sw.Elapsed.TotalSeconds))" -ForegroundColor Green
    } catch {
        $sw.Stop()
        $Results.Add([pscustomobject]@{
            Step   = $Name
            Status = "FAIL"
            Time   = "{0:N1}s" -f $sw.Elapsed.TotalSeconds
        })
        Write-Host "[FAIL] $Name : $_" -ForegroundColor Red
        throw
    }
}

Push-Location $Root
try {
    if (-not $SkipFrontend) {
        Invoke-Step "Frontend Unit Tests (vitest run)" {
            Push-Location (Join-Path $Root "frontend")
            try {
                & pnpm test
                if ($LASTEXITCODE -ne 0) { throw "pnpm test failed with exit code $LASTEXITCODE" }
            } finally {
                Pop-Location
            }
        }

        Invoke-Step "Frontend Build (tsc -b && vite build)" {
            Push-Location (Join-Path $Root "frontend")
            try {
                & pnpm run build
                if ($LASTEXITCODE -ne 0) { throw "pnpm run build failed with exit code $LASTEXITCODE" }
            } finally {
                Pop-Location
            }
        }

        Invoke-Step "V7 UI Semantic Token & CSS Static Gates" {
            $barePattern = '(bg-slate-|text-slate-|border-slate-|bg-[a-z]+-950|text-(cyan|amber|emerald|sky|rose|violet|indigo|slate)-(100|200|300)\b)'
            $tsFiles = Get-ChildItem -Path (Join-Path $Root "frontend\src") -Recurse -File |
                Where-Object { $_.Extension -in '.ts', '.tsx' }
            $bareHits = @()
            foreach ($f in $tsFiles) {
                $m = Select-String -Path $f.FullName -Pattern $barePattern -CaseSensitive -Encoding UTF8
                if ($m) { $bareHits += $m }
            }

            $cssFiles = Get-ChildItem -Path (Join-Path $Root "frontend\src") -Recurse -File |
                Where-Object { $_.Extension -eq '.css' }
            $importantCount = 0
            $importantFiles = @()
            foreach ($cf in $cssFiles) {
                $cssRaw = Get-Content -Path $cf.FullName -Raw -Encoding UTF8
                $cssNoComments = [regex]::Replace($cssRaw, '/\*[\s\S]*?\*/', '')
                $cnt = ([regex]::Matches($cssNoComments, '!important')).Count
                if ($cnt -gt 0) {
                    $importantCount += $cnt
                    $importantFiles += "$($cf.FullName) ($cnt)"
                }
            }
            $legacyResizeExists = Test-Path (Join-Path $Root "frontend\src\components\ui\ResizeHandle.tsx")

            Write-Host "  BARE_DARK_CLASSES=$($bareHits.Count)"
            Write-Host "  CSS_FILES_CHECKED=$($cssFiles.Count)"
            Write-Host "  CSS_IMPORTANT_DECLARATIONS=$importantCount"
            Write-Host "  LEGACY_RESIZE_HANDLE=$legacyResizeExists"

            if ($bareHits.Count -gt 0) {
                $bareHits | Select-Object -First 10 | ForEach-Object { Write-Host "  $_" -ForegroundColor Yellow }
                throw "Found $($bareHits.Count) bare dark-palette Tailwind class references."
            }
            if ($importantCount -gt 0) {
                $importantFiles | ForEach-Object { Write-Host "  $_" -ForegroundColor Yellow }
                throw "Found $importantCount CSS !important declarations across frontend/src/**/*.css."
            }
            if ($legacyResizeExists) {
                throw "Deprecated ResizeHandle.tsx exists (use SplitResizer.tsx)."
            }
        }
    }

    if (-not $SkipBackend) {
        Invoke-Step "Backend Ruff Lint (app, tests, run_server, bridge_em & packaging)" {
            Push-Location (Join-Path $Root "backend")
            try {
                & uv run ruff check app tests run_server.py ../bridge_em ../packaging
                if ($LASTEXITCODE -ne 0) { throw "ruff check failed with exit code $LASTEXITCODE" }
            } finally {
                Pop-Location
            }
        }

        $pytestLabel = if ($Fast) { "Backend Pytest Smoke Suite (-Fast)" } else { "Backend Full Pytest Suite" }
        Invoke-Step $pytestLabel {
            Push-Location (Join-Path $Root "backend")
            try {
                if ($Fast) {
                    & uv run pytest tests/test_offline_static.py tests/test_phase0.py tests/test_phase1.py -q
                } else {
                    & uv run pytest -q
                }
                if ($LASTEXITCODE -ne 0) { throw "pytest failed with exit code $LASTEXITCODE" }
            } finally {
                Pop-Location
            }
        }
    }

    if (-not $SkipFrontend -and -not $SkipBackend) {
        Invoke-Step "Offline Desktop Launcher Self-Check" {
            & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "start_offline.ps1") -CheckOnly
            if ($LASTEXITCODE -ne 0) { throw "start_offline.ps1 -CheckOnly failed with exit code $LASTEXITCODE" }
        }
    }

    if (-not $SkipCargo) {
        $userCargoHome = [Environment]::GetEnvironmentVariable("CARGO_HOME", "User")
        $userRustupHome = [Environment]::GetEnvironmentVariable("RUSTUP_HOME", "User")
        if ($userRustupHome -and -not $env:RUSTUP_HOME) { $env:RUSTUP_HOME = $userRustupHome }
        if ($userCargoHome -and -not $env:CARGO_HOME) { $env:CARGO_HOME = $userCargoHome }
        $cargoBinCandidates = @(
            if (-not [string]::IsNullOrWhiteSpace($env:CARGO_HOME)) { Join-Path $env:CARGO_HOME "bin" }
            if (-not [string]::IsNullOrWhiteSpace($env:RF_CARGO_BIN)) { $env:RF_CARGO_BIN }
            if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) { Join-Path $env:USERPROFILE ".cargo\bin" }
        ) | Where-Object { $_ -and (Test-Path (Join-Path $_ "cargo.exe")) }
        foreach ($cb in $cargoBinCandidates) {
            if ($env:Path -notlike "*$cb*") { $env:Path = "$cb;$env:Path" }
        }
        $cargoCmd = Get-Command cargo -ErrorAction SilentlyContinue
        if ($cargoCmd) {
            Invoke-Step "Tauri v2 Rust Cargo Check" {
                if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue) -or -not (Get-Command link.exe -ErrorAction SilentlyContinue)) {
                    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
                    if (Test-Path $vswhere) {
                        $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
                        $vcvars = if ($vsPath) { Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat" } else { $null }
                        if ($vcvars -and (Test-Path $vcvars)) {
                            $envDump = cmd /c "`"$vcvars`" >nul 2>&1 && set"
                            foreach ($line in $envDump) {
                                if ($line -match "^([^=]+)=(.*)$") {
                                    [Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
                                }
                            }
                        }
                    }
                }
                $localWinSdk = if ($env:RF_WINSDK_DIR) { $env:RF_WINSDK_DIR } else { "F:\Rust\winsdk" }
                if ((-not $env:WindowsSdkDir) -and (Test-Path (Join-Path $localWinSdk "x64\c\um\x64\kernel32.Lib"))) {
                    $sdkLib = "$(Join-Path $localWinSdk 'x64\c\um\x64');$(Join-Path $localWinSdk 'x64\c\ucrt\x64')"
                    $sdkBin = Get-ChildItem (Join-Path $localWinSdk "cpp\c\bin") -Recurse -Filter "rc.exe" -ErrorAction SilentlyContinue |
                        Where-Object { $_.Directory.Name -eq "x64" } |
                        Sort-Object FullName -Descending |
                        Select-Object -First 1 -ExpandProperty DirectoryName
                    $incBase = Join-Path $localWinSdk "cpp\c\Include"
                    $incVer = Get-ChildItem $incBase -Directory -ErrorAction SilentlyContinue |
                        Where-Object { $_.Name -match '^\d+\.\d+' } | Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
                    if (-not $incVer) { $incVer = $incBase }
                    $sdkInc = "$incVer\ucrt;$incVer\um;$incVer\shared;$incVer\winrt"
                    if ($env:LIB -notlike "*$localWinSdk*") { $env:LIB = "$sdkLib;$env:LIB" }
                    if ($env:INCLUDE -notlike "*$localWinSdk*") { $env:INCLUDE = "$sdkInc;$env:INCLUDE" }
                    if ($sdkBin -and (Test-Path (Join-Path $sdkBin "rc.exe"))) {
                        if ($env:Path -notlike "*$sdkBin*") { $env:Path = "$sdkBin;$env:Path" }
                        $env:RC = Join-Path $sdkBin "rc.exe"
                    }
                }
                foreach ($cb in $cargoBinCandidates) {
                    if ($env:Path -notlike "*$cb*") { $env:Path = "$cb;$env:Path" }
                }
                & $cargoCmd.Source check --manifest-path (Join-Path $Root "frontend\src-tauri\Cargo.toml")
                if ($LASTEXITCODE -ne 0) { throw "cargo check failed with exit code $LASTEXITCODE" }
            }
        } else {
            Write-Host ""
            Write-Host "[SKIP] Tauri v2 Rust Cargo Check: 'cargo' not found in PATH (covered by GitHub Actions tauri-rust-check)." -ForegroundColor Yellow
            $Results.Add([pscustomobject]@{
                Step   = "Tauri v2 Rust Cargo Check"
                Status = "SKIP"
                Time   = "0.0s"
            })
        }
    }
} finally {
    $TotalWatch.Stop()
    Pop-Location
    Write-Host ""
    Write-Host "================ QA SUMMARY ($("{0:N1}s" -f $TotalWatch.Elapsed.TotalSeconds)) ================" -ForegroundColor Cyan
    $Results | Format-Table -AutoSize | Out-String | Write-Host
}
