<#
.SYNOPSIS
    RF Filter Designer - One-Click Release Builder (Cython Native Core + Portable Offline EXE + Tauri v2 Desktop Installer)
.DESCRIPTION
    Builds zero-Python/zero-Node, IP-hardened release deliverables on Windows:
      - Cython native x64 .pyd compilation of app/core, app/services & bridge_em (disable with -SkipCython)
      - Automated PYZ anti-reverse-engineering audit (asserts 0 .pyc / .py leaks of protected algorithms)
      - Target portable : PyInstaller standalone RF_Filter_Designer.exe + embedded frontend/dist + ZIP
      - Target tauri    : PyInstaller sidecar rf-filter-backend.exe + Tauri v2 NSIS/MSI installers (per-launch CSPRNG API token)
      - Target all      : Builds both Portable ZIP and Tauri v2 installers
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\build_release.ps1 -Target portable
    powershell -ExecutionPolicy Bypass -File scripts\build_release.ps1 -Target tauri
    powershell -ExecutionPolicy Bypass -File scripts\build_release.ps1 -Target all
#>
param(
    [ValidateSet("portable", "tauri", "all")]
    [string]$Target = "all",
    [switch]$SkipFrontend,
    [switch]$SkipCython,
    [switch]$ReuseCythonStage,
    [switch]$SkipSidecar,
    [switch]$SkipZip,
    [switch]$SkipSmokeTest
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$FrontendDir = Join-Path $Root "frontend"
$BackendDir = Join-Path $Root "backend"
$VenvPython = Join-Path $BackendDir ".venv\Scripts\python.exe"
$SpecFile = Join-Path $Root "packaging\rf_filter_backend.spec"
$CythonScript = Join-Path $Root "packaging\build_cython_core.py"
$DistPkgRoot = Join-Path $Root "dist_pkg"
$WorkPkgRoot = Join-Path $Root "build_pkg"
$CythonStageDir = Join-Path $WorkPkgRoot "cython_stage"
$CythonManifest = Join-Path $CythonStageDir "cython_manifest.json"
$TauriSidecarDst = Join-Path $FrontendDir "src-tauri\resources\rf-filter-backend"

function Write-Step([string]$Msg) {
    Write-Host "`n==> $Msg" -ForegroundColor Cyan
}

$TotalStopwatch = [System.Diagnostics.Stopwatch]::StartNew()
$StageTimings = New-Object System.Collections.ArrayList

function Start-StageTimer {
    return [System.Diagnostics.Stopwatch]::StartNew()
}

function Complete-StageTimer {
    param(
        [string]$Label,
        [System.Diagnostics.Stopwatch]$Timer
    )
    if ($null -eq $Timer) { return }
    $Timer.Stop()
    $Seconds = [math]::Round($Timer.Elapsed.TotalSeconds, 2)
    [void]$StageTimings.Add([pscustomobject]@{ Stage = $Label; Seconds = $Seconds })
    Write-Host ("[TIMING] {0}: {1:N2}s" -f $Label, $Seconds) -ForegroundColor DarkGray
}

function Write-TimingSummary {
    Write-Host "`n================ Build Stage Timing Summary ================" -ForegroundColor Cyan
    foreach ($Row in $StageTimings) {
        Write-Host ("  {0,-42} {1,9:N2}s" -f $Row.Stage, $Row.Seconds)
    }
    $TotalStopwatch.Stop()
    Write-Host ("  {0,-42} {1,9:N2}s" -f "TOTAL", $TotalStopwatch.Elapsed.TotalSeconds) -ForegroundColor Cyan
    Write-Host "===========================================================`n" -ForegroundColor Cyan
}

function Initialize-MsvcToolchain {
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue) -or -not (Get-Command link.exe -ErrorAction SilentlyContinue)) {
        $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
        if (Test-Path $vswhere) {
            $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
            $vcvars = if ($vsPath) { Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat" } else { $null }
            if ($vcvars -and (Test-Path $vcvars)) {
                Write-Step "Importing MSVC x64 environment from $vcvars"
                $envDump = cmd /c "`"$vcvars`" >nul 2>&1 && set"
                foreach ($line in $envDump) {
                    if ($line -match "^([^=]+)=(.*)$") {
                        [Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
                    }
                }
            }
        }
    }
    # Fallback to user-space Windows 11 SDK under F:\Rust\winsdk when vcvars64 lacks WindowsSdkDir
    $localWinSdk = if ($env:RF_WINSDK_DIR) { $env:RF_WINSDK_DIR } else { "F:\Rust\winsdk" }
    if ((-not $env:WindowsSdkDir) -and (Test-Path (Join-Path $localWinSdk "x64\c\um\x64\kernel32.Lib"))) {
        Write-Step "Adding portable Windows 11 SDK from $localWinSdk"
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
}

if (-not (Test-Path $VenvPython)) {
    throw "Backend Python venv not found at $VenvPython. Run 'cd backend; uv sync' first."
}

$VersionFile = Join-Path $Root "VERSION"
if (-not (Test-Path $VersionFile)) {
    throw "Root VERSION file missing at $VersionFile."
}
$AppVersion = (Get-Content $VersionFile -Raw).Trim()
$swVersion = Start-StageTimer
Write-Step "Verifying unified version alignment across all manifests (v$AppVersion)"
& $VenvPython (Join-Path $Root "scripts\sync_version.py") --check
if ($LASTEXITCODE -ne 0) {
    throw "Version alignment check failed. Run 'python scripts\sync_version.py --write' to align manifests."
}
Complete-StageTimer "Version alignment check" $swVersion

# 1. Build frontend/dist
if (-not $SkipFrontend) {
    $swFrontend = Start-StageTimer
    Write-Step "Building static frontend bundle (frontend/dist)"
    $pkgCmd = Get-Command pnpm -ErrorAction SilentlyContinue
    if (-not $pkgCmd) { $pkgCmd = Get-Command npm -ErrorAction SilentlyContinue }
    if (-not $pkgCmd) { throw "Neither 'pnpm' nor 'npm' was found on PATH." }
    Push-Location $FrontendDir
    try {
        & $pkgCmd.Source run build
        if ($LASTEXITCODE -ne 0) { throw "Frontend build failed (exit $LASTEXITCODE)." }
    } finally {
        Pop-Location
    }
    Complete-StageTimer "Frontend build (frontend/dist)" $swFrontend
}
if (-not (Test-Path (Join-Path $FrontendDir "dist\index.html"))) {
    throw "frontend/dist/index.html is missing. Re-run without -SkipFrontend."
}

# 2. Verify PyInstaller (and Cython when enabled) in backend/.venv
$hasPyInstaller = & $VenvPython -c "import importlib.util as u; print(1 if u.find_spec('PyInstaller') else 0)"
if ($hasPyInstaller.Trim() -ne "1") {
    throw "PyInstaller is not installed in backend/.venv. Install it once via: uv pip install --python backend\.venv\Scripts\python.exe pyinstaller"
}

$needBackendBuild = ($Target -eq "portable") -or ($Target -eq "all") -or (($Target -eq "tauri") -and (-not $SkipSidecar))
$useCythonStage = $false
if ($needBackendBuild -and (-not $SkipCython)) {
    $hasCython = & $VenvPython -c "import importlib.util as u; print(1 if (u.find_spec('Cython') and u.find_spec('setuptools')) else 0)"
    if ($hasCython.Trim() -ne "1") {
        throw "Cython/setuptools not installed in backend/.venv. Install via: uv pip install --python backend\.venv\Scripts\python.exe cython setuptools (or pass -SkipCython)."
    }
    $swCython = Start-StageTimer
    Initialize-MsvcToolchain
    if ($ReuseCythonStage) {
        Write-Step "Incrementally updating Cython native .pyd stage (reusing unchanged modules) at $CythonStageDir"
        & $VenvPython $CythonScript --stage-dir $CythonStageDir --incremental
        if ($LASTEXITCODE -ne 0) {
            throw "Cython core incremental compilation failed (exit $LASTEXITCODE)."
        }
    } else {
        Write-Step "Compiling core RF/EM algorithms to native x64 .pyd binaries (Cython)"
        & $VenvPython $CythonScript --stage-dir $CythonStageDir
        if ($LASTEXITCODE -ne 0) {
            throw "Cython core compilation failed (exit $LASTEXITCODE)."
        }
    }
    Complete-StageTimer "Cython native core (.pyd + smoke)" $swCython
    $useCythonStage = $true
}

function Invoke-PyInstallerFlavor {
    param(
        [ValidateSet("portable", "sidecar")]
        [string]$Flavor
    )
    $outDist = Join-Path $DistPkgRoot $Flavor
    $outWork = Join-Path $WorkPkgRoot $Flavor
    New-Item -ItemType Directory -Force -Path $outDist | Out-Null
    New-Item -ItemType Directory -Force -Path $outWork | Out-Null

    Write-Step "Building PyInstaller bundle (flavor=$Flavor, cython=$useCythonStage)"
    $swPyInstaller = Start-StageTimer
    $prevFlavor = $env:RF_BUILD_FLAVOR
    $prevStage = $env:RF_CYTHON_STAGE
    $env:RF_BUILD_FLAVOR = $Flavor
    if ($useCythonStage) {
        $env:RF_CYTHON_STAGE = $CythonStageDir
    } else {
        Remove-Item Env:RF_CYTHON_STAGE -ErrorAction SilentlyContinue
    }
    try {
        & $VenvPython -m PyInstaller --noconfirm --clean --distpath $outDist --workpath $outWork $SpecFile
        if ($LASTEXITCODE -ne 0) {
            throw "PyInstaller failed for flavor=$Flavor (exit $LASTEXITCODE)."
        }
    } finally {
        if ($null -eq $prevFlavor) {
            Remove-Item Env:RF_BUILD_FLAVOR -ErrorAction SilentlyContinue
        } else {
            $env:RF_BUILD_FLAVOR = $prevFlavor
        }
        if ($null -eq $prevStage) {
            Remove-Item Env:RF_CYTHON_STAGE -ErrorAction SilentlyContinue
        } else {
            $env:RF_CYTHON_STAGE = $prevStage
        }
    }
    Complete-StageTimer "PyInstaller bundle ($Flavor)" $swPyInstaller
}

function Invoke-AntiReAudit {
    param([string]$ExePath)
    if (-not $useCythonStage) { return }
    $swAudit = Start-StageTimer
    Write-Step "Auditing frozen bundle against .pyc/.py leaks: $ExePath"
    & $VenvPython $CythonScript --audit-bundle $ExePath --manifest $CythonManifest
    if ($LASTEXITCODE -ne 0) {
        throw "Anti-RE PYZ audit failed for $ExePath (exit $LASTEXITCODE)."
    }
    Complete-StageTimer "Anti-RE bundle audit ($(Split-Path -Leaf $ExePath))" $swAudit
}

function Test-HttpStatus {
    param([string]$Url, [int]$ExpectedStatus, [hashtable]$Headers = @{})
    try {
        $r = Invoke-WebRequest -Uri $Url -Headers $Headers -UseBasicParsing -TimeoutSec 5
        $code = [int]$r.StatusCode
    } catch {
        if ($_.Exception.Response) {
            $code = [int]$_.Exception.Response.StatusCode
        } else {
            throw
        }
    }
    if ($code -ne $ExpectedStatus) {
        throw "Expected HTTP $ExpectedStatus from $Url, got $code."
    }
}

function Test-FrozenExecutable {
    param([string]$ExePath, [switch]$ExpectStaticUi, [switch]$TestTokenAuth)
    $swSmoke = Start-StageTimer
    Write-Step "Smoke-testing frozen executable: $ExePath (tokenAuth=$TestTokenAuth)"
    $smokePort = 18765
    $smokeDataDir = Join-Path ([System.IO.Path]::GetTempPath()) ("rf_filter_smoke_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
    New-Item -ItemType Directory -Force -Path $smokeDataDir | Out-Null

    $prevToken = $env:RF_API_TOKEN
    $smokeToken = $null
    if ($TestTokenAuth) {
        $smokeToken = [guid]::NewGuid().ToString("N") + [guid]::NewGuid().ToString("N")
        $env:RF_API_TOKEN = $smokeToken
    } else {
        Remove-Item Env:RF_API_TOKEN -ErrorAction SilentlyContinue
    }

    $proc = $null
    try {
        $proc = Start-Process -FilePath $ExePath `
            -ArgumentList @("--host", "127.0.0.1", "--port", "$smokePort", "--no-browser", "--data-dir", $smokeDataDir) `
            -WorkingDirectory (Split-Path -Parent $ExePath) `
            -PassThru -NoNewWindow

        $healthy = $false
        for ($i = 0; $i -lt 50; $i++) {
            if ($proc.HasExited) {
                throw "Frozen executable exited prematurely with code $($proc.ExitCode)."
            }
            try {
                $r = Invoke-WebRequest -Uri "http://127.0.0.1:$smokePort/api/health" -UseBasicParsing -TimeoutSec 2
                if ($r.StatusCode -eq 200) {
                    $body = $r.Content | ConvertFrom-Json
                    if ($body.status -eq "ok" -and $body.benchmarks_loaded -gt 0) {
                        if ($body.app_version -and ($body.app_version -ne $AppVersion)) {
                            throw "Frozen executable reported app_version=$($body.app_version), expected $AppVersion."
                        }
                        $healthy = $true
                        break
                    }
                }
            } catch {}
            Start-Sleep -Milliseconds 300
        }
        if (-not $healthy) {
            throw "Frozen executable did not pass /api/health within 15s."
        }

        # Verify Swagger / OpenAPI docs are disabled in frozen binaries
        Test-HttpStatus -Url "http://127.0.0.1:$smokePort/docs" -ExpectedStatus 404
        Test-HttpStatus -Url "http://127.0.0.1:$smokePort/openapi.json" -ExpectedStatus 404

        $authHeaders = @{}
        if ($TestTokenAuth) {
            Test-HttpStatus -Url "http://127.0.0.1:$smokePort/api/benchmarks" -ExpectedStatus 401
            $authHeaders["X-RF-Auth"] = $smokeToken
        }

        if ($ExpectStaticUi) {
            $html = Invoke-WebRequest -Uri "http://127.0.0.1:$smokePort/" -UseBasicParsing -TimeoutSec 5
            if ($html.StatusCode -ne 200 -or $html.Content -notmatch "<div id=""root""") {
                throw "Frozen portable executable failed to serve frontend/dist index.html."
            }
        }
        # Verify synthesis + 3D preview work end-to-end inside frozen bundle (exercises Cython .pyd + numpy/scipy/skrf/bridge_em)
        $synthBody = @{
            spec = @{
                order = 4
                return_loss_db = 20.0
                center_freq_mhz = 2400.0
                bandwidth_mhz = 100.0
                topology = "box"
                transmission_zeros = @(@{ real = 0.0; imag = 1.5 })
            }
        } | ConvertTo-Json -Depth 6
        $synthRes = Invoke-RestMethod -Uri "http://127.0.0.1:$smokePort/api/v1/synth/matrix" -Method Post -Headers $authHeaders -ContentType "application/json" -Body $synthBody -TimeoutSec 15
        if (-not $synthRes.ok) {
            throw "Synthesis API failed inside frozen executable."
        }
        $geomBody = @{
            filter_kind = "coaxial_cavity"
            center_freq_mhz = 2400.0
            bandwidth_mhz = 100.0
            order = 4
            matrix = $synthRes.data.matrix.matrix
        } | ConvertTo-Json -Depth 6
        $geomRes = Invoke-RestMethod -Uri "http://127.0.0.1:$smokePort/api/v1/em/geometry/preview" -Method Post -Headers $authHeaders -ContentType "application/json" -Body $geomBody -TimeoutSec 15
        if (-not $geomRes.ok -or $geomRes.data.parts.Count -lt 20) {
            throw "3D geometry preview API failed inside frozen executable."
        }
        $diagRes = Invoke-RestMethod -Uri "http://127.0.0.1:$smokePort/api/v1/diagnostics/bundle" -Method Get -Headers $authHeaders -TimeoutSec 10
        if (-not $diagRes.ok) {
            throw "Diagnostics bundle API failed inside frozen executable."
        }
        $reportBody = @{
            project_name = "SmokeReview"
            filter_kind = "coaxial_cavity"
            spec = @{
                order = 4
                return_loss_db = 20.0
                center_freq_mhz = 2400.0
                bandwidth_mhz = 100.0
                topology = "box"
            }
            matrix = $synthRes.data.matrix.matrix
        } | ConvertTo-Json -Depth 6
        $reportRes = Invoke-RestMethod -Uri "http://127.0.0.1:$smokePort/api/v1/report/design-review" -Method Post -Headers $authHeaders -ContentType "application/json" -Body $reportBody -TimeoutSec 15
        if (-not $reportRes.ok -or $reportRes.data.html -notmatch "<svg ") {
            throw "Design review HTML report API failed inside frozen executable."
        }
        Write-Host "[PASS] Frozen EXE smoke test OK (health + docs=404 + auth=$TestTokenAuth + Box synthesis + 3D CAD parts=$($geomRes.data.parts.Count) + diagnostics + report)" -ForegroundColor Green
    } finally {
        if ($null -eq $prevToken) {
            Remove-Item Env:RF_API_TOKEN -ErrorAction SilentlyContinue
        } else {
            $env:RF_API_TOKEN = $prevToken
        }
        if ($proc -and (-not $proc.HasExited)) {
            cmd /c "taskkill /PID $($proc.Id) /T /F >nul 2>nul" | Out-Null
            Start-Sleep -Milliseconds 300
        }
        Remove-Item -Recurse -Force $smokeDataDir -ErrorAction SilentlyContinue
        Complete-StageTimer "Frozen EXE smoke test ($(Split-Path -Leaf $ExePath))" $swSmoke
    }
}

# 3. Portable Offline EXE target
if ($Target -eq "portable" -or $Target -eq "all") {
    Invoke-PyInstallerFlavor -Flavor "portable"
    $portableDir = Join-Path $DistPkgRoot "portable\RF_Filter_Designer"
    $portableExe = Join-Path $portableDir "RF_Filter_Designer.exe"
    if (-not (Test-Path $portableExe)) {
        throw "Expected portable executable not found at $portableExe"
    }
    Invoke-AntiReAudit -ExePath $portableExe
    Set-Content -Path (Join-Path $portableDir ".portable") -Value "portable-mode" -Encoding UTF8
    $readmeText = @"
RF Filter Designer - 离线便携版 (Windows x64)
=============================================
1. 无需安装 Python 或 Node.js，直接双击 RF_Filter_Designer.exe 即可启动。
2. 程序会自动启动本地计算引擎并打开默认浏览器（默认 127.0.0.1:8000，若端口被占用将自动切换空闲端口）。
3. 工程与导出数据默认保存在本目录下的 workspace_data 文件夹（删掉 .portable 文件则会改为保存到 %LOCALAPPDATA%\RF Filter Designer）。
4. 关闭命令行窗口即可停止本地服务。
"@
    Set-Content -Path (Join-Path $portableDir "README_OFFLINE.txt") -Value $readmeText -Encoding UTF8

    if (-not $SkipSmokeTest) {
        Test-FrozenExecutable -ExePath $portableExe -ExpectStaticUi
    }

    if (-not $SkipZip) {
        $swZip = Start-StageTimer
        Write-Step "Compressing Portable Offline ZIP archive (v$AppVersion)"
        $zipPath = Join-Path $DistPkgRoot "RF_Filter_Designer_v${AppVersion}_Portable_win64.zip"
        if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
        Compress-Archive -Path $portableDir -DestinationPath $zipPath -CompressionLevel Optimal
        $zipMb = [math]::Round((Get-Item $zipPath).Length / 1MB, 1)
        Write-Host "[OK] Portable ZIP ready: $zipPath ($zipMb MB)" -ForegroundColor Green
        Complete-StageTimer "Portable ZIP archive" $swZip
    }
}

# 4. Tauri v2 Desktop Installer target
if ($Target -eq "tauri" -or $Target -eq "all") {
    # Ensure Cargo/Rustup env is available even in a shell opened before rustup modified User PATH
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
    $cargo = Get-Command cargo -ErrorAction SilentlyContinue
    if (-not $cargo) {
        throw "Rust toolchain ('cargo') is not installed on this machine. Install Rust (winget install Rustlang.Rustup) + VS C++ Build Tools, or run the GitHub Actions workflow '.github/workflows/release-windows.yml' to build NSIS/MSI installers in CI."
    }

    Initialize-MsvcToolchain
    # Re-ensure Cargo bin stays on PATH after vcvars64 import
    foreach ($cb in $cargoBinCandidates) {
        if ($env:Path -notlike "*$cb*") { $env:Path = "$cb;$env:Path" }
    }

    if (-not $SkipSidecar) {
        Invoke-PyInstallerFlavor -Flavor "sidecar"
        $sidecarSrc = Join-Path $DistPkgRoot "sidecar\rf-filter-backend"
        $sidecarExe = Join-Path $sidecarSrc "rf-filter-backend.exe"
        if (-not (Test-Path $sidecarExe)) {
            throw "Expected sidecar executable not found at $sidecarExe"
        }
        Invoke-AntiReAudit -ExePath $sidecarExe
        if (-not $SkipSmokeTest) {
            Test-FrozenExecutable -ExePath $sidecarExe -TestTokenAuth
        }

        Write-Step "Staging sidecar into frontend/src-tauri/resources/rf-filter-backend"
        if (Test-Path $TauriSidecarDst) {
            Get-ChildItem -Path $TauriSidecarDst -Force | Where-Object { $_.Name -ne ".gitkeep" } | Remove-Item -Recurse -Force
        } else {
            New-Item -ItemType Directory -Force -Path $TauriSidecarDst | Out-Null
        }
        Copy-Item -Path (Join-Path $sidecarSrc "*") -Destination $TauriSidecarDst -Recurse -Force
    } elseif (-not (Test-Path (Join-Path $TauriSidecarDst "rf-filter-backend.exe"))) {
        throw "Sidecar not staged at $TauriSidecarDst. Re-run without -SkipSidecar."
    }

    Write-Step "Building Tauri v2 Windows NSIS & MSI installers (skipping duplicate frontend build)"
    $swTauri = Start-StageTimer
    if (-not (Test-Path $WorkPkgRoot)) {
        New-Item -ItemType Directory -Force -Path $WorkPkgRoot | Out-Null
    }
    # Use a file-based Tauri v2 --config override (UTF-8 without BOM) to avoid PowerShell
    # quoting pitfalls around inline JSON. Step 1 already built the latest frontend/dist,
    # so clear build.beforeBuildCommand to skip Tauri's redundant second frontend compile.
    $tauriOverrideConfig = Join-Path $WorkPkgRoot "tauri_build_override.json"
    $tauriOverrideJson = '{"build":{"beforeBuildCommand":""}}'
    [System.IO.File]::WriteAllText($tauriOverrideConfig, $tauriOverrideJson, (New-Object System.Text.UTF8Encoding($false)))
    Push-Location $FrontendDir
    try {
        # Invoke Tauri CLI directly so pnpm 10 never forwards a literal `--` separator to Cargo.
        pnpm dlx @tauri-apps/cli@2 build --config $tauriOverrideConfig
        if ($LASTEXITCODE -ne 0) { throw "Tauri build failed (exit $LASTEXITCODE)." }
    } finally {
        Pop-Location
        Remove-Item -Path $tauriOverrideConfig -Force -ErrorAction SilentlyContinue
        Complete-StageTimer "Tauri v2 build (NSIS+MSI)" $swTauri
    }
    $bundleDir = Join-Path $FrontendDir "src-tauri\target\release\bundle"
    $versionedInstallers = @(
        Get-ChildItem -Path (Join-Path $bundleDir "nsis") -Filter "*${AppVersion}*.exe" -ErrorAction SilentlyContinue
        Get-ChildItem -Path (Join-Path $bundleDir "msi") -Filter "*${AppVersion}*.msi" -ErrorAction SilentlyContinue
    )
    if ($versionedInstallers.Count -eq 0) {
        throw "Expected versioned Tauri v2 installers (*${AppVersion}*.exe/.msi) under $bundleDir."
    }
    Write-Host "[OK] Tauri v2 installers ready under: $bundleDir ($($versionedInstallers.Name -join ', '))" -ForegroundColor Green
}

Write-TimingSummary
