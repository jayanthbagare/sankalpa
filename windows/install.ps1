# Sankalpa on Windows: one-time setup. Run from the repository folder:
#   powershell -ExecutionPolicy Bypass -File windows\install.ps1
# Needs: Python 3.11-3.13 (python.org), Git, Rust with the Visual Studio
# C++ build tools (https://rustup.rs), and CMake and LLVM for whisper.cpp.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Step($text) { Write-Host "`n== $text" -ForegroundColor Cyan }
function Run {
    $exe = $args[0]
    $rest = if ($args.Count -gt 1) { $args[1..($args.Count - 1)] } else { @() }
    & $exe @rest
    if ($LASTEXITCODE -ne 0) { throw "failed: $args" }
}
function Find-Python {
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "SilentlyContinue"
    try {
        foreach ($ver in @("-3.12", "-3.13", "-3.11")) {
            if (Get-Command "py" -ErrorAction SilentlyContinue) {
                & py $ver --version *> $null
                if ($LASTEXITCODE -eq 0) { return @("py", $ver) }
            }
        }
    } finally {
        $ErrorActionPreference = $prevPref
    }
    if (Get-Command "python" -ErrorAction SilentlyContinue) { return @("python") }
    throw "Python 3.11-3.13 is not installed or not on PATH"
}
function Has-NvidiaGpu {
    if (-not (Get-Command "nvidia-smi" -ErrorAction SilentlyContinue)) { return $false }
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "SilentlyContinue"
    try {
        & nvidia-smi --query-gpu=name --format=csv,noheader *> $null
        return ($LASTEXITCODE -eq 0)
    } finally {
        $ErrorActionPreference = $prevPref
    }
}
function Install-PyTorch($pyExe, $hasNvidia) {
    if ($hasNvidia) {
        Write-Host "NVIDIA GPU detected: installing CUDA PyTorch (falls back to CPU if unavailable)"
        try {
            Run $pyExe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
            return
        } catch {
            Write-Host "CUDA PyTorch install failed, falling back to CPU wheels..." -ForegroundColor Yellow
        }
    } else {
        Write-Host "No NVIDIA GPU detected: installing portable CPU PyTorch"
    }
    Run $pyExe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
}

Step "Checking tools"
foreach ($tool in "git", "cargo", "cmake", "curl.exe") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "$tool is not installed or not on PATH" }
}
$pyCmd = Find-Python
$hasNvidia = Has-NvidiaGpu
if (-not (Test-Path "freefall\clients\Cargo.toml")) {
    Step "Fetching the Freefall fork (git submodule)"
    Run git submodule update --init --recursive
}

Step "Tracker environment (.venv-track): detector and visual tracker"
if (-not (Test-Path ".venv-track")) {
    if ($pyCmd.Count -gt 1) { Run $pyCmd[0] $pyCmd[1] -m venv .venv-track }
    else { Run $pyCmd[0] -m venv .venv-track }
}
Run .venv-track\Scripts\python.exe -m pip install --upgrade pip
Install-PyTorch ".venv-track\Scripts\python.exe" $hasNvidia
Run .venv-track\Scripts\python.exe -m pip install ultralytics mss

if (Test-Path "object-detection\requirements.txt") {
    Step "Object-detection environment (object-detection\.venv)"
    New-Item -ItemType Directory -Force -Path "object-detection\models" | Out-Null
    if (-not (Test-Path "object-detection\.venv")) {
        if ($pyCmd.Count -gt 1) { Run $pyCmd[0] $pyCmd[1] -m venv object-detection\.venv }
        else { Run $pyCmd[0] -m venv object-detection\.venv }
    }
    Run object-detection\.venv\Scripts\python.exe -m pip install --upgrade pip
    Install-PyTorch "object-detection\.venv\Scripts\python.exe" $hasNvidia
    Run object-detection\.venv\Scripts\python.exe -m pip install -r object-detection\requirements.txt
}

Step "Freefall brain (freefall\.venv)"
if (-not (Test-Path "freefall\.venv")) {
    if ($pyCmd.Count -gt 1) { Run $pyCmd[0] $pyCmd[1] -m venv freefall\.venv }
    else { Run $pyCmd[0] -m venv freefall\.venv }
}
Run freefall\.venv\Scripts\python.exe -m pip install --upgrade pip
Run freefall\.venv\Scripts\python.exe -m pip install -e freefall

$targetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $env:SystemDrive "ft" }
New-Item -ItemType Directory -Force -Path $targetDir | Out-Null

Step "Freefall client for Windows (a few minutes the first time)"
Run cargo build --release --target-dir $targetDir -p freefall-windows --manifest-path freefall\clients\Cargo.toml
New-Item -ItemType Directory -Force -Path "freefall\clients\target\release" | Out-Null
Copy-Item -Force (Join-Path $targetDir "release\freefall-windows.exe") "freefall\clients\target\release\freefall-windows.exe"

Step "Sankalpa (a few minutes the first time: it builds whisper.cpp)"
if (-not $env:LIBCLANG_PATH -and (Test-Path "C:\Program Files\LLVM\bin\libclang.dll")) {
    $env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"
}
Run cargo build --release --target-dir $targetDir --manifest-path rs\Cargo.toml
New-Item -ItemType Directory -Force -Path "rs\target\release" | Out-Null
Copy-Item -Force (Join-Path $targetDir "release\sankalpa.exe") "rs\target\release\sankalpa.exe"

Step "Freefall configuration"
$cfgDir = Join-Path $env:USERPROFILE ".config\freefall"
New-Item -ItemType Directory -Force -Path $cfgDir | Out-Null
$cfg = Join-Path $cfgDir "config.toml"
if (Test-Path $cfg) {
    Write-Host "kept the existing $cfg"
} else {
    Copy-Item "config\config.toml" $cfg
    Write-Host "wrote $cfg"
}

Step "API key"
if ($env:OPENROUTER_API_KEY) {
    Write-Host "OPENROUTER_API_KEY is set"
} elseif ($env:GEMINI_API_KEY) {
    Write-Host "GEMINI_API_KEY is set (optional Gemini provider configured?)"
} else {
    Write-Host "OPENROUTER_API_KEY is not set (default provider). Set it once, then open a new terminal:" -ForegroundColor Yellow
    Write-Host '  setx OPENROUTER_API_KEY "sk-or-..."'
    Write-Host 'Or set GEMINI_API_KEY if you switch config\config.toml to the optional Gemini provider.'
}

Step "Done"
Write-Host "Start Sankalpa with:  windows\start-sankalpa.cmd"
Write-Host "Place optional custom YOLO weights (e.g. writing_tools_best.pt) in object-detection\models\."
Write-Host "The first start downloads the speech model (about 150 MB), the first 'track ...' the detector models (about 700 MB)."
