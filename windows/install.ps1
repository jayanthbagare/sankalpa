# Sankalpa on Windows: one-time setup. Run from the repository folder:
#   powershell -ExecutionPolicy Bypass -File windows\install.ps1
# Needs: Python 3.12 (python.org, with the "py" launcher), Git, Rust with the
# Visual Studio C++ build tools (https://rustup.rs), and CMake and LLVM for the
# speech-to-text library (winget install Kitware.CMake LLVM.LLVM).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Step($text) { Write-Host "`n== $text" -ForegroundColor Cyan }
function Run($exe) {
    & $exe @args
    if ($LASTEXITCODE -ne 0) { throw "failed: $exe $args" }
}

Step "Checking tools"
foreach ($tool in "py", "git", "cargo", "cmake", "curl.exe") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "$tool is not installed or not on PATH" }
}
if (-not (Test-Path "freefall\clients\Cargo.toml")) {
    Step "Fetching the Freefall fork (git submodule)"
    Run git submodule update --init --recursive
}

Step "Tracker environment (.venv-track): detector and visual tracker"
if (-not (Test-Path ".venv-track")) { Run py -3.12 -m venv .venv-track }
Run .venv-track\Scripts\python.exe -m pip install --upgrade pip
Run .venv-track\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
Run .venv-track\Scripts\python.exe -m pip install ultralytics mss

Step "Freefall brain (freefall\.venv)"
if (-not (Test-Path "freefall\.venv")) { Run py -3.12 -m venv freefall\.venv }
Run freefall\.venv\Scripts\python.exe -m pip install --upgrade pip
Run freefall\.venv\Scripts\python.exe -m pip install -e freefall

Step "Freefall client for Windows (a few minutes the first time)"
Run cargo build --release -p freefall-windows --manifest-path freefall\clients\Cargo.toml

Step "Sankalpa (a few minutes the first time: it builds whisper.cpp)"
if (-not $env:LIBCLANG_PATH -and (Test-Path "C:\Program Files\LLVM\bin\libclang.dll")) {
    $env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"
}
Run cargo build --release --manifest-path rs\Cargo.toml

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

Step "OpenRouter key"
if (-not $env:OPENROUTER_API_KEY) {
    Write-Host "OPENROUTER_API_KEY is not set. Set it once, then open a new terminal:" -ForegroundColor Yellow
    Write-Host '  setx OPENROUTER_API_KEY "sk-or-..."'
} else {
    Write-Host "OPENROUTER_API_KEY is set"
}

Step "Done"
Write-Host "Start Sankalpa with:  windows\start-sankalpa.cmd"
Write-Host "The first start downloads the speech model (about 150 MB), the first 'track ...' the detector models (about 700 MB)."
