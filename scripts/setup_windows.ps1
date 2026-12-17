[CmdletBinding()]
param(
    [ValidateSet("cpu", "gpu", "dev")]
    [string]$Profile = "cpu",
    [string]$VenvDir = ".venv-py311",
    [string]$CudaIndex = "cu124",
    [switch]$CheckLicenses,
    [switch]$SkipLicenseCheck,
    [switch]$SkipOpenCvFix,
    [switch]$InstallPlaywright,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VenvPath = if ([System.IO.Path]::IsPathRooted($VenvDir)) { $VenvDir } else { Join-Path $RepoRoot $VenvDir }
$VenvPython = Join-Path $VenvPath "Scripts\python.exe"

$ReqBase = Join-Path $RepoRoot "requirements.txt"
$ReqGpu = Join-Path $RepoRoot "requirements-gpu.txt"
$ReqDev = Join-Path $RepoRoot "requirements-dev.txt"
$HeadlessScript = Join-Path $RepoRoot "scripts\use_headless_opencv.py"
$LicenseScript = Join-Path $RepoRoot "scripts\check_licenses.py"

foreach ($required in @($ReqBase, $HeadlessScript, $LicenseScript)) {
    if (-not (Test-Path $required)) {
        throw "Required file missing: $required"
    }
}
if ($Profile -eq "gpu" -and -not (Test-Path $ReqGpu)) {
    throw "Required GPU requirements missing: $ReqGpu"
}
if ($Profile -eq "dev" -and -not (Test-Path $ReqDev)) {
    throw "Required dev requirements missing: $ReqDev"
}

$HasUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)
$TorchIndex = if ($Profile -eq "gpu") {
    "https://download.pytorch.org/whl/$CudaIndex"
} else {
    "https://download.pytorch.org/whl/cpu"
}
$RunLicense = $CheckLicenses.IsPresent -or (-not $SkipLicenseCheck.IsPresent)

function Invoke-Step {
    param(
        [string]$Description,
        [string]$CommandLine
    )
    if ($DryRun) {
        Write-Host "[DRY-RUN] $Description :: $CommandLine"
        return
    }
    Write-Host "[SETUP] $Description"
    Invoke-Expression $CommandLine
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed ($LASTEXITCODE): $Description"
    }
}

Write-Host "Traffic Conflict Analysis Windows Setup (profile=$Profile, venv=$VenvPath, uv=$HasUv, dryRun=$DryRun)"

if ($HasUv) {
    if (-not (Test-Path $VenvPython)) {
        Invoke-Step "Create Python 3.11 venv with uv" "uv venv `"$VenvPath`" --python 3.11 --seed"
    }
    Invoke-Step "Install PyTorch ($Profile)" "uv pip install --python `"$VenvPython`" torch torchvision --index-url `"$TorchIndex`""
    if ($Profile -eq "cpu") {
        Invoke-Step "Install runtime requirements" "uv pip install --python `"$VenvPython`" -r `"$ReqBase`""
    } elseif ($Profile -eq "gpu") {
        Invoke-Step "Install runtime and GPU requirements" "uv pip install --python `"$VenvPython`" -r `"$ReqBase`" -r `"$ReqGpu`""
        Invoke-Step "Ensure onnxruntime-gpu is active" "uv pip uninstall --python `"$VenvPython`" onnxruntime; uv pip install --python `"$VenvPython`" --no-deps --reinstall `"onnxruntime-gpu>=1.19`""
    } elseif ($Profile -eq "dev") {
        Invoke-Step "Install dev/test/sim requirements" "uv pip install --python `"$VenvPython`" -r `"$ReqDev`""
    }
} else {
    if (-not (Test-Path $VenvPython)) {
        $PyLauncher = Get-Command py -ErrorAction SilentlyContinue
        if ($PyLauncher) {
            Invoke-Step "Create Python 3.11 venv with py launcher" "py -3.11 -m venv `"$VenvPath`""
        } else {
            Invoke-Step "Create Python 3.11 venv with python" "python -m venv `"$VenvPath`""
        }
    }
    Invoke-Step "Upgrade pip" "`"$VenvPython`" -m pip install --upgrade pip"
    Invoke-Step "Install PyTorch ($Profile)" "`"$VenvPython`" -m pip install torch torchvision --index-url `"$TorchIndex`""
    if ($Profile -eq "cpu") {
        Invoke-Step "Install runtime requirements" "`"$VenvPython`" -m pip install -r `"$ReqBase`""
    } elseif ($Profile -eq "gpu") {
        Invoke-Step "Install runtime and GPU requirements" "`"$VenvPython`" -m pip install -r `"$ReqBase`" -r `"$ReqGpu`""
        Invoke-Step "Ensure onnxruntime-gpu is active" "`"$VenvPython`" -m pip uninstall -y onnxruntime; `"$VenvPython`" -m pip install --no-deps --force-reinstall `"onnxruntime-gpu>=1.19`""
    } elseif ($Profile -eq "dev") {
        Invoke-Step "Install dev/test/sim requirements" "`"$VenvPython`" -m pip install -r `"$ReqDev`""
    }
}

if (-not $SkipOpenCvFix) {
    Invoke-Step "Enforce headless OpenCV" "`"$VenvPython`" `"$HeadlessScript`""
}

if ($Profile -eq "dev" -and $InstallPlaywright) {
    Invoke-Step "Install Playwright headless Chromium" "`"$VenvPython`" -m playwright install chromium-headless-shell"
}

if ($RunLicense) {
    Invoke-Step "Run AGPL-3.0 license compliance audit" "`"$VenvPython`" `"$LicenseScript`""
}

Write-Host "Setup complete for profile '$Profile'."
