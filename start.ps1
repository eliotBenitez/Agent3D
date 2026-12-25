$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONPATH = if ($env:PYTHONPATH) { "$PSScriptRoot\src;$($env:PYTHONPATH)" } else { "$PSScriptRoot\src" }
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path $venvPy) {
    & $venvPy -m agent3d.studio @args
} else {
    & python -m agent3d.studio @args
}
exit $LASTEXITCODE
