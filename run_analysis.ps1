$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    throw 'Create .venv and install the project first; see README.md.'
}
& $projectPython -m car_price.cli all
if ($LASTEXITCODE -ne 0) { throw 'Analysis exited with an error.' }
