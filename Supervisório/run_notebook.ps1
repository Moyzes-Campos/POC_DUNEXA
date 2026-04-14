param(
    [int]$Port = 8080,
    [int]$Camera = 0,
    [string]$Host = "127.0.0.1",
    [string]$Model = ""
)

$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Split-Path -Parent $scriptRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$entrypoint = Join-Path $scriptRoot "run_supervisorio.py"

if (-not (Test-Path $python)) {
    Write-Error "Python da venv nao encontrado em $python"
    exit 1
}

$arguments = @($entrypoint, "--host", $Host, "--port", $Port, "--camera", $Camera)
if ($Model) {
    $arguments += @("--model", $Model)
}

& $python @arguments
