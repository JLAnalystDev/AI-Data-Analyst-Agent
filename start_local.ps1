$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$pythonCmd = "python"
if (-not (Get-Command $pythonCmd -ErrorAction SilentlyContinue)) {
    $pythonCmd = "python3"
}

& $pythonCmd -m pip install -r requirements.txt
# Bind loopback only: with AUTH_ENABLED=false (the default) every session is
# an admin, so the app must never be reachable beyond this machine without
# explicit multi-user configuration.
& $pythonCmd -m streamlit run app.py --server.headless true --server.port 8502 --server.address 127.0.0.1
