$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$base = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $base 'studio_data\runtime'
$entry = Join-Path $PSScriptRoot 'studio.py'
$python = Join-Path $runtime 'windows\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:PYTHONNOUSERSITE = '1'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Test-StudioPython([string]$Path) {
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    try {
        & $Path -c 'import sys,ssl; sys.exit(sys.version_info < (3,11))' 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}

if (!(Test-StudioPython $python)) {
    $system = Get-Command python.exe -CommandType Application -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -notmatch '\\WindowsApps\\' } | Select-Object -First 1
    if ($system -and (Test-StudioPython $system.Source)) {
        $python = $system.Source
    } else {
        Write-Host 'Installation locale de Python pour Josianne Studio...'
        $arch = 'x86_64'
        $hash = 'ebc76197bf3e1a58f9dac6f70f49b0ebd3e6907ab35289ce228bce5ba8a3f201'
        if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64' -or $env:PROCESSOR_ARCHITEW6432 -eq 'ARM64') {
            $arch = 'aarch64'
            $hash = '28423a27ad1d82347c00411a6792567119b3c1cfe775d3312c0e08a6b489be5b'
        }
        New-Item -ItemType Directory -Force -Path $runtime | Out-Null
        $archive = Join-Path $runtime 'uv.zip'
        Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/astral-sh/uv/releases/download/0.9.17/uv-$arch-pc-windows-msvc.zip" -OutFile $archive
        if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $hash) { throw 'Archive uv invalide' }
        Expand-Archive -LiteralPath $archive -DestinationPath $runtime -Force
        Remove-Item -LiteralPath $archive
        $env:UV_PYTHON_INSTALL_DIR = Join-Path $runtime 'cpython'
        & (Join-Path $runtime 'uv.exe') venv --no-config --managed-python --python 3.12 (Join-Path $runtime 'windows')
        if ($LASTEXITCODE -ne 0 -or !(Test-StudioPython $python)) { throw 'Installation de Python impossible' }
    }
}
& $python $entry
exit $LASTEXITCODE
