$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$QtBin = "C:\Qt\6.9.3\msvc2022_64\bin"
$Exe = Join-Path $ProjectRoot "build_live\Release\OrbbecUpperHost.exe"

if (-not (Test-Path -LiteralPath $Exe)) {
    throw "Executable not found. Run scripts\build.ps1 first."
}

$env:PATH = "$QtBin;$env:PATH"
& $Exe
