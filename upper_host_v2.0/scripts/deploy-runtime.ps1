$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$OutputDir = Join-Path $ProjectRoot "build_live\Release"
$SdkBin = "E:\Orbbec\OrbbecSDK_C_C++_v1.10.27_20250925_0549823cb_win_x64_release\Example\bin"

if (-not (Test-Path -LiteralPath $OutputDir)) {
    throw "Output directory not found: $OutputDir"
}
if (-not (Test-Path -LiteralPath $SdkBin)) {
    throw "SDK bin directory not found: $SdkBin"
}

Copy-Item -Path (Join-Path $SdkBin "*.dll") -Destination $OutputDir -Force
Copy-Item -Path (Join-Path $SdkBin "OrbbecSDKConfig_v1.0.xml") -Destination $OutputDir -Force

Write-Host "Runtime DLLs deployed to:"
Write-Host "  $OutputDir"
