param(
    [string]$SdkRoot = "E:\Orbbec\OrbbecSDK_C_C++_v1.10.27_20250925_0549823cb_win_x64_release",
    [string]$OutRoot = "E:\Orbbec\release",
    [switch]$NoZip
)

$ErrorActionPreference = "Stop"

$exampleDir = Join-Path $SdkRoot "Example"
$binDir = Join-Path $exampleDir "bin"
$buildExe = Join-Path $exampleDir "build\bin\Release\MultiDeviceSyncK4A_ClockSync.exe"
$binExe = Join-Path $binDir "MultiDeviceSyncK4A_ClockSync.exe"

if (Test-Path -LiteralPath $buildExe) {
    $exeSource = $buildExe
} elseif (Test-Path -LiteralPath $binExe) {
    $exeSource = $binExe
} else {
    throw "MultiDeviceSyncK4A_ClockSync.exe was not found. Build the Release target first."
}

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$packageName = "MultiDeviceSyncK4A_ClockSync_release_$stamp"
$packageDir = Join-Path $OutRoot $packageName

New-Item -ItemType Directory -Force -Path $packageDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $packageDir "data") | Out-Null

Copy-Item -LiteralPath $exeSource -Destination (Join-Path $packageDir "MultiDeviceSyncK4A_ClockSync.exe") -Force
Copy-Item -LiteralPath (Join-Path $binDir "BurstK4AOfflineProcess.exe") -Destination $packageDir -Force

Get-ChildItem -LiteralPath $binDir -File -Filter "*.dll" |
    Where-Object { $_.Name -notlike "*.bak" } |
    Copy-Item -Destination $packageDir -Force

$optionalFiles = @(
    "OrbbecSDKConfig_v1.0.xml",
    "MultiDeviceSyncConfig.json",
    "intrinsics_factory_512x512.txt",
    "intrinsics_factory_640x576.txt"
)

foreach ($name in $optionalFiles) {
    $src = Join-Path $binDir $name
    if (Test-Path -LiteralPath $src) {
        Copy-Item -LiteralPath $src -Destination $packageDir -Force
    }
}

$desktopFiles = @(
    @{ Source = "C:\Users\Guadalajara\Desktop\rotated_new.txt"; Name = "rotated_new.txt" },
    @{ Source = "C:\Users\Guadalajara\Desktop\picking_list.txt"; Name = "picking_list.txt" }
)

foreach ($file in $desktopFiles) {
    if (Test-Path -LiteralPath $file.Source) {
        Copy-Item -LiteralPath $file.Source -Destination (Join-Path $packageDir $file.Name) -Force
    } else {
        Write-Warning "Optional runtime config missing: $($file.Source)"
    }
}

$usbScript = "E:\Orbbec\Quick-UsbCameraPorts.ps1"
if (Test-Path -LiteralPath $usbScript) {
    Copy-Item -LiteralPath $usbScript -Destination $packageDir -Force
}

$runBat = @'
@echo off
setlocal
cd /d "%~dp0"
set PATH=%~dp0;%PATH%
set OPENCV_VIDEOIO_PRIORITY_MSMF=0
set OPENCV_VIDEOIO_PRIORITY_DSHOW=0
MultiDeviceSyncK4A_ClockSync.exe
pause
'@
Set-Content -LiteralPath (Join-Path $packageDir "run_capture.bat") -Value $runBat -Encoding ASCII

$readme = @(
    "MultiDeviceSyncK4A_ClockSync release package",
    "",
    "How to run:",
    "1. Copy this whole folder to the target Windows x64 PC.",
    "2. Connect the three Femto Bolt cameras to USB3.x ports.",
    "3. Double-click run_capture.bat.",
    "4. To inspect USB root/controller placement, run Quick-UsbCameraPorts.ps1 in PowerShell.",
    "",
    "Important files:",
    "- MultiDeviceSyncK4A_ClockSync.exe: capture program.",
    "- BurstK4AOfflineProcess.exe: helper used by burst/offline processing.",
    "- rotated_new.txt: camera extrinsics, loaded from the exe folder first.",
    "- picking_list.txt: crop box, loaded from the exe folder first.",
    "- OrbbecSDKConfig_v1.0.xml and DLL files: runtime dependencies.",
    "- data/: default output folder.",
    "",
    "Target PC notes:",
    "- Current mode is three cameras at 640x576 depth/IR plus 1920x1080 MJPG at 30fps.",
    "- Use USB3.x. Prefer one camera per USB root/controller when possible.",
    "- If Windows reports missing MSVCP140.dll, VCRUNTIME140.dll, or CONCRT140.dll, install Microsoft Visual C++ 2015-2022 x64 Redistributable.",
    "- If camera serial numbers change, rebuild or update SN_MASTER/SN_SLAVE settings in the source."
)
Set-Content -LiteralPath (Join-Path $packageDir "README.txt") -Value $readme -Encoding UTF8

Write-Host "Package directory: $packageDir"

if (-not $NoZip) {
    $zipPath = Join-Path $OutRoot "$packageName.zip"
    Compress-Archive -LiteralPath $packageDir -DestinationPath $zipPath -Force
    Write-Host "Package zip:       $zipPath"
}
