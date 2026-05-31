<#
Fast USB topology check for three Orbbec/Femto Bolt cameras.

Read-only. It does not open the camera SDK or start streams.
It reports:
  - USB host controllers visible to Windows
  - USB root hubs visible to Windows
  - Each Orbbec camera's location path / USB port chain / parent hub
  - Whether cameras share the same USB root or immediate hub
#>

[CmdletBinding()]
param(
    [string]$Vid = "2BC5",
    [string]$UsbPid = "066B",
    [string]$OutFile = ""
)

$ErrorActionPreference = "SilentlyContinue"
$rows = New-Object System.Collections.Generic.List[object]
$lines = New-Object System.Collections.Generic.List[string]

function Add-Line([string]$s = "") {
    $script:lines.Add($s) | Out-Null
    Write-Host $s
}

function Get-PropData([string]$InstanceId, [string]$KeyName) {
    $p = Get-PnpDeviceProperty -InstanceId $InstanceId -KeyName $KeyName -ErrorAction SilentlyContinue
    if($null -eq $p) { return $null }
    return $p.Data
}

function FirstValue($x) {
    if($null -eq $x) { return "" }
    if($x -is [array]) {
        if($x.Count -gt 0) { return [string]$x[0] }
        return ""
    }
    return [string]$x
}

function RootKey([string]$locPath) {
    if([string]::IsNullOrWhiteSpace($locPath)) { return "" }
    if($locPath -match "^(.*?#USBROOT\(\d+\))") { return $matches[1] }
    return $locPath
}

function PortChain([string]$locPath) {
    if([string]::IsNullOrWhiteSpace($locPath)) { return "" }
    $ms = [regex]::Matches($locPath, "#USB\((\d+)\)")
    $ports = @()
    foreach($m in $ms) { $ports += $m.Groups[1].Value }
    return ($ports -join " -> ")
}

Add-Line "=== Fast USB camera port check ==="
Add-Line "Time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Add-Line "VID/PID filter: VID_$Vid PID_$UsbPid"
Add-Line ""

$controllers = @(Get-CimInstance Win32_USBController | Sort-Object Name, DeviceID)
Add-Line "USB host controllers: $($controllers.Count)"
foreach($c in $controllers) {
    Add-Line "  - $($c.Name)"
    Add-Line "    $($c.DeviceID)"
}
Add-Line ""

$rootHubs = @(Get-CimInstance Win32_PnPEntity |
    Where-Object { $_.PNPDeviceID -like "USB\ROOT_HUB*" } |
    Sort-Object Name, PNPDeviceID)
Add-Line "USB root hubs: $($rootHubs.Count)"
foreach($h in $rootHubs) {
    Add-Line "  - $($h.Name)"
    Add-Line "    $($h.PNPDeviceID)"
}
Add-Line ""

$pattern = "*VID_$Vid*PID_$UsbPid*"
$allMatches = @(Get-CimInstance Win32_PnPEntity |
    Where-Object { $_.PNPDeviceID -like $pattern } |
    Sort-Object PNPDeviceID)

$cameras = @($allMatches |
    Where-Object { $_.PNPDeviceID -match "^USB\\VID_$Vid&PID_$UsbPid\\[^\\]+$" } |
    Sort-Object PNPDeviceID)

Add-Line "Orbbec/Femto Bolt composite cameras found: $($cameras.Count)"
if($cameras.Count -eq 0) {
    Add-Line "No top-level composite camera devices matched $pattern"
    if($allMatches.Count -gt 0) {
        Add-Line "But related interface devices were found. Listing them so we can debug the match:"
        foreach($m in $allMatches) {
            Add-Line "  - $($m.Name)"
            Add-Line "    $($m.PNPDeviceID)"
        }
    } else {
        Add-Line "No related VID/PID devices found. Verify cameras are connected and visible in Device Manager."
    }
}
Add-Line ""

foreach($cam in $cameras) {
    $id = $cam.PNPDeviceID
    $serial = ""
    if($id -match "\\([^\\]+)$") { $serial = $matches[1] }

    $locInfo = FirstValue (Get-PropData $id "DEVPKEY_Device_LocationInfo")
    $locPath = FirstValue (Get-PropData $id "DEVPKEY_Device_LocationPaths")
    $parent = FirstValue (Get-PropData $id "DEVPKEY_Device_Parent")
    $busName = FirstValue (Get-PropData $id "DEVPKEY_Device_BusReportedDeviceDesc")

    $parentName = ""
    if(-not [string]::IsNullOrWhiteSpace($parent)) {
        $parentDev = Get-CimInstance Win32_PnPEntity |
            Where-Object { $_.PNPDeviceID -eq $parent } |
            Select-Object -First 1
        if($parentDev) { $parentName = $parentDev.Name }
    }

    $row = [pscustomobject]@{
        Serial = $serial
        Name = $cam.Name
        Status = $cam.Status
        BusName = $busName
        InstanceId = $id
        LocationInfo = $locInfo
        LocationPath = $locPath
        RootKey = RootKey $locPath
        PortChain = PortChain $locPath
        ParentHub = $parent
        ParentHubName = $parentName
    }
    $rows.Add($row) | Out-Null
}

foreach($r in $rows) {
    Add-Line "Camera $($r.Serial): $($r.Status)"
    Add-Line "  Name:        $($r.Name)"
    Add-Line "  Bus name:    $($r.BusName)"
    Add-Line "  InstanceId:  $($r.InstanceId)"
    Add-Line "  Location:    $($r.LocationInfo)"
    Add-Line "  Root key:    $($r.RootKey)"
    Add-Line "  Port chain:  $($r.PortChain)"
    Add-Line "  Parent hub:  $($r.ParentHubName)"
    Add-Line "               $($r.ParentHub)"
    Add-Line ""
}

Add-Line "=== Summary ==="
$rootGroups = @($rows | Group-Object RootKey)
Add-Line "Unique USB roots used by these cameras: $($rootGroups.Count)"
foreach($g in $rootGroups) {
    $serials = ($g.Group | ForEach-Object { $_.Serial }) -join ", "
    Add-Line "  [$($g.Count)] $serials"
    Add-Line "      $($g.Name)"
    if($g.Count -gt 1) {
        Add-Line "      WARNING: these cameras share the same USB root/controller path."
    }
}
Add-Line ""

$parentGroups = @($rows | Group-Object ParentHub)
Add-Line "Unique immediate parent hubs used by these cameras: $($parentGroups.Count)"
foreach($g in $parentGroups) {
    $serials = ($g.Group | ForEach-Object { $_.Serial }) -join ", "
    Add-Line "  [$($g.Count)] $serials"
    Add-Line "      $($g.Name)"
    if($g.Count -gt 1) {
        Add-Line "      WARNING: these cameras are behind the same immediate USB hub."
    }
}

if([string]::IsNullOrWhiteSpace($OutFile)) {
    $OutFile = Join-Path (Get-Location) ("usb_camera_ports_{0}.txt" -f (Get-Date -Format "yyyyMMdd_HHmmss"))
}
$lines | Set-Content -LiteralPath $OutFile -Encoding UTF8
Add-Line ""
Add-Line "Report saved to: $OutFile"
