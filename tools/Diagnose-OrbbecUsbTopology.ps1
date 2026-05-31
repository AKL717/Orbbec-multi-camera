<#
Diagnose USB topology for Orbbec/Femto Bolt cameras on Windows.

This script is read-only. It does not open the cameras or call the SDK.
It uses Windows PnP/CIM data to show which USB root/controller/hub each
camera is attached to.
#>

[CmdletBinding()]
param(
    [string[]]$CameraSerials = @("CL87B53003T", "CL87B53003Z", "CL87B53001A"),
    [switch]$AllUsbDevices,
    [string]$ReportPath = ""
)

$ErrorActionPreference = "SilentlyContinue"
$lines = New-Object System.Collections.Generic.List[string]

function Add-Line {
    param([string]$Text = "")
    $script:lines.Add($Text) | Out-Null
    Write-Host $Text
}

function Normalize-Id {
    param([string]$InstanceId)
    if([string]::IsNullOrWhiteSpace($InstanceId)) { return "" }
    return $InstanceId.ToUpperInvariant()
}

function Get-DevProp {
    param(
        [string]$InstanceId,
        [string]$KeyName
    )
    $p = Get-PnpDeviceProperty -InstanceId $InstanceId -KeyName $KeyName -ErrorAction SilentlyContinue
    if($null -eq $p) { return $null }
    return $p.Data
}

function First-Value {
    param($Value)
    if($null -eq $Value) { return "" }
    if($Value -is [array]) {
        if($Value.Count -gt 0) { return [string]$Value[0] }
        return ""
    }
    return [string]$Value
}

function Get-RootKeyFromLocationPath {
    param([string]$LocationPath)
    if([string]::IsNullOrWhiteSpace($LocationPath)) { return "" }
    if($LocationPath -match "^(.*?#USBROOT\(\d+\))") { return $matches[1] }
    return $LocationPath
}

function Get-UsbPortChainFromLocationPath {
    param([string]$LocationPath)
    if([string]::IsNullOrWhiteSpace($LocationPath)) { return "" }
    $matches = [regex]::Matches($LocationPath, "#USB\((\d+)\)")
    $ports = @()
    foreach($m in $matches) { $ports += $m.Groups[1].Value }
    if($ports.Count -eq 0) { return "" }
    return ($ports -join " -> ")
}

function Get-ParentChain {
    param([string]$InstanceId)
    $chain = New-Object System.Collections.Generic.List[object]
    $seen = @{}
    $current = $InstanceId
    for($i = 0; $i -lt 12; $i++) {
        $parent = Get-DevProp -InstanceId $current -KeyName "DEVPKEY_Device_Parent"
        if([string]::IsNullOrWhiteSpace($parent)) { break }
        $norm = Normalize-Id $parent
        if($seen.ContainsKey($norm)) { break }
        $seen[$norm] = $true

        $dev = $script:pnpById[$norm]
        $loc = First-Value (Get-DevProp -InstanceId $parent -KeyName "DEVPKEY_Device_LocationPaths")
        $chain.Add([pscustomobject]@{
            InstanceId = $parent
            FriendlyName = if($dev) { $dev.FriendlyName } else { "" }
            Class = if($dev) { $dev.Class } else { "" }
            Status = if($dev) { $dev.Status } else { "" }
            LocationPath = $loc
        }) | Out-Null
        if($parent -notlike "USB\*") { break }
        $current = $parent
    }
    return $chain
}

function Get-ControllerForDevice {
    param(
        [string]$InstanceId,
        [hashtable]$DependentToController,
        [object[]]$ParentChain
    )
    $norm = Normalize-Id $InstanceId
    if($DependentToController.ContainsKey($norm)) {
        return $DependentToController[$norm]
    }
    foreach($p in $ParentChain) {
        $pn = Normalize-Id $p.InstanceId
        if($DependentToController.ContainsKey($pn)) {
            return $DependentToController[$pn]
        }
    }
    return ""
}

Add-Line "=== Orbbec USB topology diagnostic ==="
Add-Line "Time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Add-Line "Machine: $env:COMPUTERNAME"
Add-Line "This is read-only: no SDK/camera stream is opened."
Add-Line ""

$allPnp = @(Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue)
$pnpById = @{}
foreach($d in $allPnp) {
    $pnpById[(Normalize-Id $d.InstanceId)] = $d
}

$controllers = Get-CimInstance Win32_USBController | Sort-Object Name, DeviceID
$controllerById = @{}
foreach($c in $controllers) {
    $controllerById[(Normalize-Id $c.DeviceID)] = $c
}

$dependentToController = @{}
$assocs = Get-CimInstance Win32_USBControllerDevice
foreach($a in $assocs) {
    $depId = $a.Dependent.DeviceID
    $ctlId = $a.Antecedent.DeviceID
    if(-not [string]::IsNullOrWhiteSpace($depId) -and -not [string]::IsNullOrWhiteSpace($ctlId)) {
        $dependentToController[(Normalize-Id $depId)] = $ctlId
    }
}

Add-Line "USB host controllers visible to Windows: $($controllers.Count)"
foreach($c in $controllers) {
    Add-Line ("  - {0}" -f $c.Name)
    Add-Line ("    DeviceID: {0}" -f $c.DeviceID)
}
Add-Line ""

$cameraRows = New-Object System.Collections.Generic.List[object]
foreach($serial in $CameraSerials) {
    $matches = $allPnp |
        Where-Object { $_.InstanceId -like "*$serial*" } |
        Sort-Object InstanceId

    if($null -eq $matches -or $matches.Count -eq 0) {
        Add-Line "Camera serial ${serial}: NOT FOUND in PnP devices."
        continue
    }

    foreach($dev in $matches) {
        $busDesc = First-Value (Get-DevProp -InstanceId $dev.InstanceId -KeyName "DEVPKEY_Device_BusReportedDeviceDesc")
        $locInfo = First-Value (Get-DevProp -InstanceId $dev.InstanceId -KeyName "DEVPKEY_Device_LocationInfo")
        $locPath = First-Value (Get-DevProp -InstanceId $dev.InstanceId -KeyName "DEVPKEY_Device_LocationPaths")
        $parent = First-Value (Get-DevProp -InstanceId $dev.InstanceId -KeyName "DEVPKEY_Device_Parent")
        $chain = @(Get-ParentChain -InstanceId $dev.InstanceId)
        $ctlId = Get-ControllerForDevice -InstanceId $dev.InstanceId -DependentToController $dependentToController -ParentChain $chain
        $ctl = $controllerById[(Normalize-Id $ctlId)]

        $cameraRows.Add([pscustomobject]@{
            Serial = $serial
            InstanceId = $dev.InstanceId
            FriendlyName = $dev.FriendlyName
            Status = $dev.Status
            BusReportedName = $busDesc
            LocationInfo = $locInfo
            LocationPath = $locPath
            RootKey = Get-RootKeyFromLocationPath $locPath
            UsbPortChain = Get-UsbPortChainFromLocationPath $locPath
            Parent = $parent
            ControllerId = $ctlId
            ControllerName = if($ctl) { $ctl.Name } else { "" }
            ParentChain = $chain
        }) | Out-Null
    }
}

Add-Line "=== Camera composite devices ==="
foreach($row in $cameraRows) {
    Add-Line ("[{0}] {1}  Status={2}" -f $row.Serial, $row.FriendlyName, $row.Status)
    Add-Line ("  InstanceId: {0}" -f $row.InstanceId)
    Add-Line ("  Bus name:   {0}" -f $row.BusReportedName)
    Add-Line ("  Controller: {0}" -f $row.ControllerName)
    Add-Line ("  Ctl ID:     {0}" -f $row.ControllerId)
    Add-Line ("  Location:   {0}" -f $row.LocationInfo)
    Add-Line ("  Root key:   {0}" -f $row.RootKey)
    Add-Line ("  USB ports:  {0}" -f $row.UsbPortChain)
    Add-Line ("  Parent hub: {0}" -f $row.Parent)
    if($row.ParentChain.Count -gt 0) {
        Add-Line "  Parent chain:"
        foreach($p in $row.ParentChain) {
            Add-Line ("    -> {0} [{1}] {2}" -f $p.FriendlyName, $p.Class, $p.InstanceId)
            if(-not [string]::IsNullOrWhiteSpace($p.LocationPath)) {
                Add-Line ("       loc: {0}" -f $p.LocationPath)
            }
        }
    }
    Add-Line ""
}

Add-Line "=== Grouping analysis ==="
$serialRows = $cameraRows | Group-Object Serial | ForEach-Object { $_.Group | Select-Object -First 1 }
$byRoot = $serialRows | Group-Object RootKey
foreach($g in $byRoot) {
    $names = ($g.Group | ForEach-Object { $_.Serial }) -join ", "
    Add-Line ("Root group ({0} camera[s]): {1}" -f $g.Count, $names)
    Add-Line ("  {0}" -f $g.Name)
    if($g.Count -gt 1) {
        Add-Line "  WARNING: these cameras share the same USB root path/controller bandwidth."
    }
}
Add-Line ""

$byParent = $serialRows | Group-Object Parent
foreach($g in $byParent) {
    $names = ($g.Group | ForEach-Object { $_.Serial }) -join ", "
    Add-Line ("Parent hub group ({0} camera[s]): {1}" -f $g.Count, $names)
    Add-Line ("  {0}" -f $g.Name)
    if($g.Count -gt 1) {
        Add-Line "  WARNING: these cameras are behind the same immediate USB hub."
    }
}
Add-Line ""

if($AllUsbDevices) {
    Add-Line "=== Present USB devices (verbose) ==="
    $usbDevices = $allPnp |
        Where-Object { $_.InstanceId -like "USB\*" -or $_.InstanceId -like "HID\VID_*" } |
        Sort-Object Class, FriendlyName, InstanceId
    foreach($d in $usbDevices) {
        $loc = First-Value (Get-DevProp -InstanceId $d.InstanceId -KeyName "DEVPKEY_Device_LocationPaths")
        Add-Line ("{0,-12} {1,-8} {2}" -f $d.Class, $d.Status, $d.FriendlyName)
        Add-Line ("  {0}" -f $d.InstanceId)
        if(-not [string]::IsNullOrWhiteSpace($loc)) {
            Add-Line ("  loc: {0}" -f $loc)
        }
    }
    Add-Line ""
}

if([string]::IsNullOrWhiteSpace($ReportPath)) {
    $ReportPath = Join-Path (Get-Location) ("usb_topology_{0}.txt" -f (Get-Date -Format "yyyyMMdd_HHmmss"))
}

$lines | Set-Content -LiteralPath $ReportPath -Encoding UTF8
Add-Line "Report saved to: $ReportPath"
