# Standalone TreeAIBox uninstaller (Windows) - no admin required.
#
# Use this if you cannot find the installer's Uninstall.exe, or prefer a script.
# It mirrors what the installer's uninstaller does:
#   * removes the TreeAIBox environment (%LOCALAPPDATA%\TreeAIBox\env),
#   * removes the plugin files (%LOCALAPPDATA%\TreeAIBox\Plugins\TreeAIBox),
#   * surgically drops the TreeAIBox entry from CloudCompare's RegisterListPath
#     (other registered scripts are preserved),
#   * clears EnvType/EnvPath ONLY if they still point at our environment,
#   * removes the "Apps & features" entry.
#
# Run: right-click -> Run with PowerShell, or:
#   powershell -ExecutionPolicy Bypass -File uninstall_windows.ps1

$ErrorActionPreference = "Continue"
$base   = Join-Path $env:LOCALAPPDATA "TreeAIBox"
$env_   = Join-Path $base "env"
$plugin = Join-Path $base "Plugins\TreeAIBox"
$ccKey  = "HKCU:\SOFTWARE\CCCorp\CloudCompare:PythonRuntime.Settings"
$arpKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\TreeAIBox"

Write-Host "=== TreeAIBox uninstaller ===" -ForegroundColor Cyan

# Close CloudCompare so nothing is locked / re-saves the registry on exit.
$cc = Get-Process -Name "CloudCompare" -ErrorAction SilentlyContinue
if ($cc) {
    Write-Host "Closing CloudCompare..." -ForegroundColor Yellow
    $cc | Stop-Process -Force; Start-Sleep -Seconds 2
}

# --- registry: surgically unregister the TreeAIBox script --------------------
if (Test-Path $ccKey) {
    $p = Get-ItemProperty $ccKey
    $entry = ($plugin + "\TreeAIBox.py") -replace '\\','/'
    $list = @($p.RegisterListPath) | Where-Object { $_ }       # REG_MULTI_SZ -> array
    $kept = $list | Where-Object { ($_ -replace '\\','/') -ne $entry -and $_ -notmatch 'TreeAIBox' }
    Set-ItemProperty -Path $ccKey -Name "RegisterListPath" -Value ([string[]]$kept) -Type MultiString
    Write-Host "Unregistered TreeAIBox script (kept $($kept.Count) other entries)." -ForegroundColor Green

    # Clear EnvType/EnvPath only if still pointing at our env.
    $cur = ($p.EnvPath -replace '/','\')
    if ($cur -and ((Resolve-Path -LiteralPath $cur -ErrorAction SilentlyContinue).Path -eq (Resolve-Path -LiteralPath $env_ -ErrorAction SilentlyContinue).Path -or $cur -eq $env_)) {
        Remove-ItemProperty -Path $ccKey -Name "EnvType","EnvPath" -ErrorAction SilentlyContinue
        Write-Host "Reset CloudCompare to its embedded Python." -ForegroundColor Green
    } else {
        Write-Host "EnvPath points elsewhere ($cur); left unchanged." -ForegroundColor Yellow
    }
}

# --- files -------------------------------------------------------------------
foreach ($d in @($plugin, $env_)) {
    if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Recurse -Force; Write-Host "Removed $d" -ForegroundColor Green }
}

# --- Apps & features entry + leftover uninstaller ----------------------------
if (Test-Path $arpKey) { Remove-Item -Path $arpKey -Recurse -Force }
$un = Join-Path $base "Uninstall.exe"
if (Test-Path $un) { Remove-Item -LiteralPath $un -Force }
$pluginsParent = Join-Path $base "Plugins"
if ((Test-Path $pluginsParent) -and -not (Get-ChildItem $pluginsParent -Force)) { Remove-Item $pluginsParent -Force }
if ((Test-Path $base) -and -not (Get-ChildItem $base -Force)) { Remove-Item $base -Force }

Write-Host ""
Write-Host "TreeAIBox removed. Restart CloudCompare to apply." -ForegroundColor Cyan
Read-Host "Press Enter to close"
