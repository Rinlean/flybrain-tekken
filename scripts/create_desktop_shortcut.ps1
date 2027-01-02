$repoRoot = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $repoRoot "target\release\flybrain-tekken.exe"
$bat = Join-Path $repoRoot "Launch Flybrain Tekken.bat"
$target = if (Test-Path $exe) { $exe } else { $bat }
$desktop = [Environment]::GetFolderPath("Desktop")
$shortcutPath = Join-Path $desktop "Flybrain Tekken.lnk"

$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $target
$shortcut.WorkingDirectory = $repoRoot
$shortcut.Description = "Launch Flybrain Tekken Desktop Studio"
$shortcut.Save()

Write-Host "Created Desktop shortcut: $shortcutPath -> $target"
