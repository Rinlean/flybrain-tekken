@echo off
cd /d "%~dp0"
if not exist "target\release\flybrain-tekken.exe" (
    echo Building Flybrain Tekken release binary for first launch...
    cargo build --release
    if errorlevel 1 (
        pause
        exit /b 1
    )
)
start "" "target\release\flybrain-tekken.exe"
exit /b 0
