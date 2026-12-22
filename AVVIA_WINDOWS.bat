@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0"

title Serie A Quant Engine - Avvio

echo ================================================================
echo   Serie A Quant Engine - Avvio Rapido (Windows)
echo ================================================================
echo.

set "PY_CMD="

py -3 -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=py -3"
) else (
    python -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
    if not errorlevel 1 (
        set "PY_CMD=python"
    )
)

if "%PY_CMD%"=="" (
    echo [!] Python 3.10 o superiore non trovato su questo computer.
    echo.
    echo Per installarlo in 1 minuto:
    echo   1. Vai su https://www.python.org/downloads/
    echo   2. Scarica e avvia il programma di installazione
    echo   3. IMPORTANTE: spunta la casella "Add Python to PATH" in basso
    echo   4. Al termine, fai doppio clic di nuovo su AVVIA_WINDOWS.bat
    echo.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Primo avvio: creazione ambiente isolato ^(.venv^)...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [!] Errore durante la creazione dell'ambiente .venv.
        pause
        exit /b 1
    )
)

set "REQ_HASH="
for /f "delims=" %%H in ('.venv\Scripts\python.exe -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('requirements.txt').read_bytes()).hexdigest())"') do set "REQ_HASH=%%H"

set "INSTALLED_HASH="
if exist ".venv\.req_installed" (
    set /p INSTALLED_HASH=<".venv\.req_installed"
)

if not "!REQ_HASH!"=="!INSTALLED_HASH!" (
    echo [2/3] Primo avvio: installazione componenti in corso... ^(attendi 1-2 minuti^)
    .venv\Scripts\python.exe -m pip install --upgrade pip --quiet
    if errorlevel 1 (
        echo [!] Impossibile aggiornare pip. Verifica la connessione internet e riprova.
        pause
        exit /b 1
    )
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [!] Errore durante l'installazione delle dipendenze. Verifica la connessione internet e riprova.
        pause
        exit /b 1
    )
    >".venv\.req_installed" echo !REQ_HASH!
    echo [OK] Componenti installati correttamente.
) else (
    echo [OK] Componenti gia pronti.
)

echo.
echo [3/3] Avvio applicazione nel browser...
echo       ^(Lascia aperta questa finestra finche usi l'app; chiudila per terminare.^)
echo.
.venv\Scripts\python.exe -m streamlit run app\main.py --server.headless=false
if errorlevel 1 (
    echo.
    echo [!] L'applicazione si e chiusa con un errore.
    pause
    exit /b 1
)
