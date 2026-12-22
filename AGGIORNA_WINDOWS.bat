@echo off
chcp 65001 >nul
cd /d "%~dp0"

title Serie A Quant Engine - Aggiornamento

echo ================================================================
echo   Serie A Quant Engine - Controllo Aggiornamenti
echo ================================================================
echo.

if not exist ".git" (
    echo [i] Questa cartella non e collegata a Git.
    echo     Per aggiornare l'app, scarica la nuova versione in formato ZIP
    echo     e copia i file aggiornati mantenendo la tua cartella data\.
    echo.
    pause
    exit /b 0
)

where git >nul 2>&1
if errorlevel 1 (
    echo [!] Git non e installato su questo computer.
    echo     Puoi scaricare la versione aggiornata manualmente in ZIP.
    echo.
    pause
    exit /b 1
)

echo Controllo aggiornamenti in corso...
git pull
if errorlevel 1 (
    echo.
    echo [!] Impossibile completare l'aggiornamento. Verifica la connessione o eventuali modifiche locali.
    echo.
    pause
    exit /b 1
)

echo.
echo [OK] Aggiornamento completato! Se ci sono novita, riavvia l'app con AVVIA_WINDOWS.bat.
echo.
pause
