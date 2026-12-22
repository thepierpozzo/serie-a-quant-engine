#!/usr/bin/env bash
set -u
cd "$(dirname "$0")" || exit 1

echo "================================================================"
echo "  Serie A Quant Engine - Avvio Rapido (macOS)"
echo "================================================================"
echo ""

PY_CMD=""
for cand in \
    python3 \
    /opt/homebrew/bin/python3 \
    /usr/local/bin/python3 \
    python3.13 \
    python3.12 \
    python3.11 \
    python3.10
do
    if command -v "$cand" >/dev/null 2>&1; then
        if "$cand" -c "import sys; assert sys.version_info >= (3, 10)" >/dev/null 2>&1; then
            PY_CMD="$cand"
            break
        fi
    fi
done

if [ -z "$PY_CMD" ]; then
    echo "[!] Python 3.10 o superiore non trovato su questo Mac."
    echo ""
    echo "Per installarlo:"
    echo "  - Da browser: https://www.python.org/downloads/"
    echo "  - Oppure con Homebrew: brew install python@3.11"
    echo ""
    echo "Al termine, fai doppio clic di nuovo su AVVIA_MAC.command."
    echo ""
    read -r -p "Premi Invio per chiudere..."
    exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
    echo "[1/3] Primo avvio: creazione ambiente isolato (.venv)..."
    "$PY_CMD" -m venv .venv
    if [ $? -ne 0 ]; then
        echo "[!] Errore durante la creazione dell'ambiente .venv."
        read -r -p "Premi Invio per chiudere..."
        exit 1
    fi
fi

REQ_HASH="$(.venv/bin/python -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('requirements.txt').read_bytes()).hexdigest())")"
INSTALLED_HASH=""
if [ -f ".venv/.req_installed" ]; then
    INSTALLED_HASH="$(tr -d '[:space:]' < .venv/.req_installed)"
fi

if [ "$REQ_HASH" != "$INSTALLED_HASH" ]; then
    echo "[2/3] Primo avvio: installazione componenti in corso... (attendi 1-2 minuti)"
    .venv/bin/python -m pip install --upgrade pip --quiet
    if [ $? -ne 0 ]; then
        echo "[!] Impossibile aggiornare pip. Verifica la connessione internet e riprova."
        read -r -p "Premi Invio per chiudere..."
        exit 1
    fi
    .venv/bin/python -m pip install -r requirements.txt
    if [ $? -ne 0 ]; then
        echo "[!] Errore durante l'installazione delle dipendenze. Verifica la connessione internet e riprova."
        read -r -p "Premi Invio per chiudere..."
        exit 1
    fi
    printf "%s\n" "$REQ_HASH" > .venv/.req_installed
    echo "[OK] Componenti installati correttamente."
else
    echo "[OK] Componenti gia pronti."
fi

echo ""
echo "[3/3] Avvio applicazione nel browser..."
echo "      (Lascia aperta questa finestra finche usi l'app; chiudila per terminare.)"
echo ""
.venv/bin/python -m streamlit run app/main.py --server.headless=false
EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo ""
    echo "[!] L'applicazione si e chiusa con un errore (codice $EXIT_CODE)."
    read -r -p "Premi Invio per chiudere..."
    exit $EXIT_CODE
fi
