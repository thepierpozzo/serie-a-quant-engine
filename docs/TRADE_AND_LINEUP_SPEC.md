# Specifica Ottimizzatore Formazione e Motore Scambi

## 1. Multi-Rosa
- Supporto a più rose salvate in `data/rosters/` (es. `lega_principale.json`, `altra_lega.json`).
- Ogni file contiene: `nome_lega`, `budget_asta`, `modificatore_difesa` (bool), `squadra_utente` e dizionario `rose` con tutte le squadre della lega.

## 2. Miglior Formazione Weekend
- Input: rosa selezionata, `master_listone.parquet`, `calendario_quote.csv` (opzionale), `probabili_weekend.json` (opzionale).
- `xFM_match = (0.75 * xFM + 0.25 * Forma_grezza) * moltiplicatore_matchup` (range `0.85`–`1.15`, fallback `1.0`).
- Contributo atteso con probabilità di voto `p_voto`:
  `p_voto * xFM_match + (1 - p_voto) * xFM_primo_panchinaro_stesso_ruolo` (fallback `0.0` se manca copertura in panchina).
- Moduli valutati: `3-4-3`, `3-5-2`, `4-3-3`, `4-4-2`, `4-5-1`, `5-3-2`, `5-4-1`.
- Se `modificatore_difesa == True` e il modulo ha almeno 4 difensori, stimare il bonus atteso (+1/+3/+6) dalla media degli `xMV` di portiere + migliori 3 difensori.
- Output: modulo ottimale, 11 titolari, ordine panchina e punteggio atteso.

## 3. Motore Scambi "Accettabili" a Impatto Marginale
- Valuta scambi `1x1` e `2x2` tra `squadra_utente` e ogni altra squadra della lega.
- **Valore reale di rosa (`V_reale`)**: media delle `xFM` della miglior formazione titolare schierabile (incluso eventuale modificatore difesa) + peso minore (15%) sulle prime 4 riserve. Rafforzare un reparto già forte produce un `Delta_V_reale` basso; colmare un reparto debole produce un `Delta_V_reale` alto.
- **Valore percepito dal mercato (`V_percepito`)**: combinazione di `FM` attuale (45%), `PMA` (25%), `Forma` recente (20%) e `hFM` (10%).
- **Filtro scambio accettabile**:
  1. `Delta_V_reale_utente >= +0.40` punti/giornata.
  2. `Delta_V_reale_avversario >= -0.35` (evita proposte squilibrate; premia i win-win di reparto).
  3. Equità percepita: differenza di `V_percepito` tra ceduti e ricevuti `>= -5%` (per l'avversario lo scambio appare equo o leggermente conveniente).
- Output ordinato per guadagno reale e `Indice_Accettabilità` (0–100), con confronto titolari prima/dopo per entrambe le squadre.
