# UX Audit & Dogfooding Report — Serie A Quant Engine

## Contesto & Metodologia
- **Ambiente**: Streamlit headless in **Demo Mode** (`QUANT_DEMO_MODE=1`, `http://127.0.0.1:8502`).
- **Viewport testati**: laptop 13"–14" (`1280×800`, cross-check su `1366×850`).
- **Copertura**: Sidebar, Hero Header, tutte e 7 le tab principali (`Listone`, `Rose`, `Formazione & MC`, `Scambi`, `Riparazione`, `Infermeria`, `Consigli`) e i flussi interattivi (`Confronto 1 vs 1`, `Modifica rapida Lega / Rosa`, `Analizza Scambi`, `Live Auction War Room`).
- **Validazione programmatica**: `streamlit.testing.v1.AppTest` senza eccezioni al baseline (`0` exception).

---

## Cosa funziona bene
- **Separazione architetturale pulita** tra `engine/` (calcoli) e `app/` (presentazione) e struttura a **7 tab** chiara.
- **Campo Tattico 2D SVG** in Tab 3 immediatamente leggibile e d'impatto.
- **Simulazione Monte Carlo** con distribuzione punteggi e soglie Classic (`66`, `72`, `78`) ben integrate.
- **Flusso scambi a 2 clic** in Tab 4 anti-errore con preview entrate/uscite/crediti.
- **Player Card KPI 2×3 + Griglia Presenze** e **Confronto 1 vs 1** con radar e tabella diff.

---

## Problemi Prioritizzati (12)

### Priorità P0 — Bloccanti UX / Bug di Layout & Rendering

1. **[P0 — Bug UX/Layout] Tab 5 Live War Room: barra registrazione rapida schiacciata**
   - Su `1280×800`, la barra a 6 colonne comprime e tronca tutti e tre i pulsanti azione (`✅ Registra ...`, `↩️ Annu...`, `⭐ Watc...`), rallentando l'uso reale durante un'asta live.
   - **Soluzione**: spezzare la barra in 2 righe ordinate (Riga 1: input; Riga 2: pulsanti azione larghi e leggibili).

2. **[P0 — Bug UX/Layout] Clipping orizzontale delle colonne chiave a `1280×800`**
   - **Tab 1 (`Listone`)**: 30 colonne di default tagliano `Max Bid`, `xFM`, `FM`, `PV` fuori schermo.
   - **Tab 3 (`Formazione & MC`)**: `11 Titolari` taglia `xMV` e nasconde `p_voto`/`Contributo`; l'Editor Weekend nasconde `p_voto` e `Difficoltà matchup` fuori dallo schermo.
   - **Tab 5 (`Riparazione`)**: `Sezione B` taglia `Max Bid Riparazione` fuori schermo benché sia la metrica principale evidenziata.
   - **Tab 7 (`Consigli`)**: le 4 tabelle affiancate troncano `xFM` e `Buy/Sell Δ`.
   - **Soluzione**: progressive disclosure (vista compatta di default ottimizzata per `1280×800` + toggle colonne avanzate dove utile) e rimozione/compattazione colonne ridondanti.

3. **[P0 — Bug UX/Rendering] Backtick Markdown letterali visibili in HTML grezzo**
   - In `app/player_card.py` viene mostrato `` `voti_giornate/` `` letterale.
   - In `render_alert_card()` (`app/ui_theme.py`) i backtick di `` `p_voto` `` e `` `p_voto ≤ 0.35` `` (visibili in Tab 7 `Alert Pre-Giornata`) non vengono convertiti in tag `<code>`.
   - **Soluzione**: helper centralizzato `_format_inline_code()` in `app/ui_theme.py` + markup `<code class="q-code">` nelle card HTML.

---

### Priorità P1 — Attrito Funzionale, Stili Duplicati & Progressive Disclosure

4. **[P1 — Bug UX/Stato] Pulsante primario verde su CTA disabilitata & sforamento budget non segnalato**
   - In Sidebar (`Demo Mode`), `Aggiorna Dataset Settimanale` mantiene lo stile verde acceso `primary` pur essendo disabilitato.
   - In Tab 2, `Crediti Residui` mostra `0 cr` con `Spesi 538 / 500 cr` senza evidenziare lo sforamento in amber/rose.
   - **Soluzione**: CSS esplicito `:disabled` in `app/ui_theme.py`, `type="secondary"` in Demo Mode e stato `accent="amber"` con delta esplicito per sforamento budget in Tab 2.

5. **[P1 — Bug UX/Grafico] Tab 2 Radar Reparti tagliato e legenda sovrapposta**
   - A `1280×800`, `Centrocampisti (C)` è tagliato a sinistra (`...mpisti (C)`) e la legenda in basso si sovrappone ad `Attaccanti (A)`. Inoltre `Sintesi Reparti` e le 4 tabelle reparto tagliano le colonne finali.
   - **Soluzione**: etichette angolari compatte, margini polar bilanciati (`l/r=70, b=60`), legenda spostata più in basso e colonne compatte con toggle avanzato per i reparti.

6. **[P1 — Bug UX/Controlli] Label troncate, controlli disallineati e radio che wrappano**
   - **Tab 2 Step 2**: checkbox `Scala automaticamente d...` troncata; header `Rimuo / vi` su 2 righe.
   - **Tab 4**: `Escludi lungodege...` e `Includi conguag...` troncati; `Valuta Scambio Manuale` con stile `secondary` incoerente rispetto a `Analizza Scambi`.
   - **Tab 5 Pre-Asta**: `Budget medio stimato avversari` wrappa su 2 righe disallineando l'input; `Regola recupero svincoli` tronca la selezione.
   - **Tab 6**: radio `Ambito` wrappa la 3a opzione su una seconda riga.
   - **Soluzione**: label più asciutte, proporzioni colonne riequilibrate e `type="primary"` coerente.

7. **[P1 — Miglioramento DS] Stili CSS/HTML inline duplicati fuori da `app/ui_theme.py`**
   - Stili inline sparsi in `app/player_card.py`, `app/main.py`, `app/tab_rosters.py`, `app/tab_repair.py`, `app/tab_trades.py` (es. spacer `<div style='height: 28px;'></div>`, badge custom, `_style_max_bid`).
   - **Soluzione**: centralizzare classi `.q-player-card`, `.q-pgrid-*`, `.q-sidebar-stats`, `.q-code`, `.q-btn-spacer`, helper `render_pill_strip()`, `render_btn_spacer()` e `style_highlight_emerald()` in `app/ui_theme.py`.

8. **[P1 — Sovraccarico Cognitivo] Sezioni secondarie sempre espanse**
   - Scatter `xFM vs FM` in Tab 1, grafico a barre 7 moduli in Tab 3, tabelle `Prima / Dopo` (11+11 righe) e header expander chilometrici in Tab 4, e sezione legacy `Gestione Multi-Rosa` in Tab 2 spingono verso il basso le azioni primarie.
   - **Soluzione**: progressive disclosure con `st.expander(..., expanded=False)` puliti, header expander brevi su 1 riga e righe giocatore su 2 livelli nella box scambio.

---

### Priorità P2 — Polish Visivo, Allineamento & Gerarchia

9. **[P2 — Miglioramento Visivo] Altezze card KPI e Player Card 1 vs 1 disomogenee**
   - Wrapping variabile dei delta allunga alcune KPI card rispetto alle sorelle (Tab 1–5).
   - Nel `Confronto 1 vs 1` (Tab 1), un badge in più nell'header di una Player Card spinge verso il basso la sua griglia KPI interna rispetto all'altra.
   - **Soluzione**: flex column + `min-height` uniforme su `.q-kpi-card` e `min-height: 52px` su `.q-pcard-header`, più testi delta più concisi.

10. **[P2 — Miglioramento Visivo/Chrome] Hero header troppo alto e rumore nella sidebar**
    - Hero (~175px) + tab bar + radio riducono lo spazio utile above-the-fold su `1280×800`.
    - Sidebar con bullet markdown che wrappano male (`Infermeria Serie A`) e iconografia emoji disomogenea.
    - **Soluzione**: Hero compattato (~90px), padding superiore ridotto e micro-card stato `.q-sidebar-stats` ordinata nella sidebar.

11. **[P2 — Bug UX/Layout] Campo Tattico 2D tronca nomi difensori a `1280×800`**
    - Con 4 difensori affiancati in `[1.05, 1.45]`, nomi come `Battaglia F.` si troncano in `Battagli...`.
    - **Soluzione**: allargare la colonna campo a `[1.15, 1.35]` e affinare padding/font-size di `.q-pitch-row-4 .q-pcard`.

12. **[P2 — Miglioramento DS] Sub-navigazione `st.radio` poco integrata con `st.tabs`**
    - I selettori vista orizzontali usano lo stile radio nativo anziché un segmented control coerente col tema dark fintech.
    - **Soluzione**: stile segmented pill su `div[data-testid="stRadio"] > div[role="radiogroup"]` centralizzato in `app/ui_theme.py`.
