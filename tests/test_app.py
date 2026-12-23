"""Smoke test headless Streamlit (AppTest) e test helper UI in engine/."""

from __future__ import annotations

from pathlib import Path
import re

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from engine.lineup_optimizer import compute_league_department_summary, load_roster_file
from engine.matchup import enrich_with_matchup
from engine.trade_engine import simulate_manual_trade


def _resolve_active_dataset_paths() -> tuple[Path, Path]:
    real_master = Path("data/processed/master_listone.parquet")
    real_roster = Path("data/rosters/lega_principale.json")
    if real_master.exists() and real_roster.exists():
        return real_master, real_roster
    return Path("data/demo/master_listone_demo.parquet"), Path("data/demo/rosters_demo.json")


class TestEngineUIHelpers:
    def test_league_department_summary_real_data(self) -> None:
        master_path, roster_path = _resolve_active_dataset_paths()
        master_df = pd.read_parquet(master_path)
        league = load_roster_file(roster_path)
        teams = list(league["rose"].keys())
        first_team = teams[0]

        summary = compute_league_department_summary(league, master_df, modificatore_difesa=True)
        assert len(summary["teams"]) == len(teams)
        assert len(summary["all_rostered_names"]) > 0
        assert first_team in summary["teams"]

        for role in ("P", "D", "C", "A"):
            assert summary["league_avg"][role] > 40.0
            assert summary["league_best"][role]["valore"] >= summary["league_avg"][role]
            assert summary["league_best"][role]["squadra"] in summary["teams"]

    def test_simulate_manual_trade_valid_and_role_mismatch(self) -> None:
        master_path, roster_path = _resolve_active_dataset_paths()
        master_df = pd.read_parquet(master_path)
        league = load_roster_file(roster_path)
        teams = list(league["rose"].keys())
        team_u, team_o = teams[0], teams[1]

        by_name = master_df.set_index("Nome")

        def _pick_by_role(team_key: str, role: str) -> str:
            for item in league["rose"][team_key]:
                nm = item["nome"] if isinstance(item, dict) else str(item)
                if nm in by_name.index and str(by_name.loc[nm, "R"]) == role:
                    return nm
            raise AssertionError(f"Nessun {role} trovato in {team_key}")

        u_c, u_a = _pick_by_role(team_u, "C"), _pick_by_role(team_u, "A")
        o_c, o_a = _pick_by_role(team_o, "C"), _pick_by_role(team_o, "A")

        # Scambio valido 2x2 trasversale (C+A <-> C+A)
        sim_ok = simulate_manual_trade(
            listone_df=master_df,
            roster_data=league,
            squadra_utente=team_u,
            avversario=team_o,
            ceduti_names=[u_c, u_a],
            ricevuti_names=[o_c, o_a],
            modificatore_difesa=True,
        )
        assert sim_ok["valido"] is True
        assert sim_ok["errore"] is None
        assert len(sim_ok["titolari_utente_dopo"]["titolari"]) == 11
        assert len(sim_ok["titolari_avversario_dopo"]["titolari"]) == 11

        # Scambio non valido (quote ruoli diverse: C per A)
        sim_bad = simulate_manual_trade(
            listone_df=master_df,
            roster_data=league,
            squadra_utente=team_u,
            avversario=team_o,
            ceduti_names=[u_c],
            ricevuti_names=[o_a],
            modificatore_difesa=True,
        )
        assert sim_bad["valido"] is False
        assert "Quote ruoli" in str(sim_bad["errore"])

    def test_multiplier_override_in_matchup(self) -> None:
        master_path, _ = _resolve_active_dataset_paths()
        master_df = pd.read_parquet(master_path).head(5)
        target_name = str(master_df.iloc[0]["Nome"])
        enriched = enrich_with_matchup(
            master_df,
            multiplier_override={target_name: 1.10},
        )
        row = enriched[enriched["Nome"] == target_name].iloc[0]
        assert row["moltiplicatore_matchup"] == pytest.approx(1.10)
        expected_xfm_m = (0.75 * row["xFM"] + 0.25 * row["Forma_grezza"]) * 1.10
        assert row["xFM_match"] == pytest.approx(expected_xfm_m, abs=1e-2)


class TestStreamlitAppSmoke:
    def test_app_loads_home_and_four_bottom_tabs_without_exceptions(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app" / "main.py"
        assert app_path.exists()

        real_master = Path("data/processed/master_listone.parquet")
        real_rosters_dir = Path("data/rosters")
        non_roster = {"watchlists.json", "live_auction_state.json", "user_profile.json"}
        has_local_live = (
            real_master.exists()
            and real_rosters_dir.exists()
            and any(f.name not in non_roster for f in real_rosters_dir.glob("*.json"))
        )
        if not has_local_live:
            monkeypatch.setenv("QUANT_DEMO_MODE", "1")

        at = AppTest.from_file(app_path, default_timeout=25)
        at.run()

        assert not at.exception, f"Eccezione durante il caricamento di app/main.py: {at.exception}"
        assert len(at.tabs) == 0

        # Bottom Navigation Bar a 4 tab
        btn_keys = {b.key for b in at.button}
        for nav_key in ("nav_home", "nav_scout", "nav_rose", "nav_cerca"):
            assert nav_key in btn_keys

        # Elementi Home Hub (header nome, citazione, 4 Strumenti, Le tue rose)
        home_md = "\n".join(m.value for m in at.markdown)
        assert "q-home-header" in home_md
        assert "q-quote" in home_md
        assert "q-home-league-card" in home_md
        for tool_key in ("tool_asta", "tool_scambia", "tool_osservati", "tool_confronta"):
            assert tool_key in btn_keys

        # Navigazione tab Scout + header listone + Filtra + Indicatori + utilità
        at.button(key="nav_scout").click()
        at.run()
        assert not at.exception, f"Eccezione in tab Scout: {at.exception}"
        assert any("q-scout-row" in m.value for m in at.markdown)
        assert any("q-scout-slot-badge" in m.value for m in at.markdown)
        at.button(key="scout_role_toggle_A").click()
        at.run()
        assert not at.exception
        at.selectbox(key="listone_league_status").select("🟢 Solo Svincolati")
        at.run()
        assert not at.exception
        for sub_view in ("Squadre", "Allenatori"):
            at.selectbox(key="scout_listone_select").select(sub_view)
            at.run()
            assert not at.exception, f"Eccezione in Scout -> {sub_view}: {at.exception}"
        at.button(key="scout_open_infermeria_btn").click()
        at.run()
        assert not at.exception, f"Eccezione in Scout -> Infermeria: {at.exception}"
        at.button(key="scout_open_advisor_btn").click()
        at.run()
        assert not at.exception, f"Eccezione in Scout -> Advisor: {at.exception}"
        at.button(key="scout_back_from_utility_btn").click()
        at.run()
        assert not at.exception

        # Navigazione tab Rose -> Hub Le mie squadre -> Dettaglio (Formazione / Rosa / Analisi Lega)
        at.button(key="nav_rose").click()
        at.run()
        assert not at.exception, f"Eccezione in tab Rose Hub: {at.exception}"
        assert any("q-my-teams-hero" in m.value for m in at.markdown)
        assert any(b.key == "rose_hub_add_league_btn" for b in at.button)

        hero_btn = next(b for b in at.button if b.key and b.key.startswith("rose_hero_btn_"))
        hero_btn.click()
        at.run()
        assert not at.exception, f"Eccezione ingresso dettaglio squadra: {at.exception}"
        assert any(b.key == "rose_back_to_hub_btn" for b in at.button)
        assert any("q-module-card" in m.value for m in at.markdown)
        assert any("CONSIGLIA" in m.value for m in at.markdown)
        assert any("q-pitch-wrap" in m.value for m in at.markdown)
        assert any("q-bench-grid" in m.value for m in at.markdown)

        # Switch a Rosa -> Verifica Gestisci giocatori -> Analisi Lega
        detail_radio = at.radio(key="rose_detail_radio")
        detail_radio.set_value("Rosa")
        at.run()
        assert not at.exception, f"Eccezione in Rose -> Rosa: {at.exception}"
        assert any(b.key == "rose_manage_players_btn" for b in at.button)

        at.radio(key="rose_detail_radio").set_value("Analisi Lega")
        at.run()
        assert not at.exception, f"Eccezione in Rose -> Analisi Lega: {at.exception}"
        assert any("q-oled-kpi-grid" in m.value for m in at.markdown)

        # Navigazione tab Cerca globale OLED (v5.0 Fase 5)
        at.button(key="nav_cerca").click()
        at.run()
        assert not at.exception, f"Eccezione in tab Cerca: {at.exception}"
        for nav_key in ("nav_home", "nav_scout", "nav_rose", "nav_cerca"):
            assert any(b.key == nav_key for b in at.button)
        empty_search_md = "\n".join(m.value for m in at.markdown)
        assert "Trova chi cerchi, con i dati che contano" in empty_search_md

        # Ricerca per ruolo ("attaccanti")
        at.text_input(key="global_search_q").input("attaccanti")
        at.run()
        assert not at.exception, f"Eccezione in ricerca ruolo: {at.exception}"
        assert any("q-scout-row" in m.value for m in at.markdown)
        assert any("Attaccanti" in m.value for m in at.markdown)

        # Azioni rapide: Profilo completo -> ← Torna ai risultati
        at.button(key="search_open_profile_btn").click()
        at.run()
        assert not at.exception, f"Eccezione apertura profilo inline da Cerca: {at.exception}"
        assert any("q-player-card" in m.value for m in at.markdown)
        at.button(key="search_back_to_results_btn").click()
        at.run()
        assert not at.exception
        assert any("q-scout-row" in m.value for m in at.markdown)

        # Azione rapida: Confronta 1 vs 1 -> apre lo strumento Confronta
        at.button(key="search_compare_player_btn").click()
        at.run()
        assert not at.exception
        assert any("Confronto Diretto 1 vs 1" in sh.value for sh in at.subheader)

        # Ritorno a Home
        at.button(key="nav_home").click()
        at.run()
        assert not at.exception
        assert any("q-home-header" in m.value for m in at.markdown)

    def test_demo_mode_full_app_and_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import app.main as app_main

        monkeypatch.setattr(app_main, "MASTER_PARQUET_PATH", tmp_path / "missing.parquet")
        monkeypatch.setattr(app_main, "DATA_ROSTERS_DIR", tmp_path / "empty_rosters")

        pq_path, roster_files, cal_path, is_demo = app_main._resolve_runtime_paths()
        assert is_demo is True
        assert pq_path.exists() and pq_path.name == "master_listone_demo.parquet"
        assert len(roster_files) == 1 and roster_files[0].name == "rosters_demo.json"
        assert cal_path.exists() and cal_path.name == "calendario_demo.csv"

        inj_path = app_main._resolve_infortuni_path(is_demo)
        assert inj_path.exists() and inj_path.name == "infortuni_demo.csv"

        rig_path = app_main._resolve_rigoristi_path(is_demo)
        assert rig_path.exists() and rig_path.name == "rigoristi_demo.csv"

        cl_path = app_main._resolve_changelog_path(is_demo)
        assert cl_path.exists() and cl_path.name == "listone_changelog_demo.csv"

        # Verifica helper salvataggio prima lega live (solo se parquet reale presente e data/rosters vuota)
        monkeypatch.delenv("QUANT_DEMO_MODE", raising=False)
        assert app_main._can_save_first_live_league(True) is False
        fake_pq = tmp_path / "master_listone.parquet"
        fake_pq.write_bytes(b"")
        empty_rosters = tmp_path / "empty_rosters_live"
        empty_rosters.mkdir(exist_ok=True)
        monkeypatch.setattr(app_main, "MASTER_PARQUET_PATH", fake_pq)
        monkeypatch.setattr(app_main, "DATA_ROSTERS_DIR", empty_rosters)
        assert app_main._can_save_first_live_league(True) is True
        assert app_main._can_save_first_live_league(False) is False
        monkeypatch.setenv("QUANT_DEMO_MODE", "1")
        assert app_main._can_save_first_live_league(True) is False
        monkeypatch.delenv("QUANT_DEMO_MODE", raising=False)

        demo_df = pd.read_parquet(pq_path)
        demo_rosters = load_roster_file(roster_files[0])
        assert len(demo_df) >= 200
        assert len(demo_rosters["rose"]) == 8
        assert "Alpha FC" in demo_rosters["rose"]
        for col in ("stato_infermeria", "diffidato", "rigorista_rank", "p_voto_auto", "p_start_auto", "titolarita_tag", "bug_badge"):
            assert col in demo_df.columns
        assert int((demo_df["stato_infermeria"] != "Disponibile").sum()) >= 8

        # Verifica rendering end-to-end v5.0 in Demo Mode
        monkeypatch.setenv("QUANT_DEMO_MODE", "1")
        app_path = Path(__file__).resolve().parent.parent / "app" / "main.py"
        at = AppTest.from_file(app_path, default_timeout=25)
        at.run()
        assert not at.exception, f"Eccezione in Demo Mode: {at.exception}"
        assert len(at.tabs) == 0

        home_md = "\n".join(m.value for m in at.markdown)
        assert "Fantallenatore" in home_md
        assert "Demo Mode" in home_md
        assert "q-quote" in home_md
        assert "Alpha FC" in home_md
        for tool_key in ("tool_asta", "tool_scambia", "tool_osservati", "tool_confronta"):
            assert any(b.key == tool_key for b in at.button)

        # Pannello ⚙️ Impostazioni + Aggiornamento Voti (FotMob) + Setup Guidato + ritorno
        at.button(key="home_settings_btn").click()
        at.run()
        assert not at.exception, f"Eccezione apertura Impostazioni: {at.exception}"
        settings_md = "\n".join(m.value for m in at.markdown)
        assert "Impostazioni" in settings_md
        assert "v5.2" in settings_md
        assert "Aggiornamento Voti (FotMob)" in settings_md
        assert "Aggiornamenti App (GitHub)" in settings_md
        assert "Backtesting & Calibrazione Modello" in "\n".join(exp.label for exp in at.expander)
        assert any(b.key == "settings_check_fotmob_btn" for b in at.button)
        assert any(b.key == "settings_check_github_btn" for b in at.button)
        assert any("Aggiorna Rose da Excel" in exp.label for exp in at.expander)
        assert any(b.key == "settings_open_wizard_btn" for b in at.button)
        assert "MAE" in settings_md and "Bias (FM - xFM)" in settings_md

        # Clic su Controlla ora con FotMob e Controlla aggiornamenti GitHub in Demo Mode (offline-safe)
        at.button(key="settings_check_fotmob_btn").click()
        at.run()
        assert not at.exception
        at.button(key="settings_check_github_btn").click()
        at.run()
        assert not at.exception
        at.slider(key="settings_bt_min_pv").set_value(8)
        at.run()
        assert not at.exception

        at.button(key="settings_open_wizard_btn").click()
        at.run()
        assert not at.exception, f"Eccezione apertura Setup Guidato: {at.exception}"
        wiz_md = "\n".join(m.value for m in at.markdown)
        assert "Setup Guidato & Centro Dati" in wiz_md
        assert "q-wizard-steps" in wiz_md
        assert any(ti.key == "wizard_manager_name" for ti in at.text_input)

        at.button(key="wizard_back_to_dashboard_btn").click()
        at.run()
        assert not at.exception, f"Eccezione ritorno da Setup Guidato: {at.exception}"
        assert any("Impostazioni" in m.value for m in at.markdown)

        at.button(key="settings_back_btn").click()
        at.run()
        assert not at.exception, f"Eccezione chiusura Impostazioni: {at.exception}"
        assert any("q-home-header" in m.value for m in at.markdown)

        # Strumento 1 da Home: su squadra popolata (Alpha FC) apre Asta di Riparazione
        at.button(key="tool_asta").click()
        at.run()
        assert not at.exception, f"Eccezione apertura Asta di Riparazione: {at.exception}"
        asta_md = "\n".join(m.value for m in at.markdown)
        assert "Asta di Riparazione" in asta_md
        assert "Budget & Crediti Manuali" in asta_md
        assert "Target Svincolati" in asta_md
        assert any(ni.key == "repair_base_credits_Alpha FC" for ni in at.number_input)
        assert any(ms.key == "repair_cuts_multiselect_Alpha FC" for ms in at.multiselect)
        # Seleziona un taglio e verifica comparsa input manuale rimborso
        demo_first_player = load_roster_file(roster_files[0])["rose"]["Alpha FC"][0]["nome"]
        at.multiselect(key="repair_cuts_multiselect_Alpha FC").select(demo_first_player)
        at.run()
        assert not at.exception
        assert any(ni.key and ni.key.startswith("repair_refund_Alpha FC_") for ni in at.number_input)
        # Verifica toggle override manuale totale
        at.checkbox(key="repair_override_toggle_Alpha FC").check()
        at.run()
        assert not at.exception
        assert any("Override manuale attivo" in m.value for m in at.markdown)
        at.button(key="home_tool_back_btn").click()
        at.run()
        assert not at.exception and any("q-home-header" in m.value for m in at.markdown)

        # Flusso Bivio nuova lega vuota -> Asta da 0 (con analizzatore Max Bid + Preso/Lascia/Annulla)
        at_scr = AppTest.from_file(app_path, default_timeout=25)
        at_scr.run()
        at_scr.button(key="nav_rose").click()
        at_scr.run()
        at_scr.button(key="rose_hub_add_league_btn").click()
        at_scr.run()
        at_scr.button(key="mb_apply_step1_btn").click()
        at_scr.run()
        assert not at_scr.exception
        assert any(b.key == "bivio_manual_roster_btn" for b in at_scr.button)
        assert any(b.key == "bivio_scratch_auction_btn" for b in at_scr.button)
        at_scr.button(key="bivio_scratch_auction_btn").click()
        at_scr.run()
        assert not at_scr.exception, f"Eccezione avvio Asta da 0: {at_scr.exception}"
        scr_md = "\n".join(m.value for m in at_scr.markdown)
        assert "Asta da 0" in scr_md
        assert "q-auction-analyzer" in scr_md
        assert "Max Bid Dinamica" in scr_md
        assert "q-auction-role-grid" in scr_md
        assert "q-table-power-bar" in scr_md
        assert "q-opp-table" in scr_md
        assert any(b.key == "scratch_opp_buy_btn" for b in at_scr.button)

        # Assegna un giocatore ad un avversario -> sparisce dal pool -> Undo lo ripristina
        called_before = at_scr.selectbox(key="scratch_called_player").value
        at_scr.button(key="scratch_opp_buy_btn").click()
        at_scr.run()
        assert not at_scr.exception
        assert called_before not in at_scr.selectbox(key="scratch_called_player").options
        assert any("1 ad avversari" in m.value for m in at_scr.markdown)
        at_scr.button(key="scratch_undo_btn").click()
        at_scr.run()
        assert not at_scr.exception
        assert called_before in at_scr.selectbox(key="scratch_called_player").options

        at_scr.button(key="scratch_buy_btn").click()
        at_scr.run()
        assert not at_scr.exception
        assert at_scr.session_state["demo_roster_override"] is not None
        at_scr.button(key="scratch_pass_btn").click()
        at_scr.run()
        assert not at_scr.exception
        at_scr.button(key="scratch_undo_btn").click()
        at_scr.run()
        assert not at_scr.exception

        # Strumento 2 da Home: Scambia + Intoccabili + flusso 2-clic Demo + ← Home
        at.button(key="tool_scambia").click()
        at.run()
        assert not at.exception, f"Eccezione apertura Scambia: {at.exception}"
        assert any("Intoccabili" in ms.label for ms in at.multiselect)

        demo_rosters_now = load_roster_file(roster_files[0])
        teams_t = list(demo_rosters_now["rose"].keys())
        t_a, t_b = teams_t[0], teams_t[1]
        by_name_demo = demo_df.set_index("Nome")

        def _pick_role(team_key: str, role: str) -> str:
            for item in demo_rosters_now["rose"][team_key]:
                nm = item["nome"] if isinstance(item, dict) else str(item)
                if nm in by_name_demo.index and str(by_name_demo.loc[nm, "R"]) == role:
                    return nm
            raise AssertionError(f"Nessun {role} trovato in {team_key}")

        p_out = _pick_role(t_a, "C")
        p_in = _pick_role(t_b, "C")
        at.selectbox(key="manual_trade_opp").select(t_b)
        at.multiselect(key="manual_trade_out").select(p_out)
        at.multiselect(key="manual_trade_in").select(p_in)
        at.button(key="eval_manual_trade_btn").click()
        at.run()
        assert not at.exception, f"Eccezione in valutazione scambio manuale: {at.exception}"
        at.button(key="trade_arm_apply_manual").click()
        at.run()
        assert not at.exception
        assert any("Conferma definitiva scambio" in w.value for w in at.warning)
        at.button(key="trade_commit_apply_manual").click()
        at.run()
        assert not at.exception
        overridden = at.session_state["demo_roster_override"]
        assert overridden is not None
        names_a = [p["nome"] for p in overridden["rose"][t_a]]
        names_b = [p["nome"] for p in overridden["rose"][t_b]]
        assert p_in in names_a and p_out not in names_a
        assert p_out in names_b and p_in not in names_b

        # v5.2 Fase 1 — Sotto-vista 🔍 Scova Scambi (Auto) + handoff ⚖️ Apri nel Simulatore
        at.radio(key="trades_main_subview").set_value("🔍 Scova Scambi (Auto)")
        at.run()
        assert not at.exception, f"Eccezione in Scova Scambi (Auto): {at.exception}"
        tf_md = "\n".join(m.value for m in at.markdown)
        assert "q-tf-needs-grid" in tf_md
        assert "Mappa Reparti Tua Rosa" in tf_md
        assert "q-tf-card" in tf_md

        at.pills(key="trade_finder_type_pill").set_value("2 vs 2 Incrociato")
        at.toggle(key="trade_finder_only_winwin").set_value(True)
        at.run()
        assert not at.exception, f"Eccezione filtri Scova Scambi: {at.exception}"

        # Disattiva solo Win-Win se necessario per avere almeno 1 card su cui testare il prefill
        at.toggle(key="trade_finder_only_winwin").set_value(False)
        at.run()
        assert not at.exception
        open_sim_btns = [b for b in at.button if b.key and b.key.startswith("tf_open_sim_")]
        assert len(open_sim_btns) >= 1
        open_sim_btns[0].click()
        at.run()
        assert not at.exception, f"Eccezione handoff Apri nel Simulatore: {at.exception}"
        assert at.radio(key="trades_main_subview").value == "⚖️ Simula Scambio Manuale"
        assert len(at.multiselect(key="manual_trade_out").value) >= 1
        assert len(at.multiselect(key="manual_trade_in").value) >= 1

        at.button(key="home_tool_back_btn").click()
        at.run()
        assert not at.exception and any("q-home-header" in m.value for m in at.markdown)

        # Strumento 3 da Home: Osservati (CRUD in Demo Mode) + ← Home
        at.button(key="tool_osservati").click()
        at.run()
        assert not at.exception, f"Eccezione in Osservati (Demo Mode): {at.exception}"
        assert any("Nessuna lista" in md.value for md in at.markdown)
        at.text_input(key="wl_new_list_name").input("Target Demo")
        at.button(key="wl_create_btn").click()
        at.run()
        assert not at.exception
        at.button(key="wl_add_player_btn").click()
        at.run()
        assert not at.exception
        assert any("q-scout-row" in md.value for md in at.markdown)
        at.button(key="wl_delete_list_btn").click()
        at.run()
        assert not at.exception
        at.button(key="home_tool_back_btn").click()
        at.run()
        assert not at.exception and any("q-home-header" in m.value for m in at.markdown)

        # Strumento 4 da Home: Confronta 1 vs 1 (Prossima giornata <-> Stagione) + ← Home
        at.button(key="tool_confronta").click()
        at.run()
        assert not at.exception, f"Eccezione in Confronta (Demo Mode): {at.exception}"
        assert any("Confronto Diretto 1 vs 1" in sh.value for sh in at.subheader)
        assert any("q-cmp-sym-row" in md.value for md in at.markdown)
        assert any("Verdetto 1 vs 1" in md.value for md in at.markdown)
        assert any("Condividi PNG" in (db.label or "") for db in at.download_button)
        at.radio(key="cmp_subview_mode").set_value("Stagione")
        at.run()
        assert not at.exception, f"Eccezione in Confronto -> Stagione: {at.exception}"
        assert any("MVnoB" in md.value for md in at.markdown)
        at.button(key="home_tool_back_btn").click()
        at.run()
        assert not at.exception and any("q-home-header" in m.value for m in at.markdown)

        # Tab Scout v5.0 Fase 4: listone, Filtra, Aggiungi indicatore, Ordinamento, Squadre, Allenatori
        at.button(key="nav_scout").click()
        at.run()
        assert not at.exception
        assert any("q-scout-row" in m.value for m in at.markdown)
        assert any('class="q-scout-stat-box q-scout-stat-empty"' in m.value for m in at.markdown)
        assert any('class="q-scout-slot-badge"' in m.value for m in at.markdown)
        assert any(b.key == "scout_toggle_indicators_btn" and "(0/2)" in b.label for b in at.button)

        # Drawer Filtra: seleziona 1° Slot e FM >5.50 -> Applica -> Reset
        at.button(key="scout_toggle_filters_btn").click()
        at.run()
        assert not at.exception
        at.pills(key="scout_flt_slots_pills").set_value(["1° Slot"])
        at.pills(key="scout_flt_fm_pills").set_value(">5.50")
        at.button(key="scout_filters_apply_btn").click()
        at.run()
        assert not at.exception
        assert any("Filtra (2)" in b.label for b in at.button if b.key == "scout_toggle_filters_btn")
        at.button(key="scout_toggle_filters_btn").click()
        at.run()
        at.button(key="scout_filters_reset_btn").click()
        at.button(key="scout_filters_apply_btn").click()
        at.run()
        assert not at.exception

        # Drawer Aggiungi indicatore: 5 categorie OLED -> seleziona FM e FIA -> Aggiorna
        at.button(key="scout_toggle_indicators_btn").click()
        at.run()
        assert not at.exception
        ind_md = "\n".join(m.value for m in at.markdown)
        for cat in ("Principali", "Previsionali", "Valori di acquisto", "Stato attuale", "Prestazioni All Time"):
            assert cat in ind_md
        at.button(key="ind_btn_FM").click()
        at.run()
        at.button(key="ind_btn_FIA").click()
        at.run()
        at.button(key="scout_indicators_apply_btn").click()
        at.run()
        assert not at.exception
        assert any(b.key == "scout_toggle_indicators_btn" and "(2/2)" in b.label for b in at.button)
        assert not any('class="q-scout-stat-box q-scout-stat-empty"' in m.value for m in at.markdown)

        # Ordinamento + inversione direzione + Vista Tabella
        at.selectbox(key="scout_sort_by").select("FIA")
        at.button(key="scout_sort_dir_btn").click()
        at.run()
        assert not at.exception
        at.radio(key="listone_display_mode").set_value("Vista Tabella")
        at.run()
        assert not at.exception

        # Switch listone -> Squadre e Allenatori
        at.selectbox(key="scout_listone_select").select("Squadre")
        at.run()
        assert not at.exception and any("q-dark-pitch" in m.value for m in at.markdown)
        at.radio(key="team_detail_subview").set_value("Rosa")
        at.run()
        assert not at.exception and any("q-scout-row" in m.value for m in at.markdown)
        at.radio(key="team_detail_subview").set_value("Stagione")
        at.run()
        assert not at.exception and any("q-oled-kpi-grid" in m.value for m in at.markdown)
        at.selectbox(key="scout_listone_select").select("Allenatori")
        at.run()
        assert not at.exception and any("q-coach-row" in m.value for m in at.markdown)
        at.radio(key="coach_detail_subview").set_value("Impatto & Statistiche")
        at.run()
        assert not at.exception and any("q-fia-grid" in m.value for m in at.markdown)

        # Tab Rose v5.0 Fase 2: Hub -> Dettaglio (Formazione, Modulo switch, Elenco, Capitano/Switch, Rosa, Analisi Lega)
        at.button(key="nav_rose").click()
        at.run()
        assert not at.exception
        assert any("q-my-teams-hero" in md.value for md in at.markdown)
        assert any(b.key == "rose_hub_add_league_btn" for b in at.button)

        at.button(key="rose_hero_btn_rosters_demo").click()
        at.run()
        assert not at.exception
        assert any(b.key == "rose_back_to_hub_btn" for b in at.button)
        assert any("q-module-card" in md.value for md in at.markdown)
        assert any("CONSIGLIA" in md.value for md in at.markdown)
        assert any("q-bench-grid" in md.value for md in at.markdown)
        assert any(b.key == "lineup_sync_probabili_btn_Alpha FC" for b in at.button)
        assert any("Condividi PNG" in (db.label or "") for db in at.download_button)
        at.button(key="lineup_sync_probabili_btn_Alpha FC").click()
        at.run()
        assert not at.exception, f"Eccezione in Sync Probabili Demo: {at.exception}"

        # Clic su un'altra card modulo
        mod_btns = [b for b in at.button if b.key and b.key.startswith("mod_btn_Alpha FC_")]
        assert len(mod_btns) >= 2
        mod_btns[1].click()
        at.run()
        assert not at.exception and any("q-pitch-wrap" in md.value for md in at.markdown)

        # Capitano & Switch dentro expander MC
        at.checkbox(key="opt_use_captain_Alpha FC").check()
        at.checkbox(key="opt_use_switch_Alpha FC").check()
        at.run()
        assert not at.exception
        assert any("Capitano" in md.value for md in at.markdown)
        assert any("Switch" in md.value for md in at.markdown)

        # Switch Formazione -> Elenco (FVA & XTIT)
        at.radio(key="lineup_subview_Alpha FC").set_value("Elenco")
        at.run()
        assert not at.exception
        elenco_md = "\n".join(m.value for m in at.markdown)
        assert "q-elenco-row" in elenco_md
        assert "FVA" in elenco_md and "XTIT" in elenco_md

        # Switch Dettaglio -> Rosa -> Gestisci giocatori (apre Compositore Step 2)
        at.radio(key="rose_detail_radio").set_value("Rosa")
        at.run()
        assert not at.exception
        assert any("q-scout-row" in md.value for md in at.markdown)
        at.button(key="rose_manage_players_btn").click()
        at.run()
        assert not at.exception
        assert any("Step 2 — Composizione Rose" in md.value for md in at.markdown)

        # Torna all'Hub -> Analisi Lega e verifica ritorno da Home card diretta
        at.button(key="rose_builder_back_btn").click()
        at.run()
        assert not at.exception and any("q-my-teams-hero" in md.value for md in at.markdown)

        at.button(key="rose_hub_add_league_btn").click()
        at.run()
        assert not at.exception and any("Step 1 — Impostazioni Lega" in md.value for md in at.markdown)
        at.button(key="mb_apply_step1_btn").click()
        at.run()
        assert not at.exception and any("Step 2 — Composizione Rose" in md.value for md in at.markdown)
        at.button(key="mb_add_player_btn").click()
        at.run()
        assert not at.exception
        at.button(key="mb_save_activate_btn").click()
        at.run()
        assert not at.exception
        assert at.session_state["demo_roster_override"]["source_filename"] == "manual_builder"

        # Clic diretto da Home su card lega -> atterra nel dettaglio con "← Le mie squadre"
        at.button(key="nav_home").click()
        at.run()
        assert not at.exception
        at.button(key="home_league_rosters_demo").click()
        at.run()
        assert not at.exception and any(b.key == "rose_back_to_hub_btn" for b in at.button)

        # Tab Cerca OLED (Demo Mode): hero vuota, ruolo, profilo inline, + Osservati in sessione, Confronta
        at.button(key="nav_cerca").click()
        at.run()
        assert not at.exception
        assert any("Trova chi cerchi, con i dati che contano" in m.value for m in at.markdown)
        at.text_input(key="global_search_q").input("attaccanti")
        at.run()
        assert not at.exception and any("q-scout-row" in m.value for m in at.markdown)
        at.button(key="search_add_watchlist_btn").click()
        at.run()
        assert not at.exception
        assert "demo_watchlists" in at.session_state
        assert len(at.session_state["demo_watchlists"]["lists"]) >= 1

        # v5.1 Fase 1 — Hub Momentum & Occasioni (da Home e da Scout, 100% Demo Mode)
        at.button(key="nav_home").click()
        at.run()
        assert not at.exception
        home_mom_md = "\n".join(m.value for m in at.markdown)
        assert "q-momentum-home-card" in home_mom_md
        assert "In fiamme:" in home_mom_md
        assert "Buy-Low:" in home_mom_md
        assert any(b.key == "home_open_momentum_btn" for b in at.button)

        at.button(key="home_open_momentum_btn").click()
        at.run()
        assert not at.exception, f"Eccezione apertura Momentum da Home: {at.exception}"
        assert any(b.key == "momentum_back_btn" and "Home" in b.label for b in at.button)
        assert any("q-own-pill" in m.value for m in at.markdown)

        # Switch tra le 4 sotto-tab + filtri ruolo e ambito
        for tab_lbl in ("💎 Buy-Low", "📈 Sell-High", "❄️ In Calo", "🔥 In Fiamme"):
            at.radio(key="momentum_board_tab").set_value(tab_lbl)
            at.run()
            assert not at.exception, f"Eccezione in Momentum -> {tab_lbl}: {at.exception}"

        at.pills(key="momentum_role_pill").set_value("A")
        at.pills(key="momentum_scope_pill").set_value("Mia Rosa")
        at.run()
        assert not at.exception
        at.pills(key="momentum_role_pill").set_value("Tutti")
        at.pills(key="momentum_scope_pill").set_value("Tutti")
        at.run()
        assert not at.exception

        # Profilo completo inline + ritorno + + Osservati in Demo Mode
        at.button(key="momentum_open_profile_btn").click()
        at.run()
        assert not at.exception and any("q-player-card" in m.value for m in at.markdown)
        at.button(key="momentum_back_from_profile_btn").click()
        at.run()
        assert not at.exception
        at.button(key="momentum_watchlist_btn").click()
        at.run()
        assert not at.exception

        # Rientro ← Home
        at.button(key="momentum_back_btn").click()
        at.run()
        assert not at.exception and any("q-home-header" in m.value for m in at.markdown)

        # Ingresso da Scout -> 🔥 Momentum -> rientro ← Torna a Scout
        at.button(key="nav_scout").click()
        at.run()
        assert not at.exception
        at.button(key="scout_open_momentum_btn").click()
        at.run()
        assert not at.exception
        assert any(b.key == "momentum_back_btn" and "Torna a Scout" in b.label for b in at.button)
        at.button(key="momentum_back_btn").click()
        at.run()
        assert not at.exception and any("q-scout-row" in m.value for m in at.markdown)

        # v5.1 Fase 2 — Scout -> Calendario (Matrice FDR & Griglia Portieri) su Demo pulito (Alpha FC con 3 P)
        at_cal = AppTest.from_file(app_path, default_timeout=25)
        at_cal.run()
        at_cal.button(key="nav_scout").click()
        at_cal.run()
        at_cal.selectbox(key="scout_listone_select").select("Calendario")
        at_cal.run()
        assert not at_cal.exception, f"Eccezione in Scout -> Calendario: {at_cal.exception}"
        assert any("q-fdr-table" in m.value for m in at_cal.markdown)
        for hor in ("Prossime 8", "Prossime 10", "Prossime 5"):
            at_cal.pills(key="calendar_fdr_horizon_pill").set_value(hor)
            at_cal.run()
            assert not at_cal.exception
        at_cal.pills(key="calendar_fdr_scope_pill").set_value("Solo squadre nella mia rosa")
        at_cal.run()
        assert not at_cal.exception and any("q-fdr-table" in m.value for m in at_cal.markdown)

        at_cal.radio(key="calendar_subview_tab").set_value("🧤 Griglia Portieri")
        at_cal.run()
        assert not at_cal.exception, f"Eccezione in Griglia Portieri: {at_cal.exception}"
        gk_md = "\n".join(m.value for m in at_cal.markdown)
        assert "q-gk-card" in gk_md
        assert "I tuoi Portieri" in gk_md
        at_cal.toggle(key="calendar_gk_top10_lowcost").set_value(True)
        at_cal.run()
        assert not at_cal.exception and any("q-gk-card" in m.value for m in at_cal.markdown)

        # Pulsante 📅 Calendario & Portieri da Rose -> Formazione
        at_cal.button(key="nav_rose").click()
        at_cal.run()
        at_cal.button(key="rose_hero_btn_rosters_demo").click()
        at_cal.run()
        assert not at_cal.exception
        at_cal.button(key="lineup_open_calendar_btn_Alpha FC").click()
        at_cal.run()
        assert not at_cal.exception
        assert any("q-fdr-table" in m.value for m in at_cal.markdown)

    def test_rose_hub_empty_and_multi_league(self) -> None:
        # 1. 0 leghe: empty state + "+ Aggiungi"
        def _hub_empty() -> None:
            from app.tab_rose import render_my_teams_hub

            render_my_teams_hub([], {"manager_name": None, "league_usage": {}}, is_demo=True)

        at_empty = AppTest.from_function(_hub_empty, default_timeout=20)
        at_empty.run()
        assert not at_empty.exception
        assert any("Nessuna squadra configurata" in m.value for m in at_empty.markdown)
        assert any(b.key == "rose_hub_add_league_btn" for b in at_empty.button)

        # 2. 3 leghe: 1 Hero Card + 2 Tile Card + "+ Aggiungi"
        def _hub_three() -> None:
            from app.tab_rose import render_my_teams_hub

            leagues = [
                {"stem": "l1", "league_name": "Lega 1", "team": "Alpha FC", "players": 25, "is_active": True},
                {"stem": "l2", "league_name": "Lega 2", "team": "Beta FC", "players": 25, "is_active": False},
                {"stem": "l3", "league_name": "Lega 3", "team": "Gamma FC", "players": 24, "is_active": False},
            ]
            profile = {
                "manager_name": "Tester",
                "league_usage": {
                    "l2": {"count": 10, "last_used": "2026-02-02T00:00:00+00:00"},
                    "l1": {"count": 4, "last_used": "2026-02-01T00:00:00+00:00"},
                },
            }
            render_my_teams_hub(leagues, profile, is_demo=True)

        at_three = AppTest.from_function(_hub_three, default_timeout=20)
        at_three.run()
        assert not at_three.exception
        btn_keys = {b.key for b in at_three.button}
        assert "rose_hero_btn_l2" in btn_keys
        assert "rose_tile_btn_l1" in btn_keys
        assert "rose_tile_btn_l3" in btn_keys
        assert "rose_hub_add_league_btn" in btn_keys

    def test_home_my_rosters_empty_state_and_multi_league(self) -> None:
        # 1. Empty state (0 leghe): mostra "+ Inserisci" e nessun "Mostra tutte"
        def _render_empty() -> None:
            from app.tab_home import render_my_rosters_section

            render_my_rosters_section([], {"manager_name": None, "league_usage": {}}, is_demo=True)

        at_empty = AppTest.from_function(_render_empty, default_timeout=20)
        at_empty.run()
        assert not at_empty.exception
        assert any("Nessuna rosa ancora" in m.value for m in at_empty.markdown)
        assert any(b.key == "home_add_league_btn" for b in at_empty.button)
        assert not any(b.key == "home_show_all_btn" for b in at_empty.button)

        # 2. Una sola lega: nessun "Mostra tutte"
        def _render_one() -> None:
            from app.tab_home import render_my_rosters_section

            leagues = [{"stem": "solo", "league_name": "Solo Lega", "team": "Alpha FC", "players": 25, "is_active": True}]
            render_my_rosters_section(leagues, {"manager_name": None, "league_usage": {}}, is_demo=True)

        at_one = AppTest.from_function(_render_one, default_timeout=20)
        at_one.run()
        assert not at_one.exception
        assert not any(b.key == "home_show_all_btn" for b in at_one.button)
        assert any(b.key == "home_league_solo" for b in at_one.button)

        # 3. Più di 1 lega (4 leghe): mostra "Mostra tutte ›" e top 3 più usate
        def _render_many() -> None:
            from app.tab_home import render_my_rosters_section

            leagues = [
                {"stem": "l1", "league_name": "Lega 1", "team": "Team 1", "players": 25, "is_active": False},
                {"stem": "l2", "league_name": "Lega 2", "team": "Team 2", "players": 25, "is_active": True},
                {"stem": "l3", "league_name": "Lega 3", "team": "Team 3", "players": 25, "is_active": False},
                {"stem": "l4", "league_name": "Lega 4", "team": "Team 4", "players": 25, "is_active": False},
            ]
            profile = {
                "manager_name": "Tester",
                "league_usage": {
                    "l4": {"count": 5, "last_used": "2026-02-01T00:00:00+00:00"},
                    "l2": {"count": 3, "last_used": "2026-02-01T00:00:00+00:00"},
                    "l3": {"count": 2, "last_used": "2026-02-01T00:00:00+00:00"},
                },
            }
            render_my_rosters_section(leagues, profile, is_demo=True)

        at_many = AppTest.from_function(_render_many, default_timeout=20)
        at_many.run()
        assert not at_many.exception
        assert any(b.key == "home_show_all_btn" for b in at_many.button)
        league_btns = {b.key for b in at_many.button if b.key and b.key.startswith("home_league_")}
        assert league_btns == {"home_league_l4", "home_league_l2", "home_league_l3"}

    def test_first_launch_auto_wizard_and_demo_bypass(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import app.main as app_main

        monkeypatch.delenv("QUANT_DEMO_MODE", raising=False)
        monkeypatch.setattr(app_main, "DATA_DIR", tmp_path)
        monkeypatch.setattr(app_main, "MASTER_PARQUET_PATH", tmp_path / "processed" / "master_listone.parquet")
        monkeypatch.setattr(app_main, "DATA_ROSTERS_DIR", tmp_path / "rosters")

        def _run_app() -> None:
            import app.main as _m

            _m.main()

        at = AppTest.from_function(_run_app, default_timeout=25)
        at.run()
        assert not at.exception, f"Eccezione auto-wizard primo avvio: {at.exception}"
        assert len(at.tabs) == 0
        md = "\n".join(m.value for m in at.markdown)
        assert "Setup Guidato & Centro Dati" in md
        assert "q-wizard-steps" in md

        at.button(key="wizard_explore_demo_btn").click()
        at.run()
        assert not at.exception, f"Eccezione bypass Demo Mode da wizard: {at.exception}"
        assert len(at.tabs) == 0
        home_md = "\n".join(m.value for m in at.markdown)
        assert "Demo Mode" in home_md
        assert "q-home-header" in home_md
        for nav_key in ("nav_home", "nav_scout", "nav_rose", "nav_cerca"):
            assert any(b.key == nav_key for b in at.button)
