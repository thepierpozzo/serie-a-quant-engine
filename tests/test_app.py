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
    def test_app_loads_all_seven_tabs_without_exceptions(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app" / "main.py"
        assert app_path.exists()

        real_master = Path("data/processed/master_listone.parquet")
        real_rosters_dir = Path("data/rosters")
        has_local_live = real_master.exists() and real_rosters_dir.exists() and any(
            real_rosters_dir.glob("*.json")
        )
        if not has_local_live:
            monkeypatch.setenv("QUANT_DEMO_MODE", "1")

        at = AppTest.from_file(app_path, default_timeout=25)
        at.run()

        assert not at.exception, f"Eccezione durante il caricamento di app/main.py: {at.exception}"
        assert len(at.tabs) == 7

        tab_labels = [t.label for t in at.tabs]
        assert any("Listone" in lbl for lbl in tab_labels)
        assert any("Rose" in lbl for lbl in tab_labels)
        assert any("Formazione" in lbl for lbl in tab_labels)
        assert any("Scambi" in lbl for lbl in tab_labels)
        assert any("Riparazione" in lbl for lbl in tab_labels)
        assert any("Infermeria" in lbl for lbl in tab_labels)
        assert any("Consigli" in lbl for lbl in tab_labels)

        # Verifica componenti Design System v2.9 (Hero Header, KPI Cards, Campo Tattico 2D)
        all_md = "\n".join(m.value for m in at.markdown)
        assert "q-hero" in all_md
        assert "q-kpi-grid" in all_md
        assert "q-pitch-wrap" in all_md

        # Verifica stato sidebar
        sidebar_md = "\n".join(m.value for m in at.sidebar.markdown)
        assert re.search(r"G = \d+ / 38", sidebar_md)
        assert "Infermeria Serie A" in sidebar_md

        # Verifica interazione Tab 1 (filtro ruolo + Stato Lega solo svincolati)
        at.selectbox(key="listone_role_filter").select("A")
        at.selectbox(key="listone_league_status").select("🟢 Solo Svincolati")
        at.run()
        assert not at.exception

        # Verifica interazione Tab 4 (clic su "Analizza Scambi") e presenza intoccabili
        assert any("Intoccabili" in ms.label for ms in at.multiselect)
        at.button(key="run_trades_btn").click()
        at.run()
        assert not at.exception
        assert len(at.expander) >= 2  # expander rosa manuale + almeno una proposta di scambio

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

        # Verifica rendering end-to-end dell'app in Demo Mode su tutte le 7 tab
        monkeypatch.setenv("QUANT_DEMO_MODE", "1")
        app_path = Path(__file__).resolve().parent.parent / "app" / "main.py"
        at = AppTest.from_file(app_path, default_timeout=25)
        at.run()
        assert not at.exception, f"Eccezione in Demo Mode: {at.exception}"
        assert len(at.tabs) == 7
        assert any("Demo Mode" in info.value for info in at.sidebar.info)
        assert any("Aggiorna Rose da Excel" in exp.label for exp in at.sidebar.expander)
        assert any("Trend Stagionale Giocatore" in md.value for md in at.markdown)
        assert any("Storico Variazioni Listone" in exp.label for exp in at.expander)
        assert any("Scheda Giocatore" in md.value for md in at.markdown)
        assert any("q-kpi-grid-6" in md.value for md in at.markdown)
        assert any("Intoccabili" in ms.label for ms in at.multiselect)

        # Verifica interazione Tab 1 OLED (Vista Card Scout default + switch Tabella)
        all_demo_md = "\n".join(m.value for m in at.markdown)
        assert "q-scout-row" in all_demo_md
        at.radio(key="listone_display_mode").set_value("Vista Tabella")
        at.run()
        assert not at.exception, f"Eccezione switch Vista Tabella: {at.exception}"

        # Verifica vista Squadre Serie A (Prossima / Rosa / Stagione)
        at.radio(key="listone_view_mode").set_value("Squadre")
        at.run()
        assert not at.exception, f"Eccezione in vista Squadre (Demo Mode): {at.exception}"
        squadre_prossima_md = "\n".join(m.value for m in at.markdown)
        assert "q-dark-pitch" in squadre_prossima_md
        assert "All." in squadre_prossima_md

        at.radio(key="team_detail_subview").set_value("Rosa")
        at.run()
        assert not at.exception, f"Eccezione in Squadre -> Rosa: {at.exception}"
        assert any("q-scout-row" in md.value for md in at.markdown)

        at.radio(key="team_detail_subview").set_value("Stagione")
        at.run()
        assert not at.exception, f"Eccezione in Squadre -> Stagione: {at.exception}"
        assert any("q-oled-kpi-grid" in md.value for md in at.markdown)

        # Verifica vista Allenatori (Stagione <-> Impatto & Statistiche)
        at.radio(key="listone_view_mode").set_value("Allenatori")
        at.run()
        assert not at.exception, f"Eccezione in vista Allenatori (Demo Mode): {at.exception}"
        coaches_season_md = "\n".join(m.value for m in at.markdown)
        assert "q-coach-row" in coaches_season_md
        assert "Formazione tipo" in coaches_season_md
        assert "q-dark-pitch" in coaches_season_md

        at.radio(key="coach_detail_subview").set_value("Impatto & Statistiche")
        at.run()
        assert not at.exception, f"Eccezione in Allenatori -> Impatto & Statistiche: {at.exception}"
        coaches_stats_md = "\n".join(m.value for m in at.markdown)
        assert "Modulo più utilizzato" in coaches_stats_md
        assert "q-fia-grid" in coaches_stats_md

        # Torna a Calciatori per test ordinamento/slot FIA e filtri v3.1
        at.radio(key="listone_view_mode").set_value("Calciatori")
        at.run()
        assert not at.exception
        at.selectbox(key="listone_sort_by").select("FIA")
        at.selectbox(key="scout_stat_1").select("FIA")
        at.run()
        assert not at.exception, f"Eccezione in ordinamento FIA (Demo Mode): {at.exception}"
        at.selectbox(key="listone_sort_by").select("Overall")
        at.selectbox(key="scout_stat_1").select("FM")
        at.run()
        assert not at.exception

        # Verifica interazione Tab 1 v3.1 (Stato Lega + Tag Rapidi + Changelog filter in Demo Mode)
        at.selectbox(key="listone_league_status").select("🟢 Solo Svincolati")
        at.multiselect(key="listone_quick_tags").select("⚡ Bug di Listone")
        at.selectbox(key="listone_changelog_type_filter").select("Cambi Quotazione")
        at.run()
        assert not at.exception, f"Eccezione nei filtri v3.1 Tab 1 (Demo Mode): {at.exception}"

        # Verifica attivazione Capitano/Vice e Switch in Tab 3 (Demo Mode)
        at.checkbox(key="opt_use_captain_Alpha FC").check()
        at.checkbox(key="opt_use_switch_Alpha FC").check()
        at.run()
        assert not at.exception, f"Eccezione con Capitano + Switch in Demo Mode: {at.exception}"
        assert any("Capitano" in md.value for md in at.markdown)
        assert any("Switch" in md.value for md in at.markdown)

        # Verifica attivazione Live Auction War Room in Tab 5 (Demo Mode) + HUD OLED v4.1
        at.radio(key="repair_view_mode").set_value("⚡ Live Auction War Room")
        at.run()
        assert not at.exception, f"Eccezione in Live Auction War Room (Demo Mode): {at.exception}"
        assert any("Radar Avversari" in md.value for md in at.markdown)
        tab5_md = "\n".join(m.value for m in at.markdown)
        assert "q-auction-role-grid" in tab5_md
        for hud_lbl in ("Crediti", "Chiamati", "Presi", "Lasciati"):
            assert hud_lbl in tab5_md

        # Verifica striscia "Le mie squadre" in Tab 2
        assert any("q-league-card" in md.value for md in at.markdown)
        assert any(b.key == "rosters_new_league_btn" for b in at.button)

        # Verifica Componi Lega Manualmente in Tab 2 (Demo Mode end-to-end)
        at.radio(key="rosters_view_mode").set_value("🛠️ Componi Lega Manualmente")
        at.run()
        assert not at.exception, f"Eccezione in Componi Lega Manualmente (Demo Mode): {at.exception}"
        assert any("Step 1 — Impostazioni Lega" in md.value for md in at.markdown)

        at.button(key="mb_apply_step1_btn").click()
        at.run()
        assert not at.exception, f"Eccezione in creazione bozza manuale (Demo Mode): {at.exception}"
        assert any("Step 2 — Composizione Rose" in md.value for md in at.markdown)

        at.button(key="mb_add_player_btn").click()
        at.run()
        assert not at.exception, f"Eccezione in aggiunta giocatore bozza manuale (Demo Mode): {at.exception}"

        at.button(key="mb_save_activate_btn").click()
        at.run()
        assert not at.exception, f"Eccezione in salvataggio lega Demo: {at.exception}"
        assert at.session_state["demo_roster_override"] is not None
        assert at.session_state["demo_roster_override"]["source_filename"] == "manual_builder"

        # Test Modifica Rapida Rosa Esistente in Tab 2 (Demo Mode)
        at.button(key="quick_edit_active_league_btn").click()
        at.run()
        assert not at.exception, f"Eccezione in modifica rapida lega Demo: {at.exception}"
        assert at.session_state["rosters_view_mode"] == "🛠️ Componi Lega Manualmente"
        assert at.session_state["manual_league_draft"] is not None
        assert at.session_state["mb_active_team"] in at.session_state["manual_league_draft"]["rose"]
        assert any("Step 2 — Composizione Rose" in md.value for md in at.markdown)

        # Test Osservati (CRUD in Demo Mode senza toccare data/rosters/)
        at.radio(key="listone_view_mode").set_value("Osservati")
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

        # Test Confronto Diretto 1 vs 1 in Tab 1 (Demo Mode: Prossima giornata <-> Stagione)
        at.radio(key="listone_view_mode").set_value("Confronto 1 vs 1")
        at.run()
        assert not at.exception, f"Eccezione in Confronto 1 vs 1 (Demo Mode): {at.exception}"
        assert any("Confronto Diretto 1 vs 1" in sh.value for sh in at.subheader)
        assert any("q-cmp-sym-row" in md.value for md in at.markdown)
        assert any("Verdetto 1 vs 1" in md.value for md in at.markdown)
        at.radio(key="cmp_subview_mode").set_value("Stagione")
        at.run()
        assert not at.exception, f"Eccezione in Confronto -> Stagione: {at.exception}"
        assert any("MVnoB" in md.value for md in at.markdown)

        # Test Flusso 2-clic Conferma & Applica Scambio in Tab 4 (Demo Mode)
        # Re-inizializza un'app pulita in Demo Mode con le rose complete
        at_trade = AppTest.from_file(app_path, default_timeout=25)
        at_trade.run()
        assert not at_trade.exception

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

        at_trade.selectbox(key="manual_trade_opp").select(t_b)
        at_trade.multiselect(key="manual_trade_out").select(p_out)
        at_trade.multiselect(key="manual_trade_in").select(p_in)
        at_trade.button(key="eval_manual_trade_btn").click()
        at_trade.run()
        assert not at_trade.exception, f"Eccezione in valutazione scambio manuale: {at_trade.exception}"

        # Clic 1: arma preview conferma
        at_trade.button(key="trade_arm_apply_manual").click()
        at_trade.run()
        assert not at_trade.exception, f"Eccezione al clic 1 applicazione scambio: {at_trade.exception}"
        assert any("Conferma definitiva scambio" in w.value for w in at_trade.warning)

        # Clic 2: conferma definitiva in Demo Mode (nessuna scrittura su disco)
        at_trade.button(key="trade_commit_apply_manual").click()
        at_trade.run()
        assert not at_trade.exception, f"Eccezione al clic 2 conferma scambio: {at_trade.exception}"
        overridden = at_trade.session_state["demo_roster_override"]
        assert overridden is not None
        names_a = [p["nome"] for p in overridden["rose"][t_a]]
        names_b = [p["nome"] for p in overridden["rose"][t_b]]
        assert p_in in names_a and p_out not in names_a
        assert p_out in names_b and p_in not in names_b

        # Verifica apertura Setup Guidato OLED dalla sidebar e ritorno alla dashboard
        at_wiz = AppTest.from_file(app_path, default_timeout=25)
        at_wiz.run()
        assert not at_wiz.exception
        assert len(at_wiz.tabs) == 7
        at_wiz.sidebar.button(key="sidebar_open_wizard_btn").click()
        at_wiz.run()
        assert not at_wiz.exception, f"Eccezione apertura Setup Guidato: {at_wiz.exception}"
        assert len(at_wiz.tabs) == 0
        wiz_md = "\n".join(m.value for m in at_wiz.markdown)
        assert "Setup Guidato & Centro Dati" in wiz_md
        assert "q-wizard-steps" in wiz_md

        at_wiz.button(key="wizard_back_to_dashboard_btn").click()
        at_wiz.run()
        assert not at_wiz.exception, f"Eccezione ritorno alla Dashboard: {at_wiz.exception}"
        assert len(at_wiz.tabs) == 7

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
        assert len(at.tabs) == 7
        assert any("Demo Mode" in info.value for info in at.sidebar.info)
