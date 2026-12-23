"""Test unitari offline per engine/release_checker.py (zero chiamate di rete)."""

from __future__ import annotations

import types
from pathlib import Path

import engine
from engine.release_checker import (
    check_app_update,
    detect_github_repo_from_git,
    fetch_latest_github_release,
    inspect_git_update_readiness,
    is_newer_version,
    parse_semver,
    run_safe_git_fast_forward,
)


class TestSemver:
    def test_parse_and_compare_semver(self) -> None:
        assert parse_semver("v5.2") == (5, 2, 0)
        assert parse_semver("v5.2.0") == (5, 2, 0)
        assert parse_semver("5.1.3-beta") == (5, 1, 3)
        assert parse_semver("invalid") == (0, 0, 0)

        assert is_newer_version("v5.3.0", "v5.2") is True
        assert is_newer_version("v5.2.1", "v5.2.0") is True
        assert is_newer_version("v5.2.0", "v5.2") is False
        assert is_newer_version("v5.1.9", "v5.2.0") is False


class TestDetectGithubRepo:
    def test_https_ssh_non_github_missing_and_env_override(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.delenv("ALGO_GITHUB_REPO", raising=False)
        assert detect_github_repo_from_git(repo_dir=tmp_path) is None

        git_dir = tmp_path / ".git"
        git_dir.mkdir()
        (git_dir / "config").write_text(
            '[remote "origin"]\n\turl = https://github.com/example-org/example-app.git\n',
            encoding="utf-8",
        )
        assert detect_github_repo_from_git(repo_dir=tmp_path) == "example-org/example-app"

        (git_dir / "config").write_text(
            '[remote "origin"]\n\turl = git@github.com:example-org/example-app.git\n',
            encoding="utf-8",
        )
        assert detect_github_repo_from_git(repo_dir=tmp_path) == "example-org/example-app"

        (git_dir / "config").write_text(
            '[remote "origin"]\n\turl = https://gitlab.com/example-org/example-app.git\n',
            encoding="utf-8",
        )
        assert detect_github_repo_from_git(repo_dir=tmp_path) is None

        assert detect_github_repo_from_git(repo_dir=tmp_path, env_override="custom-org/custom-repo") == "custom-org/custom-repo"


class TestFetchAndCheckUpdate:
    def test_fetch_release_fallback_tags_and_timeout(self) -> None:
        def _release_fetcher(url: str, timeout: float):
            assert "releases/latest" in url
            return {
                "tag_name": "v5.3.0",
                "name": "Release v5.3.0",
                "html_url": "https://github.com/example-org/example-app/releases/tag/v5.3.0",
                "published_at": "2026-12-23T12:00:00Z",
                "body": "Nuove feature di esempio.",
            }

        rel = fetch_latest_github_release("example-org/example-app", fetcher=_release_fetcher)
        assert rel is not None and rel["tag"] == "v5.3.0"

        def _tags_fallback_fetcher(url: str, timeout: float):
            if "releases/latest" in url:
                return None
            return [{"name": "v5.4.0"}]

        rel_tag = fetch_latest_github_release("example-org/example-app", fetcher=_tags_fallback_fetcher)
        assert rel_tag is not None and rel_tag["tag"] == "v5.4.0"

        def _timeout_fetcher(url: str, timeout: float):
            raise TimeoutError("offline")

        assert fetch_latest_github_release("example-org/example-app", fetcher=_timeout_fetcher) is None

    def test_check_app_update_all_five_statuses(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.delenv("ALGO_GITHUB_REPO", raising=False)
        assert check_app_update("v5.2", repo_dir=tmp_path, fetch_online=False)["status"] == "unchecked"
        assert check_app_update("v5.2", repo_dir=tmp_path, fetch_online=True)["status"] == "unconfigured"
        assert (
            check_app_update(
                "v5.2",
                repo_slug="example-org/example-app",
                fetch_online=True,
                fetcher=lambda u, t: None,
            )["status"]
            == "offline"
        )
        assert (
            check_app_update(
                "v5.2",
                repo_slug="example-org/example-app",
                fetch_online=True,
                fetcher=lambda u, t: {"tag_name": "v5.2.0", "html_url": "https://example.invalid"},
            )["status"]
            == "up_to_date"
        )
        upd = check_app_update(
            "v5.2",
            repo_slug="example-org/example-app",
            fetch_online=True,
            fetcher=lambda u, t: {"tag_name": "v5.3.0", "html_url": "https://example.invalid"},
        )
        assert upd["status"] == "update_available"
        assert upd["latest_version"] == "v5.3.0"


class TestSafeGitFastForward:
    def test_not_git_dirty_clean_and_error(self, tmp_path: Path) -> None:
        # 1. non-git directory
        assert inspect_git_update_readiness(tmp_path)["status"] == "not_git"
        assert run_safe_git_fast_forward(tmp_path)["status"] == "not_git"

        # 2. dirty repo
        (tmp_path / ".git").mkdir()

        def _dirty_runner(cmd, cwd, timeout):
            return types.SimpleNamespace(returncode=0, stdout=" M app/main.py\n", stderr="")

        assert inspect_git_update_readiness(tmp_path, runner=_dirty_runner)["status"] == "dirty"
        res_dirty = run_safe_git_fast_forward(tmp_path, runner=_dirty_runner)
        assert res_dirty["ok"] is False and res_dirty["status"] == "dirty"

        # 3. clean repo -> updated
        calls = []

        def _clean_runner(cmd, cwd, timeout):
            calls.append(cmd)
            if cmd[1] == "status":
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")
            return types.SimpleNamespace(returncode=0, stdout="Fast-forward\n", stderr="")

        res_ok = run_safe_git_fast_forward(tmp_path, runner=_clean_runner)
        assert res_ok["ok"] is True and res_ok["status"] == "updated"
        assert ["git", "pull", "--ff-only"] in calls

        # 4. clean repo -> pull error
        def _fail_runner(cmd, cwd, timeout):
            if cmd[1] == "status":
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")
            return types.SimpleNamespace(returncode=1, stdout="", stderr="merge conflict")

        res_err = run_safe_git_fast_forward(tmp_path, runner=_fail_runner)
        assert res_err["ok"] is False and res_err["status"] == "error"

    def test_exports_present(self) -> None:
        for nm in (
            "parse_semver",
            "is_newer_version",
            "detect_github_repo_from_git",
            "fetch_latest_github_release",
            "check_app_update",
            "inspect_git_update_readiness",
            "run_safe_git_fast_forward",
        ):
            assert hasattr(engine, nm)
