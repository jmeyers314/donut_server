"""Tests for the deployment manifest.

The diff's classification is the policy worth pinning: which differences fail
a comparison and which are only reported. Capture is tested against throwaway
git repos, since a checkout's identity is its HEAD plus its uncommitted
changes, and both have to be seen for a dirty tree to be comparable at all.
"""

from __future__ import annotations

import copy
import subprocess
from pathlib import Path

from lsst.ts.donut_server import manifest
from lsst.ts.donut_server.manifest import INFO, MISMATCH


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
    )


def _make_repo(path: Path) -> Path:
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    (path / ".gitignore").write_text("/stamps/\n")
    (path / "mod.py").write_text("x = 1\n")
    _git(path, "add", ".")
    _git(path, "commit", "-q", "-m", "init")
    return path


def _capture(tmp_path: Path, environ: dict) -> dict:
    # An empty prefix and site-packages, so the tests do not read the real env.
    empty = tmp_path / "empty"
    empty.mkdir(exist_ok=True)
    return manifest.capture(environ=environ, prefix=str(empty), site_packages=str(empty))


def _base() -> dict:
    """A minimal manifest with one tagged and one local product."""
    return {
        "schema": manifest.SCHEMA,
        "captured_at": "2026-12-11T00:00:00+00:00",
        "host": {"hostname": "h", "platform": "p", "python": "3.13"},
        "stack": {"rubin_env": "14.1.0 py313_0", "conda_prefix": "/c", "eups_path": "/e"},
        "products": {
            "afw": {"source": "eups", "version": "g1+2", "dir": "/e/afw"},
            "ts_wep": {
                "source": "local",
                "dir": "/src/ts_wep",
                "git": {"head": "a" * 40, "branch": "main", "dirty": False,
                        "diff_sha256": None, "untracked": {}},
            },
        },
        "conda": {"numpy": "2.3.4 py313_0"},
        "pip": {},
        "baseline": {"path": "/cfg/current.py", "resolved": "/cfg/unpaired.py", "sha256": "f" * 64},
        "env": {"DONUT_SERVER_REPLAY_DIR": "/replay"},
    }


def _severities(diffs: list) -> list[tuple[str, str, str]]:
    return [(d.section, d.name, d.severity) for d in diffs]


# --- capture -----------------------------------------------------------------


def test_setup_var_is_split_into_product_and_version() -> None:
    assert manifest.parse_setup_var("ts_wep LOCAL:/src/ts_wep -f Linux64 -Z (none)") == (
        "ts_wep", "LOCAL:/src/ts_wep",
    )
    assert manifest.parse_setup_var("afw g1+2 -f Linux64 -Z /e") == ("afw", "g1+2")
    assert manifest.parse_setup_var("") is None


def test_products_are_found_from_setup_vars(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path / "ts_wep")
    m = _capture(tmp_path, {
        "SETUP_TS_WEP": f"ts_wep LOCAL:{repo} -f Linux64 -Z (none)",
        "SETUP_AFW": "afw g1+2 -f Linux64 -Z /e",
        "AFW_DIR": "/e/afw",
        "SETUP_EUPS": "eups LOCAL:/c/eups -f (none) -Z (none)",
    })
    assert set(m["products"]) == {"afw", "ts_wep"}
    assert m["products"]["afw"] == {"source": "eups", "version": "g1+2", "dir": "/e/afw"}
    git = m["products"]["ts_wep"]["git"]
    assert git["branch"] == "main" and not git["dirty"] and git["diff_sha256"] is None


def test_edits_and_untracked_files_make_a_checkout_dirty_but_ignored_ones_do_not(
    tmp_path: Path,
) -> None:
    repo = _make_repo(tmp_path / "ts_wep")
    (repo / "stamps").mkdir()
    (repo / "stamps" / "out.fits").write_text("data")
    assert not manifest.git_state(str(repo))["dirty"]

    (repo / "mod.py").write_text("x = 2\n")
    (repo / "new.py").write_text("y = 1\n")
    git = manifest.git_state(str(repo))
    assert git["dirty"] and git["diff_sha256"] is not None
    assert list(git["untracked"]) == ["new.py"]


def test_a_local_product_outside_git_has_no_git_state(tmp_path: Path) -> None:
    assert manifest.git_state(str(tmp_path)) is None


def test_secret_looking_env_vars_are_left_out(tmp_path: Path) -> None:
    m = _capture(tmp_path, {
        "DONUT_SERVER_TOKEN": "hunter2",
        "DONUT_SERVER_REPLAY_DIR": "/replay",
        "HOME": "/home/x",
    })
    assert m["env"] == {"DONUT_SERVER_REPLAY_DIR": "/replay"}


def test_baseline_is_hashed_through_its_symlink(tmp_path: Path) -> None:
    (tmp_path / "unpaired.py").write_text('config.wfEstimationMode = "unpaired"\n')
    (tmp_path / "current.py").symlink_to("unpaired.py")
    b = manifest.capture_baseline({"DONUT_SERVER_BASELINE_CONFIG": str(tmp_path / "current.py")})
    assert b["resolved"] == str(tmp_path / "unpaired.py")
    assert b["sha256"] == manifest._sha256_file(str(tmp_path / "unpaired.py"))


def test_conda_packages_are_read_from_meta_filenames(tmp_path: Path) -> None:
    (tmp_path / "conda-meta").mkdir()
    for f in ("rubin-env-14.1.0-py313h3529e10_0.json", "numpy-2.3.4-py313_0.json", "history"):
        (tmp_path / "conda-meta" / f).write_text("{}")
    assert manifest.capture_conda(str(tmp_path)) == {
        "numpy": "2.3.4 py313_0",
        "rubin-env": "14.1.0 py313h3529e10_0",
    }


# --- diff --------------------------------------------------------------------


def test_identical_manifests_match() -> None:
    assert manifest.diff(_base(), _base()) == []


def test_host_specific_paths_are_informational() -> None:
    b = _base()
    b["stack"]["conda_prefix"] = "/other"
    b["products"]["ts_wep"]["dir"] = "/home/x/ts_wep"
    b["baseline"]["resolved"] = "/elsewhere/unpaired.py"
    b["env"]["DONUT_SERVER_REPLAY_DIR"] = "/data/tonyj"
    diffs = manifest.diff(_base(), b)
    assert diffs and all(d.severity == INFO for d in diffs)


def test_code_and_config_differences_are_mismatches() -> None:
    cases = {
        ("stack", "rubin_env"): lambda m: m["stack"].update(rubin_env="14.2.0 py313_0"),
        ("products", "afw"): lambda m: m["products"]["afw"].update(version="g9+9"),
        ("products", "ts_wep"): lambda m: m["products"]["ts_wep"]["git"].update(head="b" * 40),
        ("conda", "numpy"): lambda m: m["conda"].update(numpy="2.3.5 py313_0"),
        ("pip", "galsim"): lambda m: m["pip"].update(galsim="2.7"),
        ("baseline", "sha256"): lambda m: m["baseline"].update(sha256="e" * 64),
    }
    for (section, name), mutate in cases.items():
        b = _base()
        mutate(b)
        assert _severities(manifest.diff(_base(), b)) == [(section, name, MISMATCH)], (section, name)


def test_a_product_on_one_side_only_or_from_a_different_source_is_a_mismatch() -> None:
    b = _base()
    del b["products"]["afw"]
    b["products"]["danish"] = {"source": "eups", "version": "g3", "dir": "/e/danish"}
    b["products"]["ts_wep"] = {"source": "eups", "version": "g4", "dir": "/e/ts_wep"}
    assert _severities(manifest.diff(_base(), b)) == [
        ("products", "afw", MISMATCH),
        ("products", "danish", MISMATCH),
        ("products", "ts_wep", MISMATCH),
    ]


def test_the_same_uncommitted_edits_on_both_sides_match() -> None:
    dirty = {"head": "a" * 40, "branch": "main", "dirty": True,
             "diff_sha256": "d" * 64, "untracked": {"new.py": "1" * 64}}
    a, b = _base(), _base()
    a["products"]["ts_wep"]["git"] = copy.deepcopy(dirty)
    b["products"]["ts_wep"]["git"] = copy.deepcopy(dirty)
    assert manifest.diff(a, b) == []

    b["products"]["ts_wep"]["git"]["untracked"]["new.py"] = "2" * 64
    assert _severities(manifest.diff(a, b)) == [("products", "ts_wep", MISMATCH)]


def test_a_local_product_that_is_not_a_checkout_cannot_match() -> None:
    a, b = _base(), _base()
    a["products"]["ts_wep"]["git"] = None
    b["products"]["ts_wep"]["git"] = None
    assert _severities(manifest.diff(a, b)) == [("products", "ts_wep", MISMATCH)]


def test_same_commit_on_a_different_branch_is_informational() -> None:
    b = _base()
    b["products"]["ts_wep"]["git"]["branch"] = "tickets/DM-1"
    assert _severities(manifest.diff(_base(), b)) == [("products", "ts_wep", INFO)]


def test_cli_exit_code_reflects_mismatches(tmp_path: Path) -> None:
    import json

    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(_base()))
    b.write_text(json.dumps(_base()))
    assert manifest.main(["diff", str(a), str(b)]) == 0
    changed = _base()
    changed["conda"]["numpy"] = "2.3.5 py313_0"
    b.write_text(json.dumps(changed))
    assert manifest.main(["diff", str(a), str(b)]) == 1
