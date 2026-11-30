"""Unit tests for the Moodle submission packager script."""

from __future__ import annotations

from pathlib import Path
import subprocess
from unittest.mock import patch
import zipfile

import pytest

from scripts.package_moodle_submission import (
    DEFAULT_DATASET_PATH,
    DEFAULT_OUTPUT_ZIP,
    DEFAULT_REPO_ZIP,
    DEFAULT_SCREENSHOTS_DIR,
    REQUIRED_SCREENSHOTS,
    build_moodle_zip,
    build_repo_archive_zip,
    find_summary_pdf,
    get_git_commit_count,
    main,
    parse_args,
    validate_pdf_file,
    validate_screenshots,
)


def _create_valid_pdf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"%PDF-1.4\n%mock pdf content\n%%EOF\n")
    return path


def _create_all_screenshots(screenshots_dir: Path) -> None:
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    for filename in REQUIRED_SCREENSHOTS:
        (screenshots_dir / filename).write_bytes(b"\x89PNG\r\n\x1a\n")


def test_parse_args_defaults_and_custom() -> None:
    """Verify default and customized CLI option parsing."""
    defaults = parse_args([])
    assert defaults.dataset_path == DEFAULT_DATASET_PATH
    assert defaults.pdf_path is None
    assert defaults.screenshots_dir == DEFAULT_SCREENSHOTS_DIR
    assert defaults.output_zip == DEFAULT_OUTPUT_ZIP
    assert defaults.include_repo_zip is False
    assert defaults.repo_output_zip == DEFAULT_REPO_ZIP
    assert defaults.min_commits == 50

    custom = parse_args([
        "--dataset-path", "a.csv",
        "--pdf-path", "b.pdf",
        "--screenshots-dir", "shots",
        "--output-zip", "out.zip",
        "--include-repo-zip",
        "--repo-output-zip", "repo.zip",
        "--min-commits", "55",
    ])
    assert custom.dataset_path == Path("a.csv")
    assert custom.pdf_path == Path("b.pdf")
    assert custom.screenshots_dir == Path("shots")
    assert custom.output_zip == Path("out.zip")
    assert custom.include_repo_zip is True
    assert custom.repo_output_zip == Path("repo.zip")
    assert custom.min_commits == 55


def test_validate_pdf_file_errors_and_success(tmp_path: Path) -> None:
    """Verify PDF header, non-empty, and existence checks."""
    missing = tmp_path / "missing.pdf"
    with pytest.raises(FileNotFoundError):
        validate_pdf_file(missing)

    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        validate_pdf_file(empty)

    bad_header = tmp_path / "fake.pdf"
    bad_header.write_bytes(b"<html>not pdf</html>")
    with pytest.raises(ValueError, match="%PDF-"):
        validate_pdf_file(bad_header)

    valid = _create_valid_pdf(tmp_path / "summary.pdf")
    validate_pdf_file(valid)


def test_find_summary_pdf_resolution(tmp_path: Path) -> None:
    """Verify explicit resolution and auto-discovery inside docs directory."""
    docs_dir = tmp_path / "docs"
    with pytest.raises(FileNotFoundError, match="No PDF file"):
        find_summary_pdf(None, docs_dir=docs_dir)

    pdf1 = _create_valid_pdf(docs_dir / "one.pdf")
    assert find_summary_pdf(None, docs_dir=docs_dir) == pdf1
    assert find_summary_pdf(pdf1, docs_dir=docs_dir) == pdf1

    _create_valid_pdf(docs_dir / "two.pdf")
    with pytest.raises(ValueError, match="Multiple PDFs"):
        find_summary_pdf(None, docs_dir=docs_dir)


def test_validate_screenshots(tmp_path: Path) -> None:
    """Verify presence check across all 4 required runtime screenshots."""
    shots_dir = tmp_path / "screenshots"
    with pytest.raises(FileNotFoundError, match="Missing required screenshots"):
        validate_screenshots(shots_dir)

    _create_all_screenshots(shots_dir)
    found = validate_screenshots(shots_dir)
    assert len(found) == 4


def test_get_git_commit_count_success_and_failure(tmp_path: Path) -> None:
    """Verify Git commit counting and graceful fallback on subprocess errors."""
    with patch("scripts.package_moodle_submission.subprocess.run") as mock_run:
        mock_run.return_value = subprocess.CompletedProcess(args=[], returncode=0, stdout="52\n")
        assert get_git_commit_count(tmp_path) == 52

        mock_run.side_effect = OSError("git missing")
        assert get_git_commit_count(tmp_path) is None


def test_build_moodle_zip_and_missing_dataset(tmp_path: Path) -> None:
    """Verify ZIP bundle creation containing dataset CSV and summary PDF."""
    csv_path = tmp_path / "arabica_cleaned_specialty.csv"
    pdf_path = _create_valid_pdf(tmp_path / "moodle_summary_hcy41e.pdf")
    out_zip = tmp_path / "dist" / "bundle.zip"

    with pytest.raises(FileNotFoundError, match="Processed dataset CSV"):
        build_moodle_zip(csv_path, pdf_path, out_zip)

    csv_path.write_text("col1,Is_Specialty\n1,1\n", encoding="utf-8")
    created = build_moodle_zip(csv_path, pdf_path, out_zip)
    assert created.is_file()

    with zipfile.ZipFile(created, "r") as zf:
        assert set(zf.namelist()) == {"arabica_cleaned_specialty.csv", "moodle_summary_hcy41e.pdf"}


def test_build_repo_archive_zip_keeps_git_and_skips_caches(tmp_path: Path) -> None:
    """Verify private-repo fallback archive retains .git while excluding virtualenvs/caches."""
    repo = tmp_path / "repo"
    (repo / ".git" / "objects").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo / ".venv" / "Scripts").mkdir(parents=True)
    (repo / ".venv" / "Scripts" / "python.exe").write_bytes(b"exe")
    (repo / "__pycache__").mkdir(parents=True)
    (repo / "__pycache__" / "mod.pyc").write_bytes(b"pyc")
    (repo / "mlruns" / "0").mkdir(parents=True)
    (repo / "mlruns" / "0" / "model.bin").write_bytes(b"weights")
    (repo / "CONTEXT.md").write_text("internal\n", encoding="utf-8")
    (repo / "README.md").write_text("# Test\n", encoding="utf-8")
    out_zip = repo / "dist" / "repo.zip"
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    archived = build_repo_archive_zip(repo, out_zip)
    assert archived.is_file()
    with zipfile.ZipFile(archived, "r") as zf:
        names = set(zf.namelist())

    assert ".git/HEAD" in names
    assert "README.md" in names
    assert not any(
        any(skip in name for skip in (".venv", "__pycache__", "dist/", "mlruns/", "CONTEXT.md"))
        for name in names
    )


def test_main_success_and_error_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify CLI execution for full success, below-target commit count, and errors."""
    shots_dir = tmp_path / "screenshots"
    _create_all_screenshots(shots_dir)
    csv_path = tmp_path / "processed.csv"
    csv_path.write_text("a,Is_Specialty\n1,1\n", encoding="utf-8")
    pdf_path = _create_valid_pdf(tmp_path / "summary.pdf")
    out_zip = tmp_path / "dist" / "moodle.zip"
    repo_zip = tmp_path / "dist" / "repo.zip"

    with (
        patch("scripts.package_moodle_submission.get_git_commit_count", return_value=48),
        patch("scripts.package_moodle_submission.build_repo_archive_zip", return_value=repo_zip) as mock_repo_zip,
    ):
        repo_zip.parent.mkdir(parents=True, exist_ok=True)
        repo_zip.write_bytes(b"PK")
        code = main([
            "--dataset-path", str(csv_path),
            "--pdf-path", str(pdf_path),
            "--screenshots-dir", str(shots_dir),
            "--output-zip", str(out_zip),
            "--include-repo-zip",
            "--repo-output-zip", str(repo_zip),
            "--min-commits", "50",
        ])
        assert code == 0
        mock_repo_zip.assert_called_once()
        out = capsys.readouterr().out
        assert "BELOW TARGET (50)" in out

    # Missing PDF/screenshots -> exit code 1
    assert main(["--screenshots-dir", str(tmp_path / "missing_shots")]) == 1

    # Unexpected runtime failure -> exit code 2
    with patch("scripts.package_moodle_submission.validate_screenshots", side_effect=RuntimeError("boom")):
        assert main([]) == 2
