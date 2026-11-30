"""Validate deliverables and build the final Moodle submission ZIP archive.

Verifies the sanitized processed dataset, 1-page Hungarian summary PDF, required
runtime screenshots in Git, and commit threshold before assembling the ZIP bundle.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import subprocess
import sys
import zipfile

from coffee_quality.data.loader import compute_file_sha256

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("moodle-packager")

DEFAULT_DATASET_PATH = Path("data/processed/arabica_cleaned_specialty.csv")
DEFAULT_DOCS_DIR = Path("docs")
DEFAULT_SCREENSHOTS_DIR = Path("docs/screenshots")
DEFAULT_OUTPUT_ZIP = Path("dist/moodle_submission_hcy41e.zip")
DEFAULT_REPO_ZIP = Path("dist/repo_with_git_hcy41e.zip")

REQUIRED_SCREENSHOTS: tuple[str, ...] = (
    "01_mlflow_dashboard.png",
    "02_api_swagger_predict.png",
    "03_docker_containers.png",
    "04_streamlit_evidently_drift.png",
)

DEFAULT_REPO_EXCLUDES: frozenset[str] = frozenset({
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    "dist",
    ".mypy_cache",
    ".ruff_cache",
    "htmlcov",
    ".coverage",
    "coffee_quality.egg-info",
    "mlruns",
    "mlflow.db",
    "artifacts",
    "CONTEXT.md",
})


def validate_pdf_file(pdf_path: Path) -> None:
    """Verify that the target summary PDF exists, is non-empty, and has a %PDF- header."""
    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"Summary PDF not found at {pdf_path}. Export docs/moodle_summary_hcy41e.md to PDF first."
        )
    if pdf_path.stat().st_size == 0:
        raise ValueError(f"Summary PDF is empty: {pdf_path}")
    with pdf_path.open("rb") as handle:
        header = handle.read(5)
    if header != b"%PDF-":
        raise ValueError(f"Invalid PDF file header in {pdf_path}; expected '%PDF-' signature.")


def find_summary_pdf(pdf_path: Path | None = None, docs_dir: Path = DEFAULT_DOCS_DIR) -> Path:
    """Resolve and validate the 1-page summary PDF path."""
    if pdf_path is not None:
        validate_pdf_file(pdf_path)
        return pdf_path

    candidates = sorted(docs_dir.glob("*.pdf")) if docs_dir.is_dir() else []
    if not candidates:
        raise FileNotFoundError(
            f"No PDF file found in {docs_dir}. Export docs/moodle_summary_hcy41e.md to PDF or pass --pdf-path."
        )
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        raise ValueError(f"Multiple PDFs found in {docs_dir} ({names}); specify one explicitly via --pdf-path.")

    validate_pdf_file(candidates[0])
    return candidates[0]


def validate_screenshots(screenshots_dir: Path = DEFAULT_SCREENSHOTS_DIR) -> list[Path]:
    """Ensure all four mandatory execution screenshots are present in Git."""
    missing = [name for name in REQUIRED_SCREENSHOTS if not (screenshots_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required screenshots in {screenshots_dir}: {', '.join(missing)}")
    return [screenshots_dir / name for name in REQUIRED_SCREENSHOTS]


def get_git_commit_count(repo_root: Path = Path(".")) -> int | None:
    """Return total reachable commits on HEAD, or None if Git cannot be queried."""
    try:
        result = subprocess.run(
            ["git", "rev-list", "--count", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        return int(result.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def build_moodle_zip(dataset_path: Path, pdf_path: Path, output_zip: Path) -> Path:
    """Create the Moodle upload ZIP containing the processed CSV and 1-page PDF."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Processed dataset CSV not found: {dataset_path}")
    validate_pdf_file(pdf_path)

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(dataset_path, arcname=dataset_path.name)
        archive.write(pdf_path, arcname=pdf_path.name)

    return output_zip


def build_repo_archive_zip(
    repo_root: Path,
    output_zip: Path,
    exclude_names: frozenset[str] = DEFAULT_REPO_EXCLUDES,
) -> Path:
    """Archive the full project directory including .git as a fallback for private repos."""
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    resolved_output = output_zip.resolve()

    with zipfile.ZipFile(output_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(repo_root.rglob("*")):
            if not path.is_file():
                continue
            if path.resolve() == resolved_output:
                continue
            rel_path = path.relative_to(repo_root)
            if any(part in exclude_names for part in rel_path.parts):
                continue
            archive.write(path, arcname=rel_path.as_posix())

    return output_zip


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for Moodle bundle packaging."""
    parser = argparse.ArgumentParser(
        description="Validate deliverables and package the Moodle upload ZIP bundle.",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=f"Processed dataset CSV path (default: {DEFAULT_DATASET_PATH})",
    )
    parser.add_argument(
        "--pdf-path",
        type=Path,
        default=None,
        help="Path to the 1-page Hungarian summary PDF (default: auto-detect single PDF in docs/)",
    )
    parser.add_argument(
        "--screenshots-dir",
        type=Path,
        default=DEFAULT_SCREENSHOTS_DIR,
        help=f"Directory containing runtime screenshots (default: {DEFAULT_SCREENSHOTS_DIR})",
    )
    parser.add_argument(
        "--output-zip",
        type=Path,
        default=DEFAULT_OUTPUT_ZIP,
        help=f"Output Moodle ZIP file path (default: {DEFAULT_OUTPUT_ZIP})",
    )
    parser.add_argument(
        "--include-repo-zip",
        action="store_true",
        help="Also generate a separate full-project archive including .git/ for private repos",
    )
    parser.add_argument(
        "--repo-output-zip",
        type=Path,
        default=DEFAULT_REPO_ZIP,
        help=f"Output full-repo fallback ZIP path (default: {DEFAULT_REPO_ZIP})",
    )
    parser.add_argument(
        "--min-commits",
        type=int,
        default=50,
        help="Minimum expected Git commit count (default: 50)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for packaging Moodle submission artifacts."""
    args = parse_args(argv)
    try:
        screenshots = validate_screenshots(args.screenshots_dir)
        pdf_path = find_summary_pdf(args.pdf_path)
        zip_path = build_moodle_zip(args.dataset_path, pdf_path, args.output_zip)
        zip_sha256 = compute_file_sha256(zip_path)
        commit_count = get_git_commit_count()

        print("\n" + "=" * 70)
        print("  Moodle Submission Bundle Verification & Packaging Summary")
        print("=" * 70)
        print(f"  Screenshots Verified : {len(screenshots)}/{len(REQUIRED_SCREENSHOTS)} in {args.screenshots_dir}")
        print(f"  Processed Dataset    : {args.dataset_path} ({args.dataset_path.stat().st_size:,} bytes)")
        print(f"  Summary PDF          : {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
        print(f"  Moodle Upload ZIP    : {zip_path.resolve()} ({zip_path.stat().st_size:,} bytes)")
        print(f"  ZIP SHA-256          : {zip_sha256}")
        if commit_count is not None:
            status_label = "PASS" if commit_count >= args.min_commits else f"BELOW TARGET ({args.min_commits})"
            print(f"  Git Commit Count     : {commit_count} [{status_label}]")

        if args.include_repo_zip:
            repo_zip = build_repo_archive_zip(Path("."), args.repo_output_zip)
            print(f"  Private Repo ZIP     : {repo_zip.resolve()} ({repo_zip.stat().st_size:,} bytes)")

        print("=" * 70 + "\n")
        return 0
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Packaging validation failed: %s", exc)
        return 1
    except Exception as exc:
        logger.exception("Unexpected error during Moodle packaging: %s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
