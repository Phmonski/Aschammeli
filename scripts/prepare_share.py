"""Build a runnable, compact Aschammeli source snapshot and ZIP for sharing."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = (
    "README.md",
    "CHANGELOG.md",
    "ATMOSPHERE_3D.md",
    "ATMOSPHERE_3D_VALIDATION.md",
    "SERVER_SETUP.md",
    "Dockerfile",
    ".dockerignore",
    "aschammeli.py",
    "launch.sh",
    "geography_config.json",
    "requirements.txt",
    "requirements-geography.txt",
    "requirements-tested.txt",
    "pyproject.toml",
    ".gitignore",
    ".gitattributes",
)


def source_files():
    files = {ROOT / name for name in ROOT_FILES}
    for folder in ("weather", "geography", "scripts", "tests", "native", ".github"):
        for path in (ROOT / folder).rglob("*"):
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(ROOT)
            if "__pycache__" in relative.parts:
                continue
            if path.suffix in (
                ".py",
                ".md",
                ".json",
                ".png",
                ".sh",
                ".yml",
                ".yaml",
                ".H",
                ".cpp",
            ):
                files.add(path)
    files.update((ROOT / "generated_geography").rglob("*.npz"))
    files.add(ROOT / "generated_geography/metadata.json")
    files.add(ROOT / "map/weltkarte.jpg")
    files.add(ROOT / "map/README.md")
    return sorted(files)


def prepare(output):
    output = output.resolve()
    if output.exists() or output.with_suffix(".zip").exists():
        raise ValueError(
            "Output directory and ZIP must be new; existing files are never replaced"
        )
    sources = source_files()
    for source in sources:
        if not source.is_file() or source.is_symlink():
            raise ValueError(f"Missing or unsupported distribution source: {source}")
    output.mkdir(parents=True)
    for source in sources:
        destination = output / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    # Provenance remains useful without publishing the developer's absolute paths.
    metadata_path = output / "generated_geography/metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    def portable(value):
        if isinstance(value, dict):
            return {key: portable(item) for key, item in value.items()}
        if isinstance(value, list):
            return [portable(item) for item in value]
        if isinstance(value, str) and value.startswith(str(ROOT) + "/"):
            return value[len(str(ROOT)) + 1 :]
        return value

    metadata_path.write_text(
        json.dumps(portable(metadata), indent=2) + "\n", encoding="utf-8"
    )
    # Historical validation refers to local forecasts/notes intentionally not shipped.
    # Preserve their names as text instead of publishing broken clickable links.
    for path in output.rglob("*.md"):

        def link(match):
            label, target = match.groups()
            if "://" in target or target.startswith("#"):
                return match.group(0)
            if (path.parent / target.split("#")[0]).exists():
                return match.group(0)
            return f"{label} (`{target}`; local development artifact)"

        content = re.sub(
            r"\[([^\]]+)\]\(([^)]+)\)", link, path.read_text(encoding="utf-8")
        )
        path.write_text(content, encoding="utf-8")
    manifest = {
        str(path.relative_to(output)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(output.rglob("*"))
        if path.is_file()
    }
    (output / "SHARE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    archive = output.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                bundle.write(path, output.name + "/" + str(path.relative_to(output)))
    return output, archive, len(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        output, archive, count = prepare(args.output)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Prepared {count} files: {output}\nShareable ZIP: {archive}")


if __name__ == "__main__":
    main()
