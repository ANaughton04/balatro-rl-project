"""Bundles ROADMAP.md, custom project files (scripts/, src/, pyproject.toml), and experiment CSV logs into CONTEXT.md."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
INCLUDE_DIRS = ["scripts", "src"]
INCLUDE_FILES = ["pyproject.toml"]
ROADMAP_FILE = ROOT / "ROADMAP.md"
EXP_DIR = ROOT / "experiments"
OUTPUT_FILE = ROOT / "CONTEXT.md"


def main():
    lines = ["# Balatro RL Project — Live Codebase Snapshot\n"]

    # 1. Always prepend ROADMAP.md at the top so every new chat sees the active step
    if ROADMAP_FILE.exists():
        lines.append(ROADMAP_FILE.read_text(encoding="utf-8").strip() + "\n")

    # 2. Record directory tree (excluding engine, venv, checkpoints, and binary event files)
    lines.append("## Project Structure\n```text")
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if any(
            part.startswith(".")
            or part in ("jackdaw-balatro", "__pycache__", "logs", "models", 'data')
            for part in rel.parts
        ):
            continue
        if p.name.startswith("events.out.tfevents"):
            continue
        if p.is_file():
            lines.append(str(rel))
    lines.append("```\n")

    # 3. Dump root config files
    for fname in INCLUDE_FILES:
        fpath = ROOT / fname
        if fpath.exists():
            lines.append(f"## `{fname}`\n```toml\n{fpath.read_text(encoding='utf-8')}\n```\n")

    # 4. Dump all custom Python scripts in scripts/ and src/
    for dname in INCLUDE_DIRS:
        dpath = ROOT / dname
        if not dpath.exists():
            continue
        for py_file in sorted(dpath.rglob("*.py")):
            rel = py_file.relative_to(ROOT)
            lines.append(f"## `{rel}`\n```python\n{py_file.read_text(encoding='utf-8')}\n```\n")

    # 5. Dump experiment CSV logs (all rows if <= 30 lines; header + first 5 + last 20 otherwise)
    if EXP_DIR.exists():
        for csv_file in sorted(EXP_DIR.rglob("progress.csv")):
            rel = csv_file.relative_to(ROOT)
            csv_lines = [
                line for line in csv_file.read_text(encoding="utf-8").splitlines() if line.strip()
            ]
            if not csv_lines:
                continue
            if len(csv_lines) <= 30:
                snippet = "\n".join(csv_lines)
            else:
                header = csv_lines[0]
                first_rows = "\n".join(csv_lines[1:6])
                last_rows = "\n".join(csv_lines[-20:])
                omitted = len(csv_lines) - 26
                snippet = (
                    f"{header}\n{first_rows}\n"
                    f"... ({omitted} intermediate rows omitted; see raw {rel}) ...\n"
                    f"{last_rows}"
                )
            lines.append(f"## `{rel}` (Training Progress Summary)\n```csv\n{snippet}\n```\n")

    OUTPUT_FILE.write_text("\n".join(lines), encoding="utf-8")
    print(f"Updated {OUTPUT_FILE.name} ({len(lines)} sections)")


if __name__ == "__main__":
    main()