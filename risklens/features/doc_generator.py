"""Generate Markdown feature documentation from the YAML feature registry."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from risklens.config import get_settings


def load_feature_registry(registry_path: Path | None = None) -> dict[str, Any]:
    """Load the YAML feature registry."""
    path = registry_path or (Path(__file__).resolve().parent / "registry.yaml")
    loaded: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return loaded


def get_registered_feature_names(registry_path: Path | None = None) -> list[str]:
    """Return ordered list of registered leakage-safe feature names."""
    reg = load_feature_registry(registry_path)
    return [f["name"] for f in reg["features"]]


def generate_feature_notes(
    registry_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """Render docs/feature_notes.md directly from registry.yaml."""
    settings = get_settings()
    reg = load_feature_registry(registry_path)
    out = output_path or (settings.project_root / "docs" / "feature_notes.md")
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# RiskLens Feature Notes",
        "",
        f"- **Feature Set**: `{reg['feature_set']}`",
        f"- **Registry Version**: `{reg['version']}`",
        f"- **Feature Count**: {len(reg['features'])}",
        "",
        "> Auto-generated from `risklens/features/registry.yaml`. Do not edit manually.",
        "",
        "| Feature | Owner | Source | Window | Dtype | Version | Leakage-Safe Cutoff Rule | Description |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for feat in reg["features"]:
        lines.append(
            f"| `{feat['name']}` | `{feat['owner']}` | `{feat['source']}` | "
            f"`{feat['window']}` | `{feat['dtype']}` | `{feat['version']}` | "
            f"{feat['leakage_safe_cutoff_rule']} | {feat['description']} |"
        )
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate docs/feature_notes.md from YAML registry."
    )
    parser.add_argument("--registry", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    out = generate_feature_notes(registry_path=args.registry, output_path=args.output)
    print(f"Generated {out}")


if __name__ == "__main__":
    main()
