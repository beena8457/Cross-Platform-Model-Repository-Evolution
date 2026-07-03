"""Small runtime configuration helper for reproducible scripts.

Each script can be run with either direct command-line paths, for example:
    python src/rq1_file_inventory/hf_file_inventory.py --input data/...csv --output results/...csv

or with a YAML/JSON config file:
    python src/rq1_file_inventory/hf_file_inventory.py --config configs/rq1_hf_file_inventory.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None


def _load_mapping(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() in {".yaml", ".yml"}:
        if yaml is None:
            raise ImportError("PyYAML is required for YAML configs. Install with: pip install pyyaml")
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping/object: {cfg_path}")
    return data


def load_runtime_config() -> dict[str, Any]:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--config", help="Path to a YAML/JSON config file")
    parser.add_argument("--input", dest="input_csv", help="Primary input CSV path")
    parser.add_argument("--output", dest="output_csv", help="Primary output CSV path")
    parser.add_argument("--failed-output", dest="failed_csv", help="Failure log CSV path")
    parser.add_argument("--audit-output", dest="audit_csv", help="Audit output CSV path")
    parser.add_argument("--detail-input", dest="detail_csv", help="Detailed input CSV path")
    parser.add_argument("--debug-input", dest="debug_csv", help="Debug input CSV path")
    parser.add_argument("--mapping-output", dest="mapping_csv", help="Mapping output CSV path")
    parser.add_argument("--per-model-output", dest="per_model_csv", help="Per-model output CSV path")
    parser.add_argument("--stats-output", dest="stats_csv", help="Statistics output CSV path")
    parser.add_argument("--top-n", dest="top_n", type=int, help="Number of models to collect")
    parser.add_argument("--max-workers", dest="max_workers", type=int, help="Parallel worker count")
    parser.add_argument("--cutoff-date", dest="cutoff_date", help="Commit cutoff date")
    parser.add_argument("--window-hours", dest="window_hours", type=float, help="Sliding-window size in hours")
    parser.add_argument("--min-support", dest="min_support", type=float, help="Association-rule minimum support")
    parser.add_argument("--min-confidence", dest="min_confidence", type=float, help="Association-rule minimum confidence")
    parser.add_argument("--min-lift", dest="min_lift", type=float, help="Association-rule minimum lift")
    args, _ = parser.parse_known_args()
    config = _load_mapping(args.config)
    # CLI values override config values.
    for key, value in vars(args).items():
        if key != "config" and value is not None:
            config[key] = value
    return config


def cfg_value(config: Mapping[str, Any], key: str, default: Any) -> Any:
    """Read a flat config key or nested paths.input_csv / outputs.output_csv style key."""
    if key in config and config[key] is not None:
        return config[key]
    for section in ("paths", "inputs", "outputs", "parameters"):
        section_value = config.get(section)
        if isinstance(section_value, Mapping) and key in section_value and section_value[key] is not None:
            return section_value[key]
    return default


def ensure_parent(path: str | Path | None) -> None:
    if not path:
        return
    parent = Path(path).expanduser().parent
    if str(parent) not in {"", "."}:
        parent.mkdir(parents=True, exist_ok=True)


def ensure_parents(*paths: str | Path | None) -> None:
    for path in paths:
        ensure_parent(path)
