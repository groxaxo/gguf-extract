#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_RECIPES_DIR = Path("./recipes")
DEFAULT_OUTPUT_DIR = Path("./tensor-types")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate llama.cpp tensor-type override files from GGUF JSON recipes"
    )
    parser.add_argument(
        "--recipes-dir",
        type=Path,
        default=DEFAULT_RECIPES_DIR,
        help="Directory containing *.gguf.json recipe files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for *.tensor-types.txt output files",
    )
    parser.add_argument(
        "--pattern",
        default="*.gguf.json",
        help="Glob pattern used to select recipe files",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    recipe_paths = sorted(args.recipes_dir.glob(args.pattern))
    if not recipe_paths:
        raise SystemExit(
            f"No recipe JSON files found in {args.recipes_dir} matching {args.pattern}"
        )

    for recipe_path in recipe_paths:
        data = json.loads(recipe_path.read_text())
        tensors = data.get("tensors", [])
        if not tensors:
            raise SystemExit(f"No tensors found in {recipe_path}")

        out_path = args.output_dir / f"{recipe_path.stem}.tensor-types.txt"
        lines = [f"{tensor['name']}={tensor['precision']}" for tensor in tensors]
        out_path.write_text("\n".join(lines) + "\n")

        print(f"wrote {out_path} ({len(lines)} tensor overrides)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
