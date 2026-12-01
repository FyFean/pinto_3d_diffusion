"""Generate additional independent Gaussian test sources for a frozen model."""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))


import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from datasets import generate_small_dataset_3d_steady_state


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--examples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.examples < 1 or args.seed < 0:
        parser.error("Examples must be positive and seed nonnegative.")
    config = json.loads((args.run_dir / "config.json").read_text())
    if args.seed == config["seed"]:
        parser.error("Use a different seed from the original dataset.")
    original_path = Path(config.get("dataset") or args.run_dir / "dataset.npz")
    with np.load(original_path) as original:
        old_params = original["source_params"].copy()
    n = config["grid_size"]
    data = generate_small_dataset_3d_steady_state(
        batch_size=args.examples, H=n, W=n, D=n, seed=args.seed,
    )
    new_params = data["source_params"]
    # Compare all five parameters, across every original split. Similar random
    # sources are allowed; exact duplicates would not be new test examples.
    duplicates = np.all(new_params[:, None, :] == old_params[None, :, :], axis=-1)
    if duplicates.any() or len(np.unique(new_params, axis=0)) != args.examples:
        raise ValueError("Duplicate Gaussian parameters found; choose another seed.")

    checkpoint = args.run_dir / "best.keras"
    metadata = {
        "purpose": "Additional independent test set; no training or validation examples",
        "examples": args.examples, "grid_size": n, "seed": args.seed,
        "source_parameter_order": ["center_x", "center_y", "center_z", "sigma", "amplitude"],
        "distribution": {"center_each_axis": [0.2, 0.8], "sigma": [0.10, 0.25],
                         "amplitude": [0.5, 1.5], "sampling": "independent uniform"},
        "original_run": str(args.run_dir.resolve()),
        "original_dataset_sha256": file_hash(original_path),
        "frozen_checkpoint_sha256": file_hash(checkpoint),
        "frozen_checkpoint_info": json.loads((args.run_dir / "best.json").read_text()),
        "original_example_count": len(old_params), "exact_duplicate_count": 0,
        "diffusion": config["diffusion"], "absorption": config["absorption"],
        "robin_beta": config["robin_beta"],
    }
    output = args.output_dir or (args.run_dir / "independent_testsets" /
                                f"gaussians_{args.examples}_seed_{args.seed}")
    # Never overwrite an existing test set or mix it into the original splits.
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "dataset.npz", **data)
    np.savez_compressed(output / "splits.npz",
                        idx_train=np.array([], dtype=np.int64),
                        idx_val=np.array([], dtype=np.int64),
                        idx_test=np.arange(args.examples, dtype=np.int64))
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Generated {args.examples} new test sources on a {n}³ source grid.")
    print(f"No exact duplicates among the new sources or against {len(old_params)} original sources.")
    print(f"Saved to: {output}")
    print("Model and original dataset unchanged. No evaluation has been performed.")


if __name__ == "__main__":
    main()
