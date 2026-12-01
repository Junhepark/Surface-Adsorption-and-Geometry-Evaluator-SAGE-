"""Command-line SAGE capture screening; supports multiple prepared slab CIFs.

python sage_co2_capture.py slab.cif --generate-only --output capture_results
python sage_co2_capture.py slab.cif --output capture_results --model uma-s-1p2p1 --task oc25
python sage_co2_capture.py slab.cif --energies dft_results.json --output capture_dft
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "app") not in sys.path:
    sys.path.insert(0, str(ROOT / "app"))
from ocp_app.core.uma_runtime import DEFAULT_MODEL_NAME, DEFAULT_TASK_NAME
from ocp_app.core.capture_registry import CaptureSettings


def main(argv=None):
    parser = argparse.ArgumentParser(description="SAGE CO2/OH/water surface-capture screening")
    parser.add_argument("structures", nargs="+", type=Path, help="Prepared slab CIF/extxyz files")
    parser.add_argument("--output", type=Path, default=Path("capture_results"))
    parser.add_argument("--generate-only", action="store_true", help="Generate structures and reactions without model loading")
    parser.add_argument("--energies", type=Path, help="Audited external energy JSON (one input slab only)")
    parser.add_argument("--coverages", nargs="+", type=float, default=[0.0, 0.25])
    parser.add_argument("--sites", type=int, default=2)
    parser.add_argument("--backgrounds", type=int, default=1)
    parser.add_argument("--orientations", type=int, choices=[1, 3, 6], default=3)
    parser.add_argument("--no-water", action="store_true")
    parser.add_argument("--no-adsorbed-oh", action="store_true")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--fmax", type=float, default=0.05)
    parser.add_argument("--free-depth", type=float, default=3.0)
    parser.add_argument("--max-candidates", type=int, default=CaptureSettings().max_candidates)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--task", choices=["oc25", "oc22", "oc20"], default=DEFAULT_TASK_NAME)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--potential", type=float, default=0.0, help="CHE evaluation potential (V vs RHE), only for imported Gibbs energies")
    args = parser.parse_args(argv)
    if args.energies and (len(args.structures) != 1 or args.generate_only):
        parser.error("--energies requires exactly one input and cannot be combined with --generate-only")
    from ase.io import read
    from ocp_app.core.capture_engine import create_capture_calculator, run_capture_screening
    settings = CaptureSettings(coverages=tuple(args.coverages), max_sites=args.sites, max_backgrounds=args.backgrounds,
        azimuths=tuple(360 * i / args.orientations for i in range(args.orientations)), include_water=not args.no_water,
        include_adsorbed_oh=not args.no_adsorbed_oh, steps=args.steps, fmax=args.fmax, free_depth_A=args.free_depth,
        max_candidates=args.max_candidates, model_name=args.model, task=args.task)
    settings.validate()
    imported = json.loads(args.energies.read_text(encoding="utf-8-sig")) if args.energies else None
    calculator = None
    if not args.generate_only and imported is None:
        calculator = create_capture_calculator(args.model, args.task, args.device)
    summaries = []
    for index, source in enumerate(args.structures):
        name = re.sub(r"[^\w.-]+", "_", source.stem)
        directory = args.output if len(args.structures) == 1 else args.output / f"{index+1:02d}_{name}"
        result = run_capture_screening(read(source), settings, output_dir=directory, calculator=calculator,
            imported_energies=imported, generate_only=args.generate_only, material_label=source.stem,
            potential_V_RHE=args.potential)
        brief = {k: result[k] for k in ("material", "status", "candidate_count", "evaluated_state_count", "converged_state_count", "rankable_capture_count")}
        summaries.append(brief)
        print(json.dumps(brief, ensure_ascii=False))
    if len(summaries) > 1:
        (args.output / "batch_summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Capture failed: {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)
