"""Upgrade/check the Python environment that runs SAGE, then verify real UMA.

Run from the SAGE root: python sage_upgrade_uma.py
Check without installing packages: python sage_upgrade_uma.py --check-only
"""
from __future__ import annotations

import argparse
from datetime import datetime
from importlib import metadata
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))

from ocp_app.core.uma_runtime import (
    DEFAULT_MODEL_NAME, DEFAULT_TASK_NAME, FAIRCHEM_PACKAGE_SPEC,
    environment_info, get_uma_calculator,
)


def _package_snapshot():
    return {item.metadata["Name"]: item.version for item in metadata.distributions() if item.metadata["Name"]}


def _gpu_status():
    # Run in another process so replacing torch does not leave an old module
    # imported in this installer when the subsequent UMA verification starts.
    probe = subprocess.run(
        [sys.executable, "-c", "import json, torch; print(json.dumps({'cuda_available':torch.cuda.is_available(),'torch':torch.__version__,'cuda_runtime':torch.version.cuda}))"],
        capture_output=True, text=True,
    )
    if probe.returncode:
        return {"cuda_available": False, "torch_importable": False}
    try:
        return json.loads(probe.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"cuda_available": False, "torch_importable": False}


def check_uma(device="auto"):
    import numpy as np
    from ase.build import molecule

    calculator = get_uma_calculator(device=device)
    references = {}
    for species in ("H2", "CO2", "H2O"):
        atoms = molecule(species)
        atoms.center(vacuum=10.0)
        atoms.pbc = True
        atoms.calc = calculator
        energy = float(atoms.get_potential_energy())
        forces = np.asarray(atoms.get_forces())
        if not np.isfinite(energy) or forces.shape != (len(atoms), 3) or not np.all(np.isfinite(forces)):
            raise RuntimeError(f"The energy/forces for {species} are not valid finite values.")
        references[species] = {"energy_eV": energy, "max_force_eV_A": float(np.linalg.norm(forces, axis=1).max())}
    return {"status": "model_verified", "calculation_identity": calculator.sage_cache_identity,
            "single_point_gas_checks": references,
            "note": "Single-point calculations for installation checks. These are not optimized reference energies or a validation of capture performance."}


def main(argv=None):
    parser = argparse.ArgumentParser(description="SAGE shared UMA 1.2.1 / OC25 environment upgrade")
    parser.add_argument("--check-only", action="store_true", help="Do not install packages; load UMA and check energies/forces")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    if not (3, 11) <= sys.version_info[:2] < (3, 15):
        parser.error("fairchem-core 2.23.0 requires Python 3.11–3.14. Set up the SAGE environment with a supported Python version.")
    print(f"SAGE Python: {sys.executable}", flush=True)
    print(f"Shared model: {DEFAULT_MODEL_NAME} / {DEFAULT_TASK_NAME}", flush=True)
    print(json.dumps(environment_info(), ensure_ascii=False, indent=2), flush=True)
    log_dir = ROOT / "uma_upgrade_logs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_dir.mkdir(parents=True, exist_ok=False)
    if not args.check_only:
        previous_gpu = _gpu_status()
        (log_dir / "gpu_before.json").write_text(json.dumps(previous_gpu, indent=2), encoding="utf-8")
        (log_dir / "packages_before.json").write_text(json.dumps(_package_snapshot(), indent=2), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", FAIRCHEM_PACKAGE_SPEC], check=True)
        (log_dir / "packages_after.json").write_text(json.dumps(_package_snapshot(), indent=2), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
        updated_gpu = _gpu_status()
        (log_dir / "gpu_after.json").write_text(json.dumps(updated_gpu, indent=2), encoding="utf-8")
        if previous_gpu.get("cuda_available") and not updated_gpu.get("cuda_available") and args.device != "cpu":
            raise RuntimeError(
                "The GPU was available before the update, but CUDA is unavailable in the new PyTorch installation. "
                "Check compatibility between the PyTorch CUDA build and GPU driver. "
                "To use the CPU, explicitly specify --check-only --device cpu."
            )
    result = check_uma(args.device)
    result["environment"] = environment_info()
    (log_dir / "uma_check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print("UMA checks completed. Stop SAGE and restart it in the same Python environment.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"UMA update/check failed: {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)
