from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import torch
from ase import Atoms
from ase.io import write
from pymatgen.io.ase import AseAtomsAdaptor

# pymatgen slabify
from pymatgen.core.surface import SlabGenerator

from ocp_app.core.cifgen import BulkSource, load_bulk_structure
from ocp_app.core.structure_check import validate_structure
from ocp_app.core.ads_sites import (
    generate_candidate_sites,
    snap_sites_to_unique_top_anions,
    ANION_SYMBOLS,
)
from ocp_app.core.anchors.CHE_mode import run_metal_che, run_oxide_che


def is_oxide_like(atoms: Atoms) -> bool:
    syms = atoms.get_chemical_symbols()
    has_anion = any(s in ANION_SYMBOLS for s in syms)
    has_cation = any(s not in ANION_SYMBOLS for s in syms)
    return has_anion and has_cation


def slabify_from_bulk(
    bulk_atoms: Atoms,
    miller: Tuple[int, int, int] = (1, 1, 1),
    min_slab_size: float = 12.0,
    min_vacuum_size: float = 30.0,
    max_candidates: int = 4,
) -> Tuple[List[Atoms], List[Dict[str, Any]]]:
    struct = AseAtomsAdaptor.get_structure(bulk_atoms)
    gen = SlabGenerator(
        initial_structure=struct,
        miller_index=tuple(int(x) for x in miller),
        min_slab_size=float(min_slab_size),
        min_vacuum_size=float(min_vacuum_size),
        center_slab=True,
        in_unit_planes=True,
        primitive=True,
        reorient_lattice=True,
    )
    slabs = gen.get_slabs(symmetrize=False)[: int(max_candidates)]

    cand_atoms: List[Atoms] = []
    cand_meta: List[Dict[str, Any]] = []
    for i, s in enumerate(slabs):
        a = AseAtomsAdaptor.get_atoms(s)
        a.set_pbc([True, True, True])
        rep = validate_structure(a, target_area=70.0)
        cand_atoms.append(a)
        cand_meta.append(
            {
                "idx": int(i),
                "miller": tuple(int(x) for x in miller),
                "n_atoms": int(len(a)),
                "formula": a.get_chemical_formula(),
                "vacuum_z": float(getattr(rep, "vacuum_z", np.nan)),
                "area_xy": float(getattr(rep, "area_xy", np.nan)),
                "recommend_repeat": getattr(rep, "recommend_repeat", None),
                "issues": getattr(rep, "issues", []),
            }
        )
    return cand_atoms, cand_meta


def pick_best_slab(cand_atoms: List[Atoms], cand_meta: List[Dict[str, Any]]) -> Tuple[Atoms, Dict[str, Any]]:
    # Prefer the fewest issues, then the largest surface area.
    best_i = 0
    best_key = None
    for i, m in enumerate(cand_meta):
        key = (len(m.get("issues", [])), -float(m.get("area_xy", 0.0)))
        if best_key is None or key < best_key:
            best_key = key
            best_i = i
    return cand_atoms[best_i], cand_meta[best_i]


def safe_write_cif(path: Path, atoms: Atoms) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        write(str(path), atoms, format="cif")
    except Exception as e:
        # Final fallback: report a clear error if ASE cannot write the structure.
        raise RuntimeError(f"Failed to write CIF at {path}: {e}") from e


def df_topk(df: pd.DataFrame, k: int) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    if "ΔG_H (eV)" in df.columns:
        tmp = df.copy()
        tmp["abs_val"] = tmp["ΔG_H (eV)"].abs()
        tmp = tmp.sort_values("abs_val", ascending=True).drop(columns=["abs_val"])
        return tmp.head(int(k))
    # fallback
    if "ΔE_H_user (eV)" in df.columns:
        tmp = df.copy()
        tmp["abs_val"] = tmp["ΔE_H_user (eV)"].abs()
        tmp = tmp.sort_values("abs_val", ascending=True).drop(columns=["abs_val"])
        return tmp.head(int(k))
    return df.head(int(k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mpids", nargs="+", required=True, help="e.g., mp-19009 mp-14549")
    ap.add_argument("--miller", nargs=3, type=int, default=[1, 1, 1])
    ap.add_argument("--min_slab", type=float, default=12.0)
    ap.add_argument("--min_vac", type=float, default=30.0)
    ap.add_argument("--max_slab_cands", type=int, default=4)
    ap.add_argument("--relax_mode", type=str, default="Fast", choices=["Fast", "Normal", "Tight"])
    ap.add_argument("--geom_per_kind", type=int, default=1)
    ap.add_argument("--n_random", type=int, default=0)
    ap.add_argument("--k_top", type=int, default=5)
    ap.add_argument("--k_dft", type=int, default=3)
    ap.add_argument("--outdir", type=str, default="pilot_runs")
    args = ap.parse_args()

    run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    out_root = Path(args.outdir) / run_id
    out_root.mkdir(parents=True, exist_ok=True)

    profile: Dict[str, Any] = {
        "run_id": run_id,
        "mpids": args.mpids,
        "env": {
            "python": os.popen("python -V").read().strip(),
            "torch": getattr(torch, "__version__", None),
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "timing_sec": {},
        "counts": {},
        "errors": [],
    }

    t0 = time.perf_counter()

    results_packets = []

    for mpid in args.mpids:
        mp_t0 = time.perf_counter()
        mp_dir = out_root / mpid
        mp_dir.mkdir(parents=True, exist_ok=True)

        # 1) MP bulk load
        t_load0 = time.perf_counter()
        src = BulkSource(kind="mp-id", ref=mpid, api_key=os.environ.get("MP_API_KEY"))
        bulk_pmg = load_bulk_structure(src)
        bulk_atoms = AseAtomsAdaptor.get_atoms(bulk_pmg)
        bulk_atoms.set_pbc([True, True, True])
        t_load1 = time.perf_counter()

        # 2) slabify candidates → pick best
        t_slab0 = time.perf_counter()
        slabs, slab_meta = slabify_from_bulk(
            bulk_atoms,
            miller=tuple(args.miller),
            min_slab_size=args.min_slab,
            min_vacuum_size=args.min_vac,
            max_candidates=args.max_slab_cands,
        )
        slab_atoms, chosen_meta = pick_best_slab(slabs, slab_meta)
        t_slab1 = time.perf_counter()

        # 3) structure_check on chosen slab
        t_chk0 = time.perf_counter()
        rep = validate_structure(slab_atoms, target_area=70.0)
        rep_dict = rep.as_dict() if hasattr(rep, "as_dict") else {}
        (mp_dir / "structure_report.json").write_text(json.dumps(rep_dict, indent=2), encoding="utf-8")
        t_chk1 = time.perf_counter()

        # 4) generate candidate sites (for CHE_mode user_ads_sites)
        t_site0 = time.perf_counter()
        mtype = "oxide" if is_oxide_like(slab_atoms) else "metal"
        sites = generate_candidate_sites(
            slab_atoms,
            mtype=mtype,
            geom_per_kind=int(args.geom_per_kind),
            n_random=int(args.n_random),
            rng_seed=0,
            random_kind="fcc",
        )
        if mtype == "oxide":
            # Avoid duplicate HER (H*) sites by snapping to unique top anions.
            sites = snap_sites_to_unique_top_anions(
                slab_atoms,
                sites,
                prefer="O",
                h_oh=1.0,
                extra_z=0.0,
                allow_reuse_when_exhausted=False,
            )
        # Map labels to site objects (CHE_mode reads kind/position).
        user_ads_sites = {f"s{i:02d}": s for i, s in enumerate(sites)}
        (mp_dir / "sites_used.json").write_text(
            json.dumps(
                {k: {"kind": getattr(v, "kind", None), "position": list(getattr(v, "position", []))} for k, v in user_ads_sites.items()},
                indent=2,
            ),
            encoding="utf-8",
        )
        t_site1 = time.perf_counter()

        # 5) write slab cif
        slab_path = mp_dir / "slab_used.cif"
        safe_write_cif(slab_path, slab_atoms)

        # 6) Run CHE with OCP/UMA.
        t_che0 = time.perf_counter()
        calc_dir = mp_dir / "calc"
        if mtype == "oxide":
            out_csv, meta = run_oxide_che(
                user_slab_cif=str(slab_path),
                out_root=calc_dir,
                relax_mode=args.relax_mode,
                user_ads_sites=user_ads_sites,
                sites=("fcc", "bridge", "ontop"),
                vac_z=float(args.min_vac),
                layers=7,
                export_absolute=True,
                her_guardrail=False,
            )
        else:
            out_csv, meta = run_metal_che(
                user_slab_cif=str(slab_path),
                out_root=calc_dir,
                relax_mode=args.relax_mode,
                user_ads_sites=user_ads_sites,
                sites=("ontop", "bridge", "fcc"),
                vac_z=max(20.0, float(args.min_vac)),
                layers=7,
                export_absolute=True,
                her_guardrail=False,
            )
        t_che1 = time.perf_counter()

        # 7) rank + packetize
        t_rank0 = time.perf_counter()
        df = pd.read_csv(out_csv) if out_csv and Path(out_csv).is_file() else pd.DataFrame([])
        df.to_parquet(mp_dir / "ocp_results.parquet", index=False)

        # QA: exclude migrated and duplicate sites first.
        df_good = df.copy()
        for col in ["migrated", "is_duplicate"]:
            if col in df_good.columns:
                df_good = df_good[df_good[col] == False]  # noqa: E712
        if df_good.empty:
            df_good = df

        topk = df_topk(df_good, args.k_top)

        # Select the first K_dft entries from topk as DFT candidates.
        dft_cands = topk.head(int(args.k_dft)).to_dict(orient="records")

        packet = {
            "run_id": run_id,
            "mp_id": mpid,
            "mtype": mtype,
            "slab": {
                "miller": tuple(args.miller),
                "chosen_candidate": chosen_meta,
                "structure_report_summary": {
                    "issues": rep_dict.get("issues", []),
                    "area_xy": rep_dict.get("area_xy", None),
                    "vacuum_z": rep_dict.get("vacuum_z", None),
                    "recommend_repeat": rep_dict.get("recommend_repeat", None),
                },
                "slab_cif": str(slab_path.resolve()),
            },
            "che_meta": meta,
            "topk": topk.to_dict(orient="records"),
            "dft_request_packet": {
                "ask_to_act": True,
                "k_dft": int(args.k_dft),
                "candidates": dft_cands,
                "dft_protocol_id": "qe_v1_placeholder",
                "note": "This is a pilot packet. DFT execution is intentionally not run in this weekend MVP.",
            },
            "recipe": {
                "feasible": "unknown",
                "reason": "Pilot mode: synthesis feasibility is not validated yet.",
                "template": {
                    "route": "TBD",
                    "precursors": [],
                    "steps": [],
                    "notes": ["Fill with lab-available precursors and realistic temperatures."],
                },
            },
            "timing_sec": {
                "t_load_bulk": t_load1 - t_load0,
                "t_slabify": t_slab1 - t_slab0,
                "t_structure_check": t_chk1 - t_chk0,
                "t_site_gen": t_site1 - t_site0,
                "t_che": t_che1 - t_che0,
                "t_rank_packet": time.perf_counter() - t_rank0,
                "t_total_for_mpid": time.perf_counter() - mp_t0,
            },
        }

        (mp_dir / "dft_request_packet.json").write_text(json.dumps(packet, indent=2), encoding="utf-8")
        # Summary report
        (mp_dir / "topk_report.md").write_text(
            f"# {mpid} ({mtype})\n\n"
            f"- relax_mode: {args.relax_mode}\n"
            f"- slab: miller={tuple(args.miller)} | n_atoms={len(slab_atoms)}\n"
            f"- issues: {packet['slab']['structure_report_summary']['issues']}\n\n"
            f"## Top-{int(args.k_top)} (sorted by |ΔG_H|)\n\n"
            + topk.to_markdown(index=False)
            + "\n",
            encoding="utf-8",
        )

        results_packets.append(packet)
        t_rank1 = time.perf_counter()

    profile["timing_sec"]["t_total"] = time.perf_counter() - t0
    profile["counts"]["n_mpids"] = len(args.mpids)
    (out_root / "profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    (out_root / "summary.json").write_text(json.dumps(results_packets, indent=2), encoding="utf-8")

    print(f"[DONE] run_id={run_id}")
    print(f"  out_root: {out_root.resolve()}")
    print(f"  profile:  {(out_root/'profile.json').resolve()}")
    print("  next: check per-mpid dft_request_packet.json + topk_report.md")


if __name__ == "__main__":
    main()