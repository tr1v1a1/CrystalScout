"""物理工具：CHGNet 能量、力和弛豫。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import importlib.metadata
import json
import time
from pathlib import Path
from time import perf_counter

import chgnet
import numpy as np
import torch
from ase import units
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE
from chgnet.model import CHGNet
from chgnet.model.dynamics import CHGNetCalculator
from pymatgen.io.ase import AseAtomsAdaptor

from structure_utils import fingerprint


# ===========================================================
#                 Configuration and Constants
# ===========================================================
CHECKPOINT = (
    Path(chgnet.__file__).resolve().parent
    / "pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar"
)


# ===========================================================
#                          Load Model
# ===========================================================
def load_model(device="cpu"):
    """加载随包权重。显式要求 CUDA 时核对设备并禁止 CPU 回退。"""
    torch.set_num_threads(2)
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Bundled CHGNet checkpoint missing: {CHECKPOINT}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA backend unavailable")
    model = CHGNet.load(model_name="0.3.0", use_device=device, verbose=False)
    if next(model.parameters()).device.type != device:
        raise RuntimeError("Requested compute backend unavailable")
    model.eval()
    model.graph_converter.set_isolated_atom_response("error")
    identity = {
        "model": "CHGNet",
        "model_version": model.version,
        "package_version": importlib.metadata.version("chgnet"),
        "torch_version": importlib.metadata.version("torch"),
        "checkpoint_path": str(CHECKPOINT),
        "device": str(next(model.parameters()).device),
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "cuda": torch.version.cuda,
        "torch_num_threads": torch.get_num_threads(),
        "training": bool(model.training),
        "isolated_atom_response": "error",
    }
    _check_model(model)
    return model, identity


def _check_model(model):
    """检查模型是否满足评估要求。"""
    if model.version != "0.3.0" or not model.is_intensive:
        raise ValueError("This evaluator requires intensive CHGNet 0.3.0 energies")
    if model.training:
        raise ValueError("This evaluator requires an eval-mode model")
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Force prediction needs autograd; do not use inference_mode")


def _finite_array(value, shape, name):
    """检查数组中的非有限值。"""
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(
            f"Invalid {name}: expected finite shape {shape}, got {array.shape}"
        )
    return array


def predict(model, structure):
    """Return energy and Cartesian forces; fmax is max_i ||F_i||_2."""
    started = time.perf_counter()
    _check_model(model)
    if not len(structure) or not structure.is_ordered or not all(structure.lattice.pbc):
        raise ValueError(
            "Prediction requires a nonempty, ordered, 3D-periodic structure"
        )
    _finite_array(structure.cart_coords, (len(structure), 3), "positions")
    _finite_array(structure.lattice.matrix, (3, 3), "lattice")
    structure_hash = fingerprint(structure)
    # Forces differentiate total energy with respect to atomic positions.
    with torch.enable_grad():
        output = model.predict_structure(structure, task="efs")
    energy = float(_finite_array(output["e"], (), "energy"))
    forces = _finite_array(output["f"], (len(structure), 3), "forces")
    result = {
        "status": "ok",
        "model_version": model.version,
        "structure_hash": structure_hash,
        "n_atoms": len(structure),
        "stress_GPa": _finite_array(output["s"], (3, 3), "stress").tolist(),
        "energy_eV_per_atom": energy,
        "energy_total_eV": energy * len(structure),
        "forces_eV_per_A": forces.tolist(),
        "fmax_eV_per_A": float(np.linalg.norm(forces, axis=1).max()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    json.dumps(result, allow_nan=False)
    return result


def relax(model, structure, steps=40, fmax=0.05, *, cell_stress_GPa=None):
    """Run bounded FIRE, optionally relaxing the cell at zero external pressure.

    The default fixes the lattice. A positive cell_stress_GPa enables all lattice
    strains and bounds absolute principal stress for early stopping. At the step
    cap the atomic-force export criterion remains the same for both tools.
    """
    started = time.perf_counter()
    _check_model(model)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if not np.isfinite(fmax) or fmax <= 0:
        raise ValueError("fmax must be finite and positive, in eV/Angstrom")
    move_cell = cell_stress_GPa is not None
    if move_cell and (not np.isfinite(cell_stress_GPa) or cell_stress_GPa <= 0):
        raise ValueError("cell_stress_GPa must be finite and positive")
    input_hash = fingerprint(structure)
    atoms = AseAtomsAdaptor.get_atoms(structure.copy())
    if atoms.constraints:
        raise ValueError("This experiment requires unconstrained atomic positions")
    atoms.calc = CHGNetCalculator(
        model=model,
        use_device=next(model.parameters()).device.type,
        on_isolated_atoms="error",
    )
    optimizer = FIRE(FrechetCellFilter(atoms) if move_cell else atoms, logfile=None)
    trajectory = []

    def record_step():
        """保存原子力；晶胞可变时同时保存晶格和应力。"""
        energy = float(
            _finite_array(atoms.get_potential_energy(), (), "trajectory energy")
        )
        forces = _finite_array(atoms.get_forces(), (len(atoms), 3), "trajectory forces")
        positions = _finite_array(
            atoms.get_positions(), (len(atoms), 3), "trajectory positions"
        )
        trajectory.append(
            {
                "step": int(optimizer.nsteps),
                "energy_total_eV": energy,
                "forces_eV_per_A": forces.tolist(),
                "positions_A": positions.tolist(),
            }
        )
        if move_cell:
            stress = atoms.get_stress(voigt=False) / units.GPa
            trajectory[-1].update(
                lattice_A=atoms.cell.array.tolist(),
                max_abs_principal_stress_GPa=float(
                    np.max(np.abs(np.linalg.eigvalsh(stress)))
                ),
            )

    optimizer.attach(record_step, interval=1)
    with torch.enable_grad():
        if move_cell:
            # 广义力含晶格自由度，不能直接拿它与原子力阈值比较。
            for _ in optimizer.irun(fmax=0.0, steps=steps):
                force = np.linalg.norm(atoms.get_forces(), axis=1).max()
                if (
                    force < fmax
                    and trajectory[-1]["max_abs_principal_stress_GPa"] < cell_stress_GPa
                ):
                    break
            optimizer_converged = bool(force < fmax)
        else:
            optimizer_converged = bool(optimizer.run(fmax=float(fmax), steps=steps))
    if not move_cell and not np.allclose(
        atoms.cell.array, structure.lattice.matrix, rtol=0, atol=1e-12
    ):
        raise RuntimeError("Fixed-cell optimizer unexpectedly changed the lattice")
    final_structure = structure.copy()
    if move_cell:
        final_structure.lattice = atoms.cell.array
    # Preserve source properties and site order without adding calculator magmoms.
    for index, delta in enumerate(atoms.get_positions() - final_structure.cart_coords):
        final_structure.translate_sites(
            index, delta, frac_coords=False, to_unit_cell=True
        )
    # xyz 是由分数坐标与晶格派生的缓存。先统一重建，再把能量、力和哈希绑定到存盘构型。
    final_structure = type(structure).from_dict(final_structure.as_dict())
    final_prediction = predict(model, final_structure)
    converged = optimizer_converged and final_prediction["fmax_eV_per_A"] < fmax
    if optimizer_converged and not converged:
        raise RuntimeError(
            "FIRE convergence disagrees with independently recomputed forces"
        )
    result = {
        "status": "converged" if converged else "step_limit",
        "converged": converged,
        "optimizer": "ASE FIRE",
        "relax_cell": move_cell,
        "optimizer_steps": int(optimizer.nsteps),
        "step_limit": steps,
        "fmax_threshold_eV_per_A": float(fmax),
        "input_structure_hash": input_hash,
        "final_structure_hash": fingerprint(final_structure),
        "final_prediction": final_prediction,
        "trajectory": trajectory,
        "elapsed_seconds": time.perf_counter() - started,
    }
    if move_cell:
        result.update(
            cell_filter="FrechetCellFilter",
            early_stress_threshold_GPa=cell_stress_GPa,
            final_max_abs_principal_stress_GPa=trajectory[-1][
                "max_abs_principal_stress_GPa"
            ],
        )
    if fingerprint(structure) != input_hash:
        raise RuntimeError("Relaxation mutated its input structure")
    json.dumps(result, allow_nan=False)
    return final_structure, result


_FORCE_DISAGREEMENT = "FIRE convergence disagrees with independently recomputed forces"


# ===========================================================
#                   Bounded FIRE Relaxation
# ===========================================================
def _bounded_fire(model, structure, steps, fmax, cell_stress_GPa):
    """Last local pass after three verified force disagreements. Keep the frozen FIRE trajectory format."""
    _check_model(model)
    initial_hash = fingerprint(structure)
    atoms = AseAtomsAdaptor.get_atoms(structure.copy())
    if atoms.constraints:
        raise ValueError("This experiment requires unconstrained atomic positions")
    atoms.calc = CHGNetCalculator(
        model=model,
        use_device=next(model.parameters()).device.type,
        on_isolated_atoms="error",
    )
    move_cell = cell_stress_GPa is not None
    fire = FIRE(FrechetCellFilter(atoms) if move_cell else atoms, logfile=None)
    trace = []

    def record():
        """记录当前原子构型的力等物理量。"""
        forces = _finite_array(atoms.get_forces(), (len(atoms), 3), "trajectory forces")
        xyz = _finite_array(
            atoms.get_positions(), (len(atoms), 3), "trajectory positions"
        )
        energy = _finite_array(atoms.get_potential_energy(), (), "trajectory energy")
        step = dict(
            step=int(fire.nsteps),
            energy_total_eV=float(energy),
            forces_eV_per_A=forces.tolist(),
            positions_A=xyz.tolist(),
        )
        if move_cell:
            stress = atoms.get_stress(voigt=False) / units.GPa
            step.update(
                lattice_A=atoms.cell.array.tolist(),
                max_abs_principal_stress_GPa=float(
                    np.max(np.abs(np.linalg.eigvalsh(stress)))
                ),
            )
        trace.append(step)

    fire.attach(record, interval=1)
    with torch.enable_grad():
        if move_cell:
            for _ in fire.irun(fmax=0.0, steps=steps):
                if (
                    np.linalg.norm(atoms.get_forces(), axis=1).max() < fmax
                    and trace[-1]["max_abs_principal_stress_GPa"] < cell_stress_GPa
                ):
                    break
        else:
            fire.run(fmax=fmax, steps=steps)
    final = structure.copy()
    if move_cell:
        final.lattice = atoms.cell.array
    elif not np.allclose(atoms.cell.array, final.lattice.matrix, rtol=0, atol=1e-12):
        raise RuntimeError("Fixed-cell optimizer unexpectedly changed the lattice")
    for i, delta in enumerate(atoms.get_positions() - final.cart_coords):
        final.translate_sites(i, delta, frac_coords=False, to_unit_cell=True)
    final = type(structure).from_dict(final.as_dict())
    prediction = predict(model, final)
    if fingerprint(structure) != initial_hash:
        raise RuntimeError("Relaxation mutated its input structure")
    receipt = dict(
        optimizer="ASE FIRE",
        relax_cell=move_cell,
        optimizer_steps=int(fire.nsteps),
        step_limit=steps,
        input_structure_hash=initial_hash,
        final_structure_hash=fingerprint(final),
        final_prediction=prediction,
        trajectory=trace,
    )
    if move_cell:
        receipt.update(
            cell_filter="FrechetCellFilter",
            early_stress_threshold_GPa=cell_stress_GPa,
            final_max_abs_principal_stress_GPa=trace[-1][
                "max_abs_principal_stress_GPa"
            ],
        )
    return final, receipt


def safe_relax(model, structure, steps=40, fmax=0.05, *, cell_stress_GPa=None):
    """Retry only the frozen optimizer/recomputed-force disagreement from the same input."""
    began = perf_counter()
    attempts = []
    for factor in (1.0, 0.96, 0.85):
        threshold = fmax * factor
        attempts.append(threshold)
        try:
            final, receipt = relax(
                model,
                structure,
                steps=steps,
                fmax=threshold,
                cell_stress_GPa=cell_stress_GPa,
            )
        except RuntimeError as exc:
            if exc.args != (_FORCE_DISAGREEMENT,):
                raise
        else:
            if factor == 1.0:
                return final, receipt
            break
    else:
        attempts.append(fmax)
        final, receipt = _bounded_fire(model, structure, steps, fmax, cell_stress_GPa)
    force = receipt["final_prediction"]["fmax_eV_per_A"]
    if not np.isfinite(force):
        raise ValueError("Nonfinite final force after FIRE")
    converged = bool(force < fmax)
    receipt.update(
        status="converged" if converged else "step_limit",
        converged=converged,
        fmax_threshold_eV_per_A=fmax,
        tier2_fire_thresholds_eV_per_A=attempts,
        elapsed_seconds=perf_counter() - began,
    )
    return final, receipt
