"""Warm scientific models, immutable V5 geometry capture and both terminal cell conventions."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import fcntl
import math
import os
import shutil
import signal
import sys
import time
import traceback
from contextlib import ExitStack, nullcontext, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from pymatgen.core import Structure

from memory.resource_guard import peak_rss_bytes
from physics import assets
from physics.assets import EVALUATOR, PPD, auxiliary, digest, read, save
from physics.device import compute_device
from physics.phase_domain import restricted
from physics.relaxation_guard import InfrastructureError, Quarantine, guard
from physics.structures import structure_digest


# ===========================================================
#            Screening Deadlines and Classification
# ===========================================================
class OfficialDeadline(BaseException):
    """标记正式评估超过时间限制。"""
    pass


def classify_screen(energy, prediction):
    """对预筛结果分类。"""
    if not math.isfinite(energy):
        raise ValueError("Nonfinite hull energy")
    row = dict(static_hull_eV_per_atom=energy)
    # 先按静态凸包能截断，再检查拓扑预测，避免将缺失预测误判为平庸态。
    if energy > 0.2:
        return dict(row, status="reject_static_energy")
    if not prediction or prediction.get("status") != "ok":
        return dict(row, status="failed_xbert")
    label = prediction["predicted_class"]
    if label not in ("TI_or_TCI", "TSM", "trivial"):
        raise ValueError("Unknown topology class")
    return dict(
        row,
        status="reject_trivial" if label == "trivial" else "ready_for_relaxation",
        xbert_class=label,
        nontrivial_probability=1 - prediction["probabilities"]["trivial"],
    )


# ===========================================================
#                      Physics Evaluation
# ===========================================================
class Science:
    """管理工作进程复用的物理评估资源。"""
    def __init__(self, reference, stack):
        """Initialize Science state and dependencies."""
        import torch

        from physics.evaluation import v5 as aligned_score_worker
        from physics.relaxation import load_model

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        self.reference = reference
        self.pack = auxiliary("phase76.pkl.gz")
        self.phase = restricted(self.pack)
        self.phase_sha = digest(self.pack)
        self.policy = read(auxiliary("policy.json"))
        if set(self.policy["elements"]) != self.phase.ppd_mp.allowed:
            raise ValueError("Phase domain does not match policy")
        self.device = compute_device()
        self.generation, _ = load_model(self.device)
        from agent import selection

        if "speed" in selection.flags():
            torch.set_num_threads(1)
        sys.path.insert(0, str(EVALUATOR))
        from utils import StructureEvaluator, stability_calculator

        def phase(path):
            """查询指定组成的相图数据。"""
            if Path(path).resolve() != PPD.resolve():
                raise ValueError("V5 requested another phase artifact")
            return self.phase

        with patch.object(stability_calculator, "EHullCalculator", phase):
            self.evaluator = StructureEvaluator(
                mlip="chgnet", ppd_path=str(PPD), device=self.device
            )
        self.oracle = self.evaluator.oracle
        training, self.references = (
            aligned_score_worker.external_reference(reference)
            if reference is not None
            else ([], {})
        )
        self.evaluator.training_structures = training
        self.evaluator.training_formulas = {
            formula: [cell for _, cell in rows]
            for formula, rows in self.references.items()
        }
        self.nref = len(training)
        self.ref_sha = digest(reference) if reference is not None else None
        xb = assets.official_xbert()
        device = torch.device(self.device)
        model = xb._load_model(assets.WEIGHTS, device)
        featurizer = xb.XBERTFeaturizer(assets.XB / "assets", symprec=assets.SYMPREC)
        stack.enter_context(patch.object(xb, "_load_model", return_value=model))
        stack.enter_context(
            patch.object(xb, "XBERTFeaturizer", return_value=featurizer)
        )

    def evaluate_search(self, cell, observer):
        """执行搜索阶段的物理评估。"""
        if self.reference is None:
            # The aggregate evaluator assumes a populated novelty reference. Run its
            # original stability oracle directly, with identical capture and guards.
            observer.evaluate([cell])
            entry = observer.rows[0]
            entry.update(
                search_proxy_only=True,
                official_hit=None,
                mp_stable=bool(
                    entry["official_valid"] and entry["official_hull_eV_per_atom"] < 0
                ),
            )
            return entry, dict(search_proxy_only=True, mp_stable=entry["mp_stable"])
        results = self.evaluator.evaluate([cell], calculate_stability=True)
        entry = observer.rows[0]
        entry["official_hit"] = (
            bool(
                self.evaluator.calculate_sun([cell], observer.evaluations)[
                    "both_novel_count"
                ]
            )
            if entry["official_valid"]
            else None
        )
        if (
            int(entry["official_hit"] is True)
            != results["novelty"]["sun_both_novel_count"]
        ):
            raise ValueError("Single-candidate V5 novelty mismatch")
        return entry, results

    def score(self, dest, payload, row):
        """计算候选结构的评估结果。"""
        from utils.stability_calculator import StabilityCalculator

        from physics.evaluation.capture import CapturedOracle, native
        from physics.evaluation.quality import validate_final
        from physics.evaluation.terminal import dual_cells
        from physics.evaluation.xbert import bind_predictions

        cell = Structure.from_dict(payload)
        cid = row["candidate_id"]
        mapping = dict(
            order=0,
            candidate_id=cid,
            root_id=row["root_id"],
            formula=cell.composition.reduced_formula,
            relaxed_sha256=structure_digest(payload),
        )
        trial = dest / f"try_{len(list(dest.glob('try_*')))+1}"
        trial.mkdir()
        syms = {e.symbol for e in cell.composition.elements}
        if not syms <= set(self.policy["elements"]):
            raise ValueError("Candidate outside protocol domain")
        policy = dict(
            self.policy,
            tau=(
                self.policy["tau_4f"]
                if syms.intersection(self.policy["expanded_4f"])
                else self.policy["tau"]
            ),
        )
        for name, value in (
            ("inputs", [payload]),
            ("mapping", [mapping]),
            ("policy", policy),
            ("phase_binding", dict(phase_sha256=self.phase_sha, elements=76)),
        ):
            save(trial / (name + ".json"), value)
        trace = []
        timed = False

        def alarm(*args):
            """在收到超时信号时结束当前评估。"""
            raise OfficialDeadline()

        def deadline(instance, func, seconds, *args, **kwargs):
            """为本次评估设置并恢复超时保护。"""
            nonlocal timed
            start = time.monotonic()
            previous = signal.signal(signal.SIGALRM, alarm)
            save(trial / "fire_clock.json", dict(start=start, official_s=seconds))
            signal.setitimer(signal.ITIMER_REAL, seconds)
            try:
                return func(*args, **kwargs)
            except OfficialDeadline:
                timed = True
                return None
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous)
                save(
                    trial / "fire_end.json",
                    dict(seconds=time.monotonic() - start, timeout=timed),
                )

        started = time.monotonic()
        observer = CapturedOracle(self.oracle, [mapping], trial / "captured", [cell])
        try:
            with (trial / "evaluator.log").open("x") as log, redirect_stdout(
                log
            ), redirect_stderr(log), guard(policy, trace.append), patch.object(
                StabilityCalculator, "_safe_timeout_wrapper", deadline
            ), patch.object(
                self.evaluator, "oracle", observer
            ):
                entry, results = self.evaluate_search(cell, observer)
                save(trial / "results.json", native(results))
                validate_final(
                    entry,
                    self.oracle.stability_calculator.chgnet,
                    self.references if self.reference is not None else None,
                    trial / "captured" / cid,
                    self.reference.name if self.reference is not None else "mp-blind",
                    self.nref,
                )
                if entry.get("science"):
                    cif = Path(entry["final"]["cif"])
                    xb = trial / "xbert"
                    (xb / "inputs").mkdir(parents=True)
                    supplied = xb / "inputs" / (cid + ".cif")
                    shutil.copyfile(cif, supplied)
                    if digest(supplied) != entry["final"]["cif_sha256"]:
                        raise ValueError("Saved CIF digest mismatch")
                    prediction = assets.predict_cifs([supplied], True)[0]
                    if Path(prediction["path"]) != supplied:
                        raise ValueError("XBERT identity mismatch")
                    save(
                        xb / "mapping.json",
                        [
                            dict(
                                candidate_id=cid,
                                structure_sha256=entry["final"]["sha256"],
                                cif_sha256=digest(supplied),
                            )
                        ],
                    )
                    save(xb / "results.json", [prediction])
                    bind_predictions([entry], [prediction])
                    entry["dual"] = dual_cells([entry], trial)[0]
                status = (
                    "official_invalid"
                    if not entry["official_valid"]
                    else "pass"
                    if entry.get("mp_stable", entry["official_hit"])
                    else "physical_miss"
                )
                if entry["official_valid"] and (
                    not entry.get("dual")
                    or (entry.get("topology") or {}).get("status") != "ok"
                ):
                    status = "unresolved_science"
                save(
                    trial / "comparison.json",
                    dict(
                        entries=[entry],
                        device=self.device,
                        relaxation_inputs=1,
                        auxiliary_relaxations=0,
                        reference=dict(
                            file=self.reference.name
                            if self.reference is not None
                            else "mp-blind",
                            rows=self.nref,
                            sha256=self.ref_sha,
                        ),
                    ),
                )
                out = dict(status=status, entry=entry, official_timeout=timed)
        except Quarantine as exc:
            out = dict(
                status="resource_quarantined", reason=exc.reason, official_timeout=False
            )
        elapsed = time.monotonic() - started
        out.update(
            wall=elapsed,
            total_wall=elapsed,
            total_elapsed=elapsed,
            graphs=len(trace),
            minimum_ratio=min((v["ratio"] for v in trace), default=None),
            attempts=len(list(dest.glob("try_*"))),
            fire_elapsed=(
                read(trial / "fire_end.json")["seconds"]
                if (trial / "fire_end.json").exists()
                else None
            ),
        )
        save(trial / "outcome.json", out)
        save(trial / "result.json", out)
        save(dest / "outcome.json", out)
        return out

    def candidate(self, data, retry):
        """构造单个候选结构的评估结果。"""
        from physics.relaxation import safe_relax

        row = data["row"]
        folder = Path(data["folder"])
        with (folder / "physics.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (folder / "process.json").exists():
                return read(folder / "process.json")
            raw = read(folder / "raw.json")
            if structure_digest(raw) != row["edited_sha256"]:
                raise ValueError("Generation input identity mismatch")
            cell = Structure.from_dict(raw)
            receipt = folder / "generation_relax.json"
            if not receipt.exists():
                if (folder / "formal_started.json").exists() and not retry:
                    row.update(status="interrupted_formal")
                    save(folder / "process.json", row)
                    return row
                save(
                    folder / "formal_started.json",
                    dict(
                        edited_sha256=row["edited_sha256"],
                        start=time.time(),
                        retry=retry,
                    ),
                )
                try:
                    from physics.edit_policy import active_flags
                    from physics.relaxation import relax_candidate_vc

                    if "p1" in active_flags():
                        # 正式名额记账后执行变胞生成弛豫，未收敛或爆胞时三级回退至固定晶格
                        storage = nullcontext()
                        if data.get("offload_generation"):
                            from memory.retry import saved_tensors

                            storage = saved_tensors(folder)
                        with storage:
                            relaxed, res = relax_candidate_vc(
                                self.generation,
                                cell,
                                prescale=float(row.get("prescale", 1.0)),
                            )
                    else:
                        relaxed, res = safe_relax(self.generation, cell, 40, 0.05)
                except (ValueError, RuntimeError, FloatingPointError) as exc:
                    res = dict(
                        converged=False,
                        status="generation_relaxation_error",
                        error_type=type(exc).__name__,
                    )
                if res["converged"]:
                    save(folder / "input.json", relaxed.as_dict())
                save(receipt, res)
            res = read(receipt)
            row.update(relaxation=res, status=res["status"])
            if res["converged"]:
                path = folder / "input.json"
                payload = read(path)
                row.update(input_path=str(path), input_sha256=structure_digest(payload))
                official = folder / "official"
                official.mkdir(exist_ok=True)
                outcome = (
                    read(official / "outcome.json")
                    if (official / "outcome.json").exists()
                    else self.score(official, payload, row)
                )
                row.update(
                    official_path=str(official / "outcome.json"),
                    status=outcome["status"],
                )
            save(folder / "process.json", row)
            return row


# ===========================================================
#                   Command Line Entry Point
# ===========================================================
def main():
    """解析命令行选项并启动对应任务。"""
    folder, reference, *options = sys.argv[1:]
    if options not in ([], ["--no-gap-model"]):
        raise ValueError("Unexpected physics worker options")
    no_gap_model = True
    folder = Path(folder)
    with ExitStack() as stack:
        science = Science(None if reference == "--mp-blind" else Path(reference), stack)
        save(
            folder / "ready.json",
            dict(
                pid=os.getpid(),
                cpu_threads=1,
                phase_sha256=science.phase_sha,
                reference_rows=science.nref,
                no_gap_model=no_gap_model,
            ),
        )
        for line in sys.stdin:
            task = Path(line.rstrip("\n"))
            req = read(task / "request.json")
            try:
                from physics.screen import screen

                data = (
                    screen(science, req["value"], task, no_gap_model=no_gap_model)
                    if req["kind"] == "screen"
                    else science.candidate(req["value"], req["retry"])
                )
                reply = dict(value=data, peak_rss_bytes=peak_rss_bytes())
            except (OSError, InfrastructureError) as exc:
                reply = dict(infrastructure_fault=type(exc).__name__)
                traceback.print_exc()
            except Exception as exc:
                reply = dict(fatal=type(exc).__name__)
                traceback.print_exc()
            save(task / "reply.json", dict(reply, job=task.name))
