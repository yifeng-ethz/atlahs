"""Blocking subprocess contract between a scheduler step and a simulator.

The bridge deliberately has no simulator-specific imports.  It writes one
JSON manifest per scheduler iteration, launches the configured command, and
does not return until that command writes a matching completion result.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class SimulatorStepError(RuntimeError):
    """Raised when a simulator step fails or violates the bridge contract."""


@dataclass(frozen=True)
class SimulatorStepResult:
    """Validated result returned by one blocking simulator invocation."""

    iteration: int
    wall_time_s: float
    simulated_time_us: float
    iteration_dir: Path
    payload: dict[str, Any]


class BlockingSimulatorBridge:
    """Invoke one external simulator command for every scheduler iteration.

    The command is a shell-like string that is tokenized with ``shlex`` but is
    executed without a shell.  It may use ``{manifest}``, ``{result}``,
    ``{iteration_dir}``, and ``{iteration}`` placeholders.
    """

    ENV_COMMAND = "ATLAHS_CLOSED_LOOP_COMMAND"
    ENV_OUTPUT_DIR = "ATLAHS_CLOSED_LOOP_OUTPUT_DIR"
    ENV_TIMEOUT_S = "ATLAHS_CLOSED_LOOP_TIMEOUT_S"
    ENV_MIN_WALL_TIME_S = "ATLAHS_CLOSED_LOOP_MIN_WALL_TIME_S"

    def __init__(
        self,
        command_template: str,
        output_dir: Path | str,
        *,
        timeout_s: float | None = None,
        min_wall_time_s: float = 0.001,
    ) -> None:
        if not command_template.strip():
            raise ValueError("a non-empty simulator command is required")
        if timeout_s is not None and timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if min_wall_time_s < 0:
            raise ValueError("min_wall_time_s cannot be negative")

        self.command_template = command_template
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.timeout_s = timeout_s
        self.min_wall_time_s = min_wall_time_s
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._iteration = self._next_iteration()

    @classmethod
    def from_env(cls) -> "BlockingSimulatorBridge":
        """Build a bridge from the closed-loop environment variables."""

        command = os.environ.get(cls.ENV_COMMAND, "")
        if not command:
            raise SimulatorStepError(
                f"{cls.ENV_COMMAND} is required; refusing to advance the "
                "scheduler without a simulator"
            )
        output_dir = os.environ.get(cls.ENV_OUTPUT_DIR, "closed-loop-results")
        timeout_value = os.environ.get(cls.ENV_TIMEOUT_S)
        min_wall_value = os.environ.get(cls.ENV_MIN_WALL_TIME_S, "0.001")
        return cls(
            command,
            output_dir,
            timeout_s=float(timeout_value) if timeout_value else None,
            min_wall_time_s=float(min_wall_value),
        )

    def run(self, step: dict[str, Any]) -> SimulatorStepResult:
        """Run a simulator synchronously and validate its completion record."""

        iteration = self._iteration
        self._iteration += 1
        iteration_dir = self.output_dir / f"iteration-{iteration:05d}"
        iteration_dir.mkdir(parents=False, exist_ok=False)
        manifest_path = iteration_dir / "scheduler-step.json"
        result_path = iteration_dir / "simulator-result.json"
        log_path = iteration_dir / "runner.log"

        manifest = {
            "schema": "atlahs-closed-loop-step-v1",
            "iteration": iteration,
            "created_time_ns": time.time_ns(),
            **step,
        }
        self._write_json(manifest_path, manifest)
        command = self._render_command(
            manifest_path=manifest_path,
            result_path=result_path,
            iteration_dir=iteration_dir,
            iteration=iteration,
        )
        (iteration_dir / "command.json").write_text(
            json.dumps(command, indent=2) + "\n", encoding="utf-8"
        )

        start_ns = time.monotonic_ns()
        try:
            with log_path.open("w", encoding="utf-8") as log_file:
                completed = subprocess.run(
                    command,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    check=False,
                    timeout=self.timeout_s,
                )
        except subprocess.TimeoutExpired as exc:
            raise SimulatorStepError(
                f"simulator iteration {iteration} timed out after "
                f"{self.timeout_s}s; see {log_path}"
            ) from exc
        wall_time_s = (time.monotonic_ns() - start_ns) / 1e9

        if completed.returncode != 0:
            raise SimulatorStepError(
                f"simulator iteration {iteration} exited with "
                f"{completed.returncode}; see {log_path}"
            )
        if not result_path.is_file():
            raise SimulatorStepError(
                f"simulator iteration {iteration} did not write {result_path}"
            )

        payload = json.loads(result_path.read_text(encoding="utf-8"))
        if payload.get("schema") != "atlahs-closed-loop-result-v1":
            raise SimulatorStepError("simulator result has an unknown schema")
        if payload.get("status") != "completed":
            raise SimulatorStepError("simulator result is not marked completed")
        if payload.get("iteration") != iteration:
            raise SimulatorStepError("simulator result iteration does not match")
        simulated_time_us = float(payload.get("simulated_time_us", -1.0))
        no_fabric_work = payload.get("no_fabric_work") is True
        completion = payload.get("completion_validation")
        flow_count = payload.get("flow_count")
        valid_empty_step = (
            no_fabric_work
            and simulated_time_us == 0
            and isinstance(flow_count, int)
            and not isinstance(flow_count, bool)
            and flow_count == 0
            and isinstance(completion, dict)
            and completion.get("status") == "not-run-no-fabric-work"
        )
        if (
            not math.isfinite(simulated_time_us)
            or simulated_time_us < 0
            or (simulated_time_us == 0 and not valid_empty_step)
        ):
            raise SimulatorStepError(
                "simulated_time_us must be positive unless an exact empty fabric "
                "flow set is explicitly validated"
            )
        if not valid_empty_step and wall_time_s < self.min_wall_time_s:
            raise SimulatorStepError(
                f"simulator iteration {iteration} returned in {wall_time_s:.6f}s, "
                f"below the {self.min_wall_time_s:.6f}s sanity threshold"
            )

        record = {
            "iteration": iteration,
            "wall_time_s": wall_time_s,
            "simulated_time_us": simulated_time_us,
            "slowdown_vs_simulated": (
                wall_time_s / (simulated_time_us / 1e6) if simulated_time_us > 0 else ""
            ),
            "no_fabric_work": valid_empty_step,
            "scheduled_tokens": int(step.get("total_num_scheduled_tokens", 0)),
            "request_count": len(step.get("requests", [])),
            "result_path": str(result_path),
        }
        self._append_iteration_record(record)
        self._write_json(
            iteration_dir / "bridge-result.json",
            {"schema": "atlahs-closed-loop-bridge-v1", **record},
        )
        return SimulatorStepResult(
            iteration=iteration,
            wall_time_s=wall_time_s,
            simulated_time_us=simulated_time_us,
            iteration_dir=iteration_dir,
            payload=payload,
        )

    def _next_iteration(self) -> int:
        existing = [
            path.name for path in self.output_dir.glob("iteration-*") if path.is_dir()
        ]
        numbers = []
        for name in existing:
            try:
                numbers.append(int(name.rsplit("-", 1)[1]))
            except ValueError:
                continue
        return max(numbers, default=-1) + 1

    def _render_command(
        self,
        *,
        manifest_path: Path,
        result_path: Path,
        iteration_dir: Path,
        iteration: int,
    ) -> list[str]:
        values = {
            "manifest": str(manifest_path),
            "result": str(result_path),
            "iteration_dir": str(iteration_dir),
            "iteration": str(iteration),
        }
        try:
            return [
                part.format(**values) for part in shlex.split(self.command_template)
            ]
        except KeyError as exc:
            raise SimulatorStepError(
                f"unknown command placeholder: {exc.args[0]}"
            ) from exc

    def _append_iteration_record(self, record: dict[str, Any]) -> None:
        path = self.output_dir / "iterations.csv"
        fieldnames = list(record)
        write_header = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(record)

    @staticmethod
    def _write_json(path: Path, value: dict[str, Any]) -> None:
        path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
