"""ERF process lifecycle and conversion, independent of the desktop frontend."""

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import queue
import re
import signal
import shutil
import subprocess
import tempfile
import threading
import time

import numpy as np

from .archive import (
    ArchiveWriter,
    AtmosphereRun,
    normalize_surface,
    normalize_volume,
    atomic_json,
)
from .config import Atmosphere3DConfig
from .prepare import prepare_files, erf_inputs, thermal_tendency


class AtmosphericBackend(ABC):
    @abstractmethod
    def prepare(self, directory): ...

    @abstractmethod
    def run(self, directory, progress=None, cancel=None, *, resume=False): ...


def extract(plot, executable, *, level=None, index_origin=None):
    with tempfile.TemporaryDirectory(prefix="midgard-extract-") as tmp:
        target = Path(tmp) / "fields"
        command = [str(executable)]
        if level is not None:
            command.extend(["--level", str(level)])
        command.extend([str(plot), str(target)])
        result = subprocess.run(command, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(
                f"ERF output conversion failed: {result.stdout[-1000:]} {result.stderr[-1000:]}"
            )
        header = json.loads(target.with_suffix(".json").read_text())
        if index_origin is not None and header.get("index_origin") != index_origin:
            raise RuntimeError(f"ERF plot footprint shifted in {plot.name}")
        data = np.fromfile(target.with_suffix(".bin"), dtype=np.float64).reshape(
            len(header["fields"]), *header["shape"]
        )
        return header["time"], dict(zip(header["fields"], data))


def checkpoint_time(path):
    lines = (path / "Header").read_text().splitlines()
    if lines[0] != "Checkpoint file for ERF":
        raise ValueError("Expected an ERF checkpoint")
    return float(lines[8].split()[0])


def process_tree_rss(pid):
    """Linux sampled resident memory of the launcher and its descendants."""
    total = 0
    try:
        status = Path(f"/proc/{pid}/status").read_text()
        match = re.search(r"^VmRSS:\s+(\d+)", status, re.MULTILINE)
        total = int(match[1]) * 1024 if match else 0
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
        total += sum(process_tree_rss(int(child)) for child in children)
    except (FileNotFoundError, ProcessLookupError):
        pass
    return total


def completed_native_outputs(log_path):
    """Only trust writes followed by a completion message or the next operation.

    ERF creates Header before all field data, so Header existence alone is not a
    commit marker when a process is cancelled during I/O.
    """
    plots, checkpoints = set(), set()
    pending_plot = pending_checkpoint = None
    if not log_path.exists():
        return plots, checkpoints
    for line in log_path.read_text(errors="replace").splitlines():
        if any(
            marker in line
            for marker in ("Initializing AMReX", "SIGABRT", "SIGINT", "MPI_ABORT")
        ):
            pending_plot = pending_checkpoint = None
        plot = re.search(r"Writing (?:native 3D|2D native) plotfile (\S+)", line)
        check = re.search(r"Writing native checkpoint (\S+)", line)
        if (
            plot
            or check
            or "starts ..." in line
            or "AMReX (" in line
            and "finalized" in line
        ):
            if pending_plot:
                plots.add(pending_plot)
                pending_plot = None
            if pending_checkpoint:
                checkpoints.add(pending_checkpoint)
                pending_checkpoint = None
        if plot:
            pending_plot = plot[1]
        if "3DPlotfile write time" in line and pending_plot:
            plots.add(pending_plot)
            pending_plot = None
        if check:
            pending_checkpoint = check[1]
        if "Checkpoint write time" in line and pending_checkpoint:
            checkpoints.add(pending_checkpoint)
            pending_checkpoint = None
    return plots, checkpoints


class ERFBackend(AtmosphericBackend):
    def __init__(self, config):
        self.config = config

    def provenance(self, engine=None):
        engine = self.config.engine() if engine is None else engine
        if not engine.is_file() or not os.access(engine, os.X_OK):
            raise RuntimeError(
                f"ERF engine is missing: {engine}. Run scripts/build_erf.py first."
            )
        p = engine.with_name("provenance.json")
        if not p.is_file():
            raise RuntimeError(
                "ERF executable needs provenance.json from scripts/build_erf.py"
            )
        provenance = json.loads(p.read_text())
        for name in ("erf_exec", "midgard_extract"):
            path = engine if name == "erf_exec" else engine.with_name(name)
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != provenance.get(name + "_sha256"):
                raise RuntimeError(f"Engine provenance mismatch: {name}")
        return provenance

    def prepare(self, directory, *, sounding_temperature_k=None, bubble_offset_km=None):
        if importlib.util.find_spec("netCDF4") is None:
            raise RuntimeError(
                "3D archives need: pip install -r requirements.txt"
            )
        provenance = self.provenance()
        directory = Path(directory).resolve()
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Output directory must be empty: {directory}")
        terrain, profile = prepare_files(
            self.config, directory, sounding_temperature_k=sounding_temperature_k
        )
        # Keep the exact build available after a later engine upgrade. These
        # independent copies make native checkpoints reproducible and portable.
        bundled = directory / "engine"
        bundled.mkdir()
        for name in ("erf_exec", "midgard_extract", "provenance.json"):
            source = (
                self.config.engine()
                if name == "erf_exec"
                else self.config.engine().with_name(name)
            )
            shutil.copy2(source, bundled / name)
        native = directory / "native"
        native.mkdir()
        for name in ("surface.txt", "terrain.txt", "sounding.txt", "inflow.txt"):
            (directory / name).replace(native / name)
        (native / "inputs").write_text(
            erf_inputs(self.config, terrain, profile, bubble_offset_km=bubble_offset_km)
        )
        writer = ArchiveWriter(directory, self.config, terrain, provenance)
        writer.metadata["inputs_sha256"] = hashlib.sha256(
            (native / "inputs").read_bytes()
        ).hexdigest()
        writer.metadata["input_hashes"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in native.iterdir()
            if p.is_file()
        }
        writer.save_metadata()
        return writer

    def _ingest(self, writer):
        directory = writer.directory
        native = directory / "native"
        extractor = getattr(self, "active_engine", self.config.engine()).with_name(
            "midgard_extract"
        )
        saved = AtmosphereRun(directory)
        level = writer.metadata.get("native_plot_level")
        extract_options = (
            {}
            if level is None
            else dict(
                level=level, index_origin=writer.metadata.get("fine_index_origin")
            )
        )
        committed, _ = completed_native_outputs(native / "engine.log")
        for stream in ("surface", "volume"):
            for path in sorted(native.glob(stream + "[0-9]*")):
                if not path.is_dir() or path.name in self.converted:
                    continue
                # ERF writes job_info after its synchronous multilevel plotfile
                # output. The native anisotropic branch can omit the log line.
                if path.name not in committed and (
                    level is None or not (path / "job_info").is_file()
                ):
                    continue
                seconds, raw = extract(path, extractor, **extract_options)
                if stream == "surface":
                    fields = normalize_surface(raw)
                    times = writer.metadata["surface_times"]
                    previous = max((t for t in times if t < seconds), default=None)
                    amount = fields["precipitation_accumulated"]
                    fields["precipitation"] = np.zeros_like(amount)
                    if previous is not None:
                        old = saved.read(previous, "surface")[
                            "precipitation_accumulated"
                        ]
                        delta = amount - old
                        if np.min(delta) < -1e-6:
                            raise FloatingPointError(
                                "Precipitation accumulation decreased across snapshots"
                            )
                        fields["precipitation"] = (
                            np.maximum(delta, 0) * 3600 / (seconds - previous)
                        )
                    if seconds >= 3600 and seconds - 3600 in times:
                        fields["hourly_precipitation"] = (
                            amount
                            - saved.read(seconds - 3600, "surface")[
                                "precipitation_accumulated"
                            ]
                        )
                else:
                    fields = normalize_volume(raw, self.config)
                    fields["thermal_tendency"] = thermal_tendency(
                        self.config,
                        writer.terrain,
                        fields["temperature"],
                        fields["height_msl"] - writer.terrain["elevation_m"],
                        seconds / 3600,
                    )
                writer.write(stream, seconds, fields)
                self.converted.add(path.name)
                # Refresh manifest after every commit; cached old frames remain immutable.
                saved.metadata = writer.metadata

    def run(self, directory, progress=None, cancel=None, *, resume=False):
        directory = Path(directory).resolve()
        self.active_engine = directory / "engine/erf_exec"
        if not self.active_engine.exists():
            self.active_engine = self.config.engine()
        if resume:
            old = AtmosphereRun(directory)
            old_config = Atmosphere3DConfig.from_dict(old.metadata["config"]).to_dict()
            new_config = self.config.to_dict()
            for key in ("hours", "engine_path", "ranks"):
                old_config.pop(key)
                new_config.pop(key)
            if old_config != new_config:
                raise ValueError(
                    "Restart must retain the original physics, grid, seed and output settings"
                )
            provenance = self.provenance(self.active_engine)
            if provenance != old.metadata["engine"]:
                raise ValueError("Restart requires the same engine and adapter build")
            if (
                hashlib.sha256((directory / "native/inputs").read_bytes()).hexdigest()
                != old.metadata["inputs_sha256"]
            ):
                raise ValueError("Prepared inputs changed since the original run")
            for name, digest in old.metadata.get("input_hashes", {}).items():
                if (
                    hashlib.sha256(
                        (directory / "native" / name).read_bytes()
                    ).hexdigest()
                    != digest
                ):
                    raise ValueError(f"Prepared input changed: {name}")
            _, committed_checkpoints = completed_native_outputs(
                directory / "native/engine.log"
            )
            checkpoints = [
                p
                for p in (directory / "native").glob("checkpoint[0-9]*")
                if (p / "Header").is_file() and p.name in committed_checkpoints
            ]
            if not checkpoints:
                raise ValueError("No completed native checkpoint is available")
            checkpoint = max(checkpoints, key=checkpoint_time)
            restart_time = checkpoint_time(checkpoint)
            if self.config.hours * 3600 <= restart_time:
                raise ValueError(
                    "Restart duration must extend beyond the latest checkpoint"
                )
            writer = ArchiveWriter(directory, self.config, old.terrain, resume=True)
            writer.metadata["config"] = self.config.to_dict()
            writer.metadata.setdefault("restarts", []).append(
                {"checkpoint": checkpoint.name, "seconds": restart_time}
            )
            extra = [
                f"erf.restart={checkpoint.name}",
                f"stop_time={self.config.hours*3600:g}",
            ]
            # Replayed frames beyond the checkpoint are rebuilt, never mixed with an old trajectory.
            for stream in ("surface", "volume"):
                writer.metadata[stream + "_times"] = [
                    t for t in writer.metadata[stream + "_times"] if t <= restart_time
                ]
            writer.metadata["completed_seconds"] = restart_time
            for flux_name in ("boundary_fluxes.csv", "mass_fluxes.csv"):
                flux_log = directory / "native" / flux_name
                if not flux_log.exists():
                    continue
                lines = flux_log.read_text().splitlines()
                kept = lines[:1]
                for line in lines[1:]:
                    try:
                        if float(line.split(",")[0]) <= restart_time:
                            kept.append(line)
                    except ValueError:
                        continue
                temporary = flux_log.with_suffix(".tmp")
                temporary.write_text("\n".join(kept) + "\n")
                temporary.replace(flux_log)
        elif (directory / "metadata.json").exists():
            prepared = AtmosphereRun(directory)
            if prepared.metadata["status"] != "prepared":
                raise FileExistsError("Existing run requires --resume")
            if prepared.metadata["config"] != self.config.to_dict():
                raise ValueError("Prepared configuration differs from requested run")
            if prepared.metadata["engine"] != self.provenance(self.active_engine):
                raise ValueError("Prepared run requires its original engine build")
            for name, digest in prepared.metadata["input_hashes"].items():
                if (
                    hashlib.sha256(
                        (directory / "native" / name).read_bytes()
                    ).hexdigest()
                    != digest
                ):
                    raise ValueError(f"Prepared input changed: {name}")
            writer = ArchiveWriter(
                directory, self.config, prepared.terrain, resume=True
            )
            restart_time = -1
            extra = []
        else:
            writer = self.prepare(directory)
            self.active_engine = directory / "engine/erf_exec"
            restart_time = -1
            extra = []
        self.converted = set()
        if resume:
            for path in (directory / "native").iterdir():
                if re.fullmatch(r"(surface|volume)\d+", path.name):
                    # Read just the AMReX header time; plotfiles after restart are replaced by ERF.
                    try:
                        lines = (path / "Header").read_text().splitlines()
                        t = float(lines[int(lines[1]) + 3])
                    except (OSError, IndexError, ValueError):
                        path.rename(
                            path.with_name(
                                "incomplete_" + str(time.time_ns()) + "_" + path.name
                            )
                        )
                        continue
                    if t <= restart_time:
                        self.converted.add(path.name)
                    else:
                        # Retain the previous branch outside the active import namespace.
                        path.rename(
                            path.with_name(
                                "superseded_" + str(time.time_ns()) + "_" + path.name
                            )
                        )
        writer.finish("running")
        command = [str(self.active_engine), "inputs", *extra]
        if self.config.ranks > 1:
            command = ["mpiexec", "-n", str(self.config.ranks), *command]
        if Path("/usr/bin/time").exists():
            command = ["/usr/bin/time", "-v", "-o", "resources.txt", *command]
        messages = queue.Queue()
        start = time.monotonic()
        process = None
        cancelled = False
        peak_rss = 0
        last_sample = 0
        converter = ThreadPoolExecutor(max_workers=1, thread_name_prefix="erf-archive")
        conversion = None
        try:
            process = subprocess.Popen(
                command,
                cwd=directory / "native",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )

            def reader():
                for line in process.stdout:
                    messages.put(line)
                messages.put(None)

            thread = threading.Thread(target=reader, daemon=True)
            thread.start()
            with (directory / "native/engine.log").open("a") as log:
                done = False
                stopping = None
                pending_output = False
                while not done:
                    if time.monotonic() - last_sample >= 1:
                        peak_rss = max(peak_rss, process_tree_rss(process.pid))
                        last_sample = time.monotonic()
                    if cancel and cancel() and not cancelled:
                        cancelled = True
                        stopping = time.monotonic()
                        if process.poll() is None:
                            os.killpg(process.pid, signal.SIGINT)
                    if (
                        stopping is not None
                        and time.monotonic() - stopping > 10
                        and process.poll() is None
                    ):
                        os.killpg(process.pid, signal.SIGKILL)
                    try:
                        line = messages.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if line is None:
                        done = True
                        continue
                    log.write(line)
                    log.flush()
                    if "Writing " in line and "plotfile " in line:
                        pending_output = True
                    if (
                        pending_output
                        and "starts ..." in line
                        and (conversion is None or conversion.done())
                    ):
                        if conversion is not None:
                            conversion.result()
                        conversion = converter.submit(self._ingest, writer)
                        pending_output = False
                    match = re.search(
                        r"Coarse STEP \d+ ends\. TIME = ([\d.eE+-]+)", line
                    )
                    if match and progress:
                        progress(float(match[1]), self.config.hours * 3600)
                process.wait()
            if conversion is not None:
                conversion.result()
            self._ingest(writer)
            if process.returncode and not cancelled:
                raise RuntimeError(
                    f"ERF exited with code {process.returncode}; see {directory/'native/engine.log'}"
                )
            if (
                not cancelled
                and writer.metadata["completed_seconds"]
                < self.config.hours * 3600 - 1e-5
            ):
                raise RuntimeError("ERF stopped before the requested duration")
            writer.finish(
                "cancelled" if cancelled else "complete",
                wall_seconds=time.monotonic() - start,
                peak_sampled_rss_bytes=peak_rss,
                disk_bytes=sum(
                    p.stat().st_size for p in directory.rglob("*") if p.is_file()
                ),
            )
        except BaseException as exc:
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            try:
                if conversion is not None:
                    # The worker owns NetCDF writes; never import concurrently.
                    conversion.result()
                self._ingest(writer)
            except Exception as conversion_error:
                writer.metadata["conversion_error"] = str(conversion_error)
            writer.finish(
                "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                error=str(exc),
                wall_seconds=time.monotonic() - start,
                peak_sampled_rss_bytes=peak_rss,
                disk_bytes=sum(
                    p.stat().st_size for p in directory.rglob("*") if p.is_file()
                ),
            )
            raise
        finally:
            converter.shutdown(wait=True)
            if process is not None and process.stdout is not None:
                process.stdout.close()
        return directory
