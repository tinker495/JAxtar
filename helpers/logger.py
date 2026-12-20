import importlib
import math
import os
import shutil
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from datetime import datetime
from types import ModuleType
from typing import Any, Optional

import imageio.v2 as imageio
import numpy as np

from helpers.util import convert_to_serializable_dict, runtime_provenance


def _format_markdown_cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isnan(fval):
            return "-"
        if math.isinf(fval):
            return "inf" if fval > 0 else "-inf"
        return f"{fval:.4g}"
    text = str(value).replace("\n", " ").replace("|", r"\|")
    return text


def _format_markdown_table(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Format tabular data as a GitHub-flavored Markdown table using stdlib only."""
    header = "| " + " | ".join(_format_markdown_cell(col) for col in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(_format_markdown_cell(cell) for cell in row) + " |" for row in rows]
    return "\n".join([header, separator, *body])


def _normalize_wandb_table_rows(
    columns: Sequence[str], rows: Sequence[Sequence[Any]]
) -> list[list[Any]]:
    """Normalize rows for ``wandb.Table`` so every column has a homogeneous value type."""
    num_cols = len(columns)
    raw_rows = [list(row) for row in rows]
    stringify_col = [False] * num_cols

    for col_idx in range(num_cols):
        saw_str = False
        saw_num = False
        for row in raw_rows:
            if col_idx >= len(row):
                continue
            val = row[col_idx]
            if val is None or isinstance(val, bool):
                continue
            if isinstance(val, (float, np.floating)):
                if math.isinf(float(val)):
                    stringify_col[col_idx] = True
                    break
                if not math.isnan(float(val)):
                    saw_num = True
            elif isinstance(val, (int, np.integer)):
                saw_num = True
            elif isinstance(val, str):
                saw_str = True
        if saw_str and saw_num:
            stringify_col[col_idx] = True

    normalized: list[list[Any]] = []
    for row in raw_rows:
        out_row: list[Any] = []
        for col_idx in range(num_cols):
            val = row[col_idx] if col_idx < len(row) else None
            if val is None:
                out_row.append(None)
                continue
            if isinstance(val, bool):
                out_row.append(str(val) if stringify_col[col_idx] else val)
                continue
            if isinstance(val, (float, np.floating)):
                fval = float(val)
                if math.isnan(fval):
                    out_row.append(None)
                elif math.isinf(fval):
                    out_row.append("inf" if fval > 0 else "-inf")
                elif stringify_col[col_idx]:
                    out_row.append(f"{fval:g}")
                else:
                    out_row.append(fval)
                continue
            if isinstance(val, (int, np.integer)):
                ival = int(val)
                out_row.append(str(ival) if stringify_col[col_idx] else ival)
                continue
            out_row.append(str(val))
        normalized.append(out_row)
    return normalized


class BaseLogger(ABC):
    def __init__(self, log_dir_base: str, config: dict, run_name: str | None = None):
        self.config = config
        self.log_dir = self._create_log_dir(log_dir_base, run_name=run_name)
        print(f"Log directory: {self.log_dir}")

    def _create_log_dir(self, log_dir_base: str, run_name: str | None = None) -> str:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        prefix = f"{log_dir_base}_{run_name}" if run_name is not None else log_dir_base
        base_dir = os.path.join("runs", f"{prefix}_{timestamp}")
        for attempt in range(1000):
            candidate = base_dir if attempt == 0 else f"{base_dir}_{attempt}"
            try:
                os.makedirs(candidate, exist_ok=False)
                return candidate
            except FileExistsError:
                continue
        raise RuntimeError(f"Could not create unique log directory for prefix {base_dir!r}")

    def _log_hyperparameters(self):
        config_str = "\n".join([f"{key}: {value}" for key, value in self.config.items()])
        with open(os.path.join(self.log_dir, "config.txt"), "w") as f:
            f.write(config_str)

    def _get_git_commit_hash(self) -> str:
        return str(runtime_provenance()["git"]["jaxtar"]["revision"])

    def _save_image_local(self, tag: str, image: np.ndarray, step: int):
        safe_tag = tag.replace("/", "_").replace(" ", "_")
        filename = f"{safe_tag}_step{step}.png"
        filepath = os.path.join(self.log_dir, filename)

        if image.dtype in [np.float32, np.float64]:
            img_to_save = np.clip(image * 255, 0, 255).astype(np.uint8)
        else:
            img_to_save = image
        imageio.imwrite(filepath, img_to_save)

    def _save_artifact_local(
        self,
        artifact_path: str,
        artifact_name: str | None = None,
        artifact_type: str = "model",
    ) -> Optional[str]:
        if not os.path.exists(artifact_path):
            print(f"Warning: Artifact path {artifact_path} does not exist")
            return None

        if artifact_name is None:
            artifact_name = os.path.basename(artifact_path)

        artifacts_dir = os.path.join(self.log_dir, "artifacts", artifact_type)
        os.makedirs(artifacts_dir, exist_ok=True)

        dest_path = os.path.join(artifacts_dir, artifact_name)
        if os.path.isdir(artifact_path):
            shutil.copytree(artifact_path, dest_path, dirs_exist_ok=True)
        else:
            shutil.copy2(artifact_path, dest_path)

        print(f"Artifact saved to: {dest_path}")
        return dest_path

    def log_scalars(self, scalars: Mapping[str, float], step: int) -> None:
        """Log a batch of finite scalars at ``step``."""
        for tag, value in scalars.items():
            fval = float(value)
            if math.isfinite(fval):
                self.log_scalar(tag, fval, step)

    def log_table(
        self,
        tag: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[Any]],
        step: int,
    ) -> None:
        """Log structured tabular data at ``step`` (default no-op for custom subclasses)."""
        del tag, columns, rows, step

    @abstractmethod
    def _log_git_info(self):
        pass

    @abstractmethod
    def log_scalar(self, tag: str, value: float, step: int):
        pass

    @abstractmethod
    def log_histogram(self, tag: str, values: np.ndarray, step: int):
        pass

    @abstractmethod
    def log_image(self, tag: str, image, step: int, dataformats="HWC"):
        pass

    @abstractmethod
    def log_figure(self, tag: str, figure, step: int):
        pass

    @abstractmethod
    def log_artifact(
        self,
        artifact_path: str,
        artifact_name: str | None = None,
        artifact_type: str = "model",
    ):
        pass

    @abstractmethod
    def close(self):
        pass


class TensorboardLogger(BaseLogger):
    def __init__(self, log_dir_base: str, config: dict, run_name: str | None = None):
        super().__init__(log_dir_base, config, run_name=run_name)
        tensorboardX = importlib.import_module("tensorboardX")
        self.writer = tensorboardX.SummaryWriter(self.log_dir)
        print(f"Tensorboard log directory: {self.log_dir}")
        self._log_hyperparameters()
        self._log_git_info()

    def _log_hyperparameters(self):
        super()._log_hyperparameters()
        config_str = "\n".join([f"{key}: {value}" for key, value in self.config.items()])
        self.writer.add_text("Configuration", config_str)

    def _log_git_info(self):
        self.writer.add_text("Git Commit", self._get_git_commit_hash())

    def log_scalar(self, tag: str, value: float, step: int):
        self.writer.add_scalar(tag, value, step)

    def log_histogram(self, tag: str, values: np.ndarray, step: int):
        self.writer.add_histogram(tag, values, step)

    def log_image(self, tag: str, image, step: int, dataformats="HWC"):
        image = np.asarray(image)
        self.writer.add_image(tag, image, step, dataformats=dataformats)
        self._save_image_local(tag, image, step)

    def log_figure(self, tag: str, figure, step: int):
        # Pass close=False so callers retain lifecycle ownership of the figure.
        self.writer.add_figure(tag, figure, step, close=False)

    def log_table(
        self,
        tag: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[Any]],
        step: int,
    ) -> None:
        if not columns:
            return
        self.writer.add_text(tag, _format_markdown_table(columns, rows), step)

    def log_artifact(
        self,
        artifact_path: str,
        artifact_name: str | None = None,
        artifact_type: str = "model",
    ):
        dest_path = self._save_artifact_local(artifact_path, artifact_name, artifact_type)
        if dest_path:
            artifact_name = artifact_name or os.path.basename(artifact_path)
            artifact_info = f"Artifact: {artifact_name}\nType: {artifact_type}\nPath: {dest_path}"
            self.writer.add_text(f"Artifacts/{artifact_type}/{artifact_name}", artifact_info)

    def close(self):
        self.writer.close()


class AimLogger(BaseLogger):
    def __init__(self, log_dir_base: str, config: dict, run_name: str | None = None):
        super().__init__(log_dir_base, config, run_name=run_name)
        self.aim_run = None
        self._aim: ModuleType
        try:
            self._aim = importlib.import_module("aim")
            self.aim_run = self._aim.Run(experiment=log_dir_base)
            if run_name is not None:
                self.aim_run.name = run_name
            print(f"Aim logging enabled. Repo: {self.aim_run.repo.path}")
            print(f"Aim run hash: {self.aim_run.hash}")
        except (ImportError, ConnectionError, ValueError, RuntimeError) as e:
            print(f"Could not initialize Aim, disabling Aim logging. Error: {e}")
            self.aim_run = None
        self._log_hyperparameters()
        self._log_git_info()

    def _log_hyperparameters(self):
        super()._log_hyperparameters()
        if self.aim_run:
            hparams = convert_to_serializable_dict(self.config)
            self.aim_run["hparams"] = hparams

    def _log_git_info(self):
        if self.aim_run:
            self.aim_run["git_commit"] = self._get_git_commit_hash()

    def log_scalar(self, tag: str, value: float, step: int):
        if self.aim_run:
            self.aim_run.track(float(value), name=tag, step=step)

    def log_histogram(self, tag: str, values: np.ndarray, step: int):
        if self.aim_run:
            try:
                self.aim_run.track(self._aim.Distribution(values), name=tag, step=step)
            except ValueError as e:
                print(
                    f"Warning: Could not log histogram '{tag}' to Aim at step {step}. "
                    f"This is likely due to all values in the histogram being the same. Error: {e}"
                )

    def log_image(self, tag: str, image, step: int, dataformats="HWC"):
        image = np.asarray(image)
        if self.aim_run:
            if dataformats == "HWC":
                aim_image = image
            else:  # CHW
                aim_image = np.transpose(image, (1, 2, 0))
            self.aim_run.track(self._aim.Image(aim_image), name=tag, step=step)

        self._save_image_local(tag, image, step)

    def log_figure(self, tag: str, figure, step: int):
        if self.aim_run:
            figure.canvas.draw()
            buf = figure.canvas.buffer_rgba()
            width, height = figure.canvas.get_width_height()
            image_from_plot = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 4))[
                ..., :3
            ]
            self.aim_run.track(self._aim.Image(image_from_plot), name=tag, step=step)

    def log_table(
        self,
        tag: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[Any]],
        step: int,
    ) -> None:
        if self.aim_run and columns:
            self.aim_run.track(
                self._aim.Text(_format_markdown_table(columns, rows)),
                name=tag,
                step=step,
            )

    def log_artifact(
        self,
        artifact_path: str,
        artifact_name: str | None = None,
        artifact_type: str = "model",
    ):
        dest_path = self._save_artifact_local(artifact_path, artifact_name, artifact_type)

        if self.aim_run and dest_path:
            artifact_name = artifact_name or os.path.basename(artifact_path)
            artifact_info = {
                "name": artifact_name,
                "type": artifact_type,
                "path": dest_path,
                "original_path": artifact_path,
                "size": (os.path.getsize(dest_path) if os.path.isfile(dest_path) else "directory"),
            }
            self.aim_run.set(("artifacts", artifact_type, artifact_name), artifact_info)

    def close(self):
        if self.aim_run:
            self.aim_run.close()


class WandbLogger(BaseLogger):
    def __init__(self, log_dir_base: str, config: dict, run_name: str | None = None):
        super().__init__(log_dir_base, config, run_name=run_name)
        self.wandb_run = None
        self._wandb: ModuleType
        # Coalesce multiple log calls targeting the same step into one wandb.log commit.
        self._pending_step: int | None = None
        self._pending_payload: dict[str, Any] = {}
        self._last_committed_step: int | None = None
        try:
            self._wandb = importlib.import_module("wandb")
            init_kwargs: dict[str, Any] = {
                "project": log_dir_base,
                "config": convert_to_serializable_dict(config),
                "dir": self.log_dir,
                "reinit": "finish_previous",
            }
            if run_name is not None:
                init_kwargs["name"] = run_name

            self.wandb_run = self._wandb.init(**init_kwargs)
            run_suffix = f", Run: {run_name}" if run_name is not None else ""
            print(f"Wandb logging enabled. Project: {log_dir_base}{run_suffix}")
            print(f"Wandb run URL: {self.wandb_run.url}")
        except (ImportError, ConnectionError, ValueError, RuntimeError) as e:
            print(f"Could not initialize Wandb, disabling Wandb logging. Error: {e}")
            self.wandb_run = None
        self._log_hyperparameters()
        self._log_git_info()

    def _flush_pending(self) -> None:
        if self.wandb_run and self._pending_payload and self._pending_step is not None:
            self._wandb.log(self._pending_payload, step=self._pending_step)
            self._last_committed_step = self._pending_step
        self._pending_payload = {}
        self._pending_step = None

    def _enqueue(self, payload: Mapping[str, Any], step: int) -> None:
        if not self.wandb_run or not payload:
            return
        if self._pending_step is not None and step < self._pending_step:
            raise ValueError(
                f"WandbLogger received non-monotonic step {step} after pending step "
                f"{self._pending_step}."
            )
        if self._last_committed_step is not None and step <= self._last_committed_step:
            raise ValueError(
                f"WandbLogger received non-monotonic step {step} after committed step "
                f"{self._last_committed_step}."
            )
        if self._pending_step is not None and self._pending_step != step:
            self._flush_pending()
        self._pending_step = step
        self._pending_payload.update(payload)

    def _log_hyperparameters(self):
        super()._log_hyperparameters()
        if self.wandb_run:
            self._wandb.config.update(
                convert_to_serializable_dict(self.config), allow_val_change=True
            )

    def _log_git_info(self):
        if self.wandb_run:
            self._wandb.config.update(
                {"git_commit": self._get_git_commit_hash()}, allow_val_change=True
            )

    def log_scalar(self, tag: str, value: float, step: int):
        fval = float(value)
        if math.isfinite(fval):
            self._enqueue({tag: fval}, step)

    def log_scalars(self, scalars: Mapping[str, float], step: int) -> None:
        if not self.wandb_run:
            return
        finite_payload = {
            tag: float(value) for tag, value in scalars.items() if math.isfinite(float(value))
        }
        if finite_payload:
            self._enqueue(finite_payload, step)

    def log_histogram(self, tag: str, values: np.ndarray, step: int):
        if self.wandb_run:
            try:
                histogram = self._wandb.Histogram(values)
            except ValueError as e:
                print(
                    f"Warning: Could not log histogram '{tag}' to Wandb at step {step}. "
                    f"This is likely due to all values in the histogram being the same. Error: {e}"
                )
                return
            self._enqueue({tag: histogram}, step)

    def log_image(self, tag: str, image, step: int, dataformats="HWC"):
        image = np.asarray(image)
        if self.wandb_run:
            if dataformats == "CHW":
                image = np.transpose(image, (1, 2, 0))
            self._enqueue({tag: self._wandb.Image(image)}, step)

        self._save_image_local(tag, image, step)

    def log_figure(self, tag: str, figure, step: int):
        if self.wandb_run:
            self._enqueue({tag: self._wandb.Image(figure)}, step)

    def log_table(
        self,
        tag: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[Any]],
        step: int,
    ) -> None:
        if not self.wandb_run or not columns:
            return
        norm_rows = _normalize_wandb_table_rows(columns, rows)
        self._enqueue({tag: self._wandb.Table(columns=list(columns), data=norm_rows)}, step)

    def log_artifact(
        self,
        artifact_path: str,
        artifact_name: str | None = None,
        artifact_type: str = "model",
        aliases: list[str] | None = None,
    ):
        """Log artifact to Wandb using native artifact support."""
        if not self.wandb_run:
            print("Warning: Wandb run not initialized, cannot log artifact")
            return

        if not os.path.exists(artifact_path):
            print(f"Warning: Artifact path {artifact_path} does not exist")
            return

        if artifact_name is None:
            artifact_name = os.path.basename(artifact_path)

        if aliases is None:
            aliases = ["latest"]

        try:
            artifact = self._wandb.Artifact(
                name=artifact_name,
                type=artifact_type,
                description=f"Artifact: {artifact_name} of type {artifact_type}",
            )
            if os.path.isdir(artifact_path):
                artifact.add_dir(artifact_path)
            else:
                artifact.add_file(artifact_path)

            self.wandb_run.log_artifact(artifact, aliases=aliases)
            print(
                f"Artifact '{artifact_name}' logged to Wandb successfully with aliases: {aliases}"
            )
        except (AttributeError, ValueError, RuntimeError, ConnectionError) as e:
            print(f"Error logging artifact to Wandb: {e}")
            self._save_artifact_local(artifact_path, artifact_name, artifact_type)

    def close(self):
        self._flush_pending()
        if self.wandb_run:
            self._wandb.finish()


class NoOpLogger(BaseLogger):
    def __init__(self, log_dir_base: str, config: dict, run_name: str | None = None):
        # Keep the BaseLogger contract (log_dir) so checkpoint saving still works.
        super().__init__(log_dir_base, config, run_name=run_name)
        print("Logging is disabled.")

    def _log_hyperparameters(self):
        pass

    def _log_git_info(self):
        pass

    def log_scalar(self, tag: str, value: float, step: int):
        pass

    def log_scalars(self, scalars: Mapping[str, float], step: int) -> None:
        pass

    def log_histogram(self, tag: str, values: np.ndarray, step: int):
        pass

    def log_image(self, tag: str, image, step: int, dataformats="HWC"):
        pass

    def log_figure(self, tag: str, figure, step: int):
        pass

    def log_table(
        self,
        tag: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[Any]],
        step: int,
    ) -> None:
        pass

    def log_artifact(
        self,
        artifact_path: str,
        artifact_name: str | None = None,
        artifact_type: str = "model",
    ):
        pass

    def close(self):
        pass


def create_logger(
    logger_type: str,
    log_dir_base: str,
    config: dict,
    *,
    run_name: str | None = None,
) -> BaseLogger:
    if logger_type == "aim":
        return AimLogger(log_dir_base, config, run_name=run_name)
    elif logger_type == "tensorboard":
        return TensorboardLogger(log_dir_base, config, run_name=run_name)
    elif logger_type == "wandb":
        return WandbLogger(log_dir_base, config, run_name=run_name)
    elif logger_type == "none":
        return NoOpLogger(log_dir_base, config, run_name=run_name)
    else:
        raise ValueError(f"Unknown logger type: {logger_type}")
