"""Pair offline GPU compiler observations and format static resource deltas."""

import gzip
import json
import re
from collections import Counter
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path

_SHAPE = ("batch_size", "max_nodes", "max_path_len")
_DIGESTS = ("input_sha256", "target_sha256")
_NAMES = ("solver", "puzzle", "jax_version")
_OPTIONS = ("solver_options", "compiler_options")
_SETTINGS = {*_SHAPE, *_DIGESTS, *_NAMES, *_OPTIONS, "precision", "xla_flags"}
_THUNKS = (
    "kCommandBuffer",
    "kConditional",
    "kWhile",
    "kCopy",
    "kCustomKernel",
    "kCublasLtMatmul",
)
_COLUMNS = ("temp B", "output B", "temp + output B", "alias B", *_THUNKS)


def _read_thunks(path: Path) -> tuple[Counter[str], str]:
    # A kind may repeat in the description. Nested branches also print out of ID order.
    entry = re.compile(r"(\d+):\s+(k\w+)\s+\[([^\]]+)\].*")
    counts: Counter[str] = Counter()
    numbers = []
    links = set()
    edges = ""
    digest = sha256()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            digest.update(raw)
            line = raw.decode("utf-8").strip()
            if not line or re.fullmatch(
                r"(?:condition|body|true_branch|false_branch|branch_\d+):", line
            ):
                continue
            match = entry.fullmatch(line)
            if not match:
                raise ValueError(f"{path}:{line_number} unrecognized final thunk entry")
            number, kind, edges = match.groups()
            numbers.append(int(number))
            counts[kind] += 1
            links.update(int(n) for n in re.findall(r"(?:prev|next)=(\d+)", edges))
    if (
        "sink" not in edges
        or sorted(numbers) != list(range(1, len(numbers) + 1))
        or links.difference(numbers)
    ):
        raise ValueError(f"{path} has an incomplete thunk sequence or duplicate IDs")
    return counts, digest.hexdigest()


def snapshot(case: str, settings: dict, memory, thunk_file: Path) -> str:
    """Return one JSON line using compiled.memory_analysis() and its final thunk dump."""
    if memory is None:
        raise ValueError(f"{case} has no compiler memory analysis")
    counts, digest = _read_thunks(thunk_file)
    metrics = {
        "temp B": memory.temp_size_in_bytes,
        "output B": memory.output_size_in_bytes,
        "alias B": memory.alias_size_in_bytes,
        **{kind: counts[kind] for kind in _THUNKS},
    }
    record = {"case": case, "settings": settings, "metrics": metrics, "thunk_sha256": digest}
    return json.dumps(record, sort_keys=True, allow_nan=False)


def _settings(values: dict, context: str) -> dict[str, str]:
    missing = _SETTINGS.difference(values)
    if missing:
        raise ValueError(f"{context} lacks settings {sorted(missing)}")
    for key in _NAMES:
        if not isinstance(values[key], str) or not values[key].strip():
            raise ValueError(f"{context} has invalid {key}")
    for key in _OPTIONS:
        if not isinstance(values[key], dict):
            raise ValueError(f"{context} needs a {key} mapping")
    for key in _SHAPE:
        if type(values[key]) is not int or values[key] <= 0:
            raise ValueError(f"{context} has invalid {key}")
    for key in _DIGESTS:
        if not isinstance(values[key], str) or not re.fullmatch(r"[0-9a-fA-F]{64}", values[key]):
            raise ValueError(f"{context} needs a full {key} digest")
    # Compare every supplied option, including nested flags and distinctions such as true vs 1.
    return {k: json.dumps(v, sort_keys=True, allow_nan=False) for k, v in values.items()}


def _index(lines: Iterable[str], arm: str) -> dict:
    cases = {}
    for number, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
            case, settings, metrics = record["case"], record["settings"], record["metrics"]
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{arm} line {number} is not a snapshot") from error
        if not isinstance(case, str) or not case.strip() or re.search(r"[|\n\r`]", case):
            raise ValueError(f"{arm} line {number} needs a single Markdown table cell as its name")
        if case in cases:
            raise ValueError(f"{arm} has duplicate case {case}")
        if not isinstance(settings, dict) or not isinstance(metrics, dict):
            raise ValueError(f"{arm} {case} needs settings and metrics objects")
        for key in ("temp B", "output B", "alias B", *_THUNKS):
            if type(metrics.get(key)) is not int or metrics[key] < 0:
                raise ValueError(f"{arm} {case} has invalid {key}")
        metrics["temp + output B"] = metrics["temp B"] + metrics["output B"]
        cases[case] = _settings(settings, f"{arm} {case}"), metrics
    if not cases:
        raise ValueError(f"{arm} is empty")
    return cases


def _cell(before: int, after: int) -> str:
    if before == after:
        return str(before)
    return f"{before} → {after} ({after - before:+})"


def comparison_table(baseline: Iterable[str], candidate: Iterable[str]) -> str:
    """Join two JSONL streams by case, requiring identical settings in each pair."""
    left = _index(baseline, "baseline")
    right = _index(candidate, "candidate")
    if left.keys() != right.keys():
        raise ValueError(
            f"Baseline only {sorted(left.keys() - right.keys())}, "
            f"candidate only {sorted(right.keys() - left.keys())}"
        )
    lines = [
        "Offline GPU compilation · baseline → candidate (Δ) · latency and peak VRAM unmeasured",
        "",
        "| Case | " + " | ".join(_COLUMNS) + " |",
        "|---|" + "---:|" * len(_COLUMNS),
    ]
    for case in sorted(left):
        base_settings, before = left[case]
        new_settings, after = right[case]
        changed = [
            key
            for key in base_settings.keys() | new_settings.keys()
            if base_settings.get(key) != new_settings.get(key)
        ]
        if changed:
            raise ValueError(f"{case} has different settings {sorted(changed)}")
        cells = [_cell(before[key], after[key]) for key in _COLUMNS]
        lines.append("| " + " | ".join([f"`{case}`", *cells]) + " |")
    return "\n".join(lines)
