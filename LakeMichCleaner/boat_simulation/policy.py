"""Load and run the small feed-forward policy exported for the ESP32."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float32]
_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def _numbers(source: str) -> list[float]:
    return [float(value) for value in _NUMBER.findall(source)]


def _matrix(source: str, name: str, rows: int, columns: int) -> FloatArray:
    declaration = re.search(
        rf"\bconst\s+float\s+{name}\s*\[\s*{rows}\s*\]"
        rf"\s*\[\s*{columns}\s*\]\s*=\s*\{{(.*?)\}}\s*;",
        source,
        re.DOTALL,
    )
    if declaration is None:
        raise ValueError(f"Could not find {name}[{rows}][{columns}] in policy header.")

    row_text = re.findall(r"\{([^{}]*)\}", declaration.group(1))
    parsed_rows = [_numbers(row) for row in row_text]
    if len(parsed_rows) != rows or any(len(row) != columns for row in parsed_rows):
        raise ValueError(
            f"{name} has an unexpected shape; expected {rows} rows by {columns} columns."
        )
    return np.asarray(parsed_rows, dtype=np.float32)


def _vector(source: str, name: str, length: int) -> FloatArray:
    declaration = re.search(
        rf"\bconst\s+float\s+{name}\s*\[\s*{length}\s*\]\s*=\s*\{{([^}}]*)\}}\s*;",
        source,
        re.DOTALL,
    )
    if declaration is None:
        raise ValueError(f"Could not find {name}[{length}] in policy header.")

    values = _numbers(declaration.group(1))
    if len(values) != length:
        raise ValueError(f"{name} has {len(values)} values; expected {length}.")
    return np.asarray(values, dtype=np.float32)


class BoatPolicy:
    """The exported 10→32→32→2 MLP, with the firmware's tanh/clipping."""

    def __init__(
        self,
        w0: FloatArray,
        b0: FloatArray,
        w1: FloatArray,
        b1: FloatArray,
        w2: FloatArray,
        b2: FloatArray,
    ) -> None:
        self.w0, self.b0 = w0, b0
        self.w1, self.b1 = w1, b1
        self.w2, self.b2 = w2, b2

    @classmethod
    def from_header(cls, path: Path) -> BoatPolicy:
        source = path.read_text(encoding="utf-8")
        return cls(
            _matrix(source, "W0", 32, 10),
            _vector(source, "BOAT_BIAS0", 32),
            _matrix(source, "W1", 32, 32),
            _vector(source, "BOAT_BIAS1", 32),
            _matrix(source, "W2", 2, 32),
            _vector(source, "BOAT_BIAS2", 2),
        )

    def predict(self, observation: FloatArray) -> FloatArray:
        if observation.shape != (10,):
            raise ValueError(f"Expected a 10-value observation, got {observation.shape}.")
        h0 = np.tanh(self.w0 @ observation + self.b0)
        h1 = np.tanh(self.w1 @ h0 + self.b1)
        return np.clip(self.w2 @ h1 + self.b2, 0.0, 1.0).astype(np.float32)


def default_weights_path() -> Path:
    """Find the firmware header in this workspace's usual folder layout."""
    project_root = Path(__file__).resolve().parents[2]
    candidates = (
        project_root / "NRIR_Arduino" / "eeg_ble_NRIR_dart_Conn" / "policy_weights.h",
        Path(__file__).resolve().parents[1] / "policy_weights.h",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    expected = candidates[0]
    raise FileNotFoundError(
        "Policy weights were not found. Expected the firmware header at "
        f"{expected}; pass --weights PATH to use another export."
    )
