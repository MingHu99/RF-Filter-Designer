"""Touchstone (.s2p) serialization and parsing built on scikit-rf.

Kept outside app.core so the mathematical core remains strictly zero-IO.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from app.core.response import SimulationResult

if TYPE_CHECKING:
    import skrf as rf


def _get_skrf() -> Any:
    import skrf as rf_mod

    return rf_mod


@dataclass(frozen=True)
class ParsedTouchstoneS2P:
    """Parsed 2-port Touchstone S-parameter sweep (renormalized to 50 ohm when needed)."""

    freq_mhz: np.ndarray
    s11: np.ndarray
    s21: np.ndarray
    s12: np.ndarray
    s22: np.ndarray
    z0_ohm: float = 50.0
    warnings: tuple[str, ...] = ()


def simulation_to_network(sim: SimulationResult, name: str = "filter") -> rf.Network:
    """Convert a SimulationResult into a 2-port scikit-rf Network (preserving S12 and S21)."""
    n_f = len(sim.freq_mhz)
    s_mat = np.zeros((n_f, 2, 2), dtype=np.complex128)
    s_mat[:, 0, 0] = sim.s11
    s_mat[:, 1, 0] = sim.s21
    s_mat[:, 0, 1] = sim.s12
    s_mat[:, 1, 1] = sim.s22
    rf = _get_skrf()
    freq = rf.Frequency.from_f(sim.freq_mhz, unit="MHz")
    return rf.Network(frequency=freq, s=s_mat, name=name, z0=50.0)


def export_touchstone_s2p_string(
    sim: SimulationResult,
    name: str = "filter",
    fmt: str = "ri",
) -> str:
    """Serialize a SimulationResult into standard Touchstone .s2p text."""
    ntw = simulation_to_network(sim, name=name)
    text = ntw.write_touchstone(return_string=True, form=fmt, r_ref=50.0)
    assert isinstance(text, str)
    return text


def export_raw_s2p_string(
    freq_mhz: np.ndarray,
    s11: np.ndarray,
    s21: np.ndarray,
    s22: np.ndarray,
    s12: np.ndarray | None = None,
    name: str = "measured",
    fmt: str = "ri",
    z0_ohm: float = 50.0,
) -> str:
    """Serialize arbitrary complex 2-port S-parameters into standard Touchstone .s2p text."""
    f = np.asarray(freq_mhz, dtype=np.float64)
    n_f = len(f)
    s_mat = np.zeros((n_f, 2, 2), dtype=np.complex128)
    s_mat[:, 0, 0] = s11
    s_mat[:, 1, 0] = s21
    s_mat[:, 0, 1] = s21 if s12 is None else s12
    s_mat[:, 1, 1] = s22
    rf = _get_skrf()
    freq = rf.Frequency.from_f(f, unit="MHz")
    ntw = rf.Network(frequency=freq, s=s_mat, name=name, z0=z0_ohm)
    text = ntw.write_touchstone(return_string=True, form=fmt, r_ref=z0_ohm)
    assert isinstance(text, str)
    return text


def export_touchstone_s3p_string(
    freq_mhz: np.ndarray,
    s11: np.ndarray,
    s21: np.ndarray,
    s31: np.ndarray,
    s22: np.ndarray,
    s33: np.ndarray,
    s32: np.ndarray,
    *,
    name: str = "diplexer",
    fmt: str = "ri",
) -> str:
    """Serialize a reciprocal 3-port diplexer S-parameter sweep into standard Touchstone .s3p text."""
    f = np.asarray(freq_mhz, dtype=np.float64)
    if f.ndim != 1 or f.size < 2 or not np.all(np.isfinite(f)) or np.any(f <= 0.0):
        raise ValueError("freq_mhz must be a finite, strictly positive 1D array with >= 2 points.")
    if not np.all(np.diff(f) > 0.0):
        raise ValueError("freq_mhz must be strictly increasing for Touchstone .s3p export.")
    n_f = f.size
    s_mat = np.zeros((n_f, 3, 3), dtype=np.complex128)
    s_mat[:, 0, 0] = np.asarray(s11, dtype=np.complex128)
    s_mat[:, 1, 0] = s_mat[:, 0, 1] = np.asarray(s21, dtype=np.complex128)
    s_mat[:, 2, 0] = s_mat[:, 0, 2] = np.asarray(s31, dtype=np.complex128)
    s_mat[:, 1, 1] = np.asarray(s22, dtype=np.complex128)
    s_mat[:, 2, 2] = np.asarray(s33, dtype=np.complex128)
    s_mat[:, 2, 1] = s_mat[:, 1, 2] = np.asarray(s32, dtype=np.complex128)
    if not np.all(np.isfinite(s_mat)):
        raise ValueError("3-port S-parameter array contains non-finite values.")
    rf = _get_skrf()
    freq = rf.Frequency.from_f(f, unit="MHz")
    ntw = rf.Network(frequency=freq, s=s_mat, name=name, z0=50.0)
    text = ntw.write_touchstone(return_string=True, form=fmt, r_ref=50.0)
    assert isinstance(text, str)
    return text


def parse_touchstone_s2p_string(
    s2p_text: str,
    filename: str = "measured.s2p",
    *,
    target_z0_ohm: float | None = None,
) -> ParsedTouchstoneS2P:
    """Parse standard Touchstone .s2p text into 1D MHz frequency and complex S arrays."""
    cleaned = (s2p_text or "").lstrip("\ufeff")
    if not cleaned.strip():
        raise ValueError("Touchstone .s2p content is empty.")
    buf = io.StringIO(cleaned)
    buf.name = filename if filename.lower().endswith(".s2p") else f"{filename}.s2p"
    try:
        rf = _get_skrf()
        ntw = rf.Network(file=buf)
    except Exception as exc:
        raise ValueError(f"Failed to parse Touchstone .s2p data: {exc}") from exc

    if ntw.number_of_ports != 2:
        raise ValueError(f"Expected a 2-port .s2p network, got {ntw.number_of_ports} ports.")

    parse_warnings: list[str] = []
    raw_z0 = np.asarray(getattr(ntw, "z0", 50.0))
    z0_val = float(np.real(raw_z0.flat[0])) if raw_z0.size > 0 else 50.0
    if not math.isfinite(z0_val) or z0_val <= 0.0:
        z0_val = 50.0
    if target_z0_ohm is not None:
        tgt = float(target_z0_ohm)
        if not math.isfinite(tgt) or tgt <= 0.0:
            raise ValueError(f"target_z0_ohm must be positive and finite (got {target_z0_ohm}).")
        if abs(z0_val - tgt) > 1e-3:
            ntw = ntw.copy()
            ntw.renormalize(tgt)
            parse_warnings.append(f"Touchstone 参考阻抗为 {z0_val:g} Ω，已自动归一化至 {tgt:g} Ω。")
    elif abs(z0_val - 50.0) > 1e-3:
        parse_warnings.append(f"Touchstone 参考阻抗为 {z0_val:g} Ω（非默认 50 Ω，已保留原端口参考阻抗）。")

    freq_mhz = np.asarray(ntw.f, dtype=np.float64) / 1e6
    s = np.asarray(ntw.s, dtype=np.complex128)
    if not np.all(np.isfinite(freq_mhz)) or not np.all(np.isfinite(s)):
        raise ValueError("Parsed Touchstone .s2p contains invalid or non-finite values.")
    if np.any(freq_mhz < 0.0):
        raise ValueError("Touchstone .s2p frequency axis must be strictly positive (> 0 MHz).")

    # Strip exact DC (f == 0) row if present in wideband VNA/EM exports while retaining >= 5 positive points
    dc_mask = freq_mhz == 0.0
    if np.any(dc_mask) and int(np.sum(~dc_mask)) >= 5:
        freq_mhz = freq_mhz[~dc_mask]
        s = s[~dc_mask]
        parse_warnings.append("已自动跳过 Touchstone 文件中的 DC (0 Hz) 频点。")

    if len(freq_mhz) < 5:
        raise ValueError("Parsed Touchstone .s2p contains invalid or non-finite values.")
    if np.any(freq_mhz <= 0.0):
        raise ValueError("Touchstone .s2p frequency axis must be strictly positive (> 0 MHz).")

    # Ensure strictly increasing order if unsorted
    if not np.all(np.diff(freq_mhz) > 0.0):
        order_idx = np.argsort(freq_mhz)
        freq_mhz = freq_mhz[order_idx]
        s = s[order_idx]
        if not np.all(np.diff(freq_mhz) > 0.0):
            raise ValueError("Touchstone .s2p contains duplicate frequency points.")

    return ParsedTouchstoneS2P(
        freq_mhz=freq_mhz,
        s11=s[:, 0, 0].copy(),
        s21=s[:, 1, 0].copy(),
        s12=s[:, 0, 1].copy(),
        s22=s[:, 1, 1].copy(),
        z0_ohm=z0_val,
        warnings=tuple(parse_warnings),
    )
