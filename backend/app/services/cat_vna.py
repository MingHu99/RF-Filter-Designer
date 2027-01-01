"""VNA unified facade (PyVISA SCPI + Virtual Physically-Detuned VNA Simulator) & CAT session manager.

Kept outside app.core so backend/app/core/ remains strictly zero-IO.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from app.core.cat_tuner import (
    CatFrameDiagnosis,
    ScrewDescriptor,
    TuningStrategy,
    build_cat_initial_jacobian,
    build_screw_map,
    diagnose_and_advise_cat_frame,
    update_adapted_slopes,
    update_cat_broyden_jacobian,
)
from app.core.matrix import CouplingMatrix
from app.core.response import simulate_coupling_matrix
from app.services.eviction import prune_terminal_dict
from app.services.touchstone import ParsedTouchstoneS2P, parse_touchstone_s2p_string


@dataclass(frozen=True)
class VnaSweepFrame:
    """Single 2-port S-parameter sweep captured from a VNA (hardware or virtual)."""

    freq_mhz: np.ndarray
    s11: np.ndarray
    s21: np.ndarray
    s22: np.ndarray
    timestamp: float


class VnaInstrument(Protocol):
    """Unified VNA adapter protocol compatible with Keysight/R&S/Copper Mountain/NanoVNA."""

    def capture_sweep(self) -> VnaSweepFrame: ...
    def configure_sweep(self, f_start_mhz: float, f_stop_mhz: float, num_points: int) -> None: ...


def discover_vna_devices() -> list[dict[str, Any]]:
    """Probe connected PyVISA SCPI instruments plus the built-in virtual VNA simulator."""
    devices: list[dict[str, Any]] = [
        {
            "resource": "VIRTUAL::DETUNED_VNA::0",
            "kind": "virtual",
            "model": "RF Filter Designer Virtual Physically-Detuned VNA",
            "available": True,
        }
    ]
    try:
        has_visa = importlib.util.find_spec("pyvisa") is not None
    except (ModuleNotFoundError, ValueError):
        has_visa = False

    if has_visa:
        rm = None
        try:
            import pyvisa  # type: ignore[import-not-found]

            rm = pyvisa.ResourceManager()
            for res in rm.list_resources():
                devices.append(
                    {
                        "resource": str(res),
                        "kind": "pyvisa_scpi",
                        "model": "SCPI VNA Instrument",
                        "available": True,
                    }
                )
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).debug("PyVISA resource scan unavailable: %s", exc)
        finally:
            if rm is not None:
                try:
                    rm.close()
                except Exception:  # noqa: BLE001
                    pass

    # Optional NanoVNA / LiteVNA USB-CDC serial discovery via pyserial
    try:
        has_serial = importlib.util.find_spec("serial.tools.list_ports") is not None
    except (ModuleNotFoundError, ValueError):
        has_serial = False

    if has_serial:
        try:
            from serial.tools import list_ports  # type: ignore[import-not-found]

            for port in list_ports.comports():
                desc = str(getattr(port, "description", "") or "")
                hwid = str(getattr(port, "hwid", "") or "")
                dev = str(getattr(port, "device", "") or "")
                if not dev:
                    continue
                is_nano = any(
                    kw in f"{desc} {hwid}".upper()
                    for kw in ("NANOVNA", "LITEVNA", "CHIBIOS", "0483:5740", "VNA")
                )
                devices.append(
                    {
                        "resource": f"SERIAL::{dev}",
                        "kind": "nanovna_serial",
                        "model": f"NanoVNA / LiteVNA Serial ({desc or dev})"
                        if is_nano
                        else f"Serial VNA Port ({desc or dev})",
                        "available": True,
                    }
                )
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).debug("Serial VNA discovery unavailable: %s", exc)

    return devices


@dataclass(frozen=True)
class VnaDialect:
    """Vendor-specific SCPI command dialect for multi-vendor 2-port VNAs."""

    vendor_id: str
    display_name: str
    idn_keywords: tuple[str, ...]
    init_trace_cmds: tuple[str, ...]
    cmd_start_hz: str
    cmd_stop_hz: str
    cmd_points: str
    cmd_trigger: str
    cmd_freq_query: str
    param_read_cmds: dict[str, tuple[str | None, str]]
    cmd_corr_state_query: str = "SENS1:CORR:STAT?"
    supports_s22: bool = True
    cmd_binary_format: tuple[str, ...] = ("FORM:DATA REAL,64", "FORM:BORD SWAP")


VNA_VENDOR_DIALECTS: dict[str, VnaDialect] = {
    "keysight_pna": VnaDialect(
        vendor_id="keysight_pna",
        display_name="Keysight PNA / PNA-X (N52xx)",
        idn_keywords=("KEYSIGHT", "AGILENT", "HEWLETT-PACKARD", "N52"),
        init_trace_cmds=(
            "INIT1:CONT OFF",
            "FORM:DATA ASC,0",
            "CALC1:PAR:DEL:ALL",
            "CALC1:PAR:DEF:EXT 'CAT_S11','S11'",
            "CALC1:PAR:DEF:EXT 'CAT_S21','S21'",
            "CALC1:PAR:DEF:EXT 'CAT_S22','S22'",
        ),
        cmd_start_hz="SENS1:FREQ:STAR {f_hz:.3f}",
        cmd_stop_hz="SENS1:FREQ:STOP {f_hz:.3f}",
        cmd_points="SENS1:SWE:POIN {points}",
        cmd_trigger="INIT1:IMM; *WAI",
        cmd_freq_query="SENS1:FREQ:DATA?",
        param_read_cmds={
            "S11": ("CALC1:PAR:SEL 'CAT_S11'", "CALC1:DATA? SDATA"),
            "S21": ("CALC1:PAR:SEL 'CAT_S21'", "CALC1:DATA? SDATA"),
            "S22": ("CALC1:PAR:SEL 'CAT_S22'", "CALC1:DATA? SDATA"),
        },
    ),
    "keysight_ena": VnaDialect(
        vendor_id="keysight_ena",
        display_name="Keysight ENA (E5071C / E5080)",
        idn_keywords=("E5071", "E5061", "E5063", "E5080", "ENA"),
        init_trace_cmds=(
            "INIT1:CONT OFF",
            "FORM:DATA ASC",
            "CALC1:PAR:COUN 3",
            "CALC1:PAR1:DEF S11",
            "CALC1:PAR2:DEF S21",
            "CALC1:PAR3:DEF S22",
        ),
        cmd_start_hz="SENS1:FREQ:STAR {f_hz:.3f}",
        cmd_stop_hz="SENS1:FREQ:STOP {f_hz:.3f}",
        cmd_points="SENS1:SWE:POIN {points}",
        cmd_trigger="INIT1:IMM; *WAI",
        cmd_freq_query="SENS1:FREQ:DATA?",
        param_read_cmds={
            "S11": ("CALC1:PAR1:SEL", "CALC1:DATA:SDAT?"),
            "S21": ("CALC1:PAR2:SEL", "CALC1:DATA:SDAT?"),
            "S22": ("CALC1:PAR3:SEL", "CALC1:DATA:SDAT?"),
        },
        # Keysight ENA (E5071C) uses `:FORM:DATA REAL` (64-bit) rather than `REAL,64`
        cmd_binary_format=("FORM:DATA REAL", "FORM:BORD SWAP"),
    ),
    "rs_znb": VnaDialect(
        vendor_id="rs_znb",
        display_name="Rohde & Schwarz ZNB / ZVA / ZNL",
        idn_keywords=("ROHDE", "SCHWARZ", "ZNB", "ZVA", "ZNL", "ZND"),
        init_trace_cmds=(
            "INIT1:CONT OFF",
            "FORM:DATA ASC",
            "CALC1:PAR:DEL:ALL",
            "CALC1:PAR:SDEF 'CAT_S11','S11'",
            "CALC1:PAR:SDEF 'CAT_S21','S21'",
            "CALC1:PAR:SDEF 'CAT_S22','S22'",
        ),
        cmd_start_hz="SENS1:FREQ:STAR {f_hz:.3f}",
        cmd_stop_hz="SENS1:FREQ:STOP {f_hz:.3f}",
        cmd_points="SENS1:SWE:POIN {points}",
        cmd_trigger="INIT1:IMM; *WAI",
        cmd_freq_query="CALC1:DATA:STIM?",
        param_read_cmds={
            "S11": ("CALC1:PAR:SEL 'CAT_S11'", "CALC1:DATA? SDAT"),
            "S21": ("CALC1:PAR:SEL 'CAT_S21'", "CALC1:DATA? SDAT"),
            "S22": ("CALC1:PAR:SEL 'CAT_S22'", "CALC1:DATA? SDAT"),
        },
    ),
    "copper_mountain": VnaDialect(
        vendor_id="copper_mountain",
        display_name="Copper Mountain Technologies (S5065 / TR1300 / C1209)",
        idn_keywords=("COPPER MOUNTAIN", "CMT", "S5065", "TR1300", "C1209", "C2209"),
        init_trace_cmds=(
            "INIT1:CONT OFF",
            "FORM:DATA ASC",
            "CALC1:PAR:COUN 3",
            "CALC1:PAR1:DEF S11",
            "CALC1:PAR2:DEF S21",
            "CALC1:PAR3:DEF S22",
        ),
        cmd_start_hz="SENS1:FREQ:STAR {f_hz:.3f}",
        cmd_stop_hz="SENS1:FREQ:STOP {f_hz:.3f}",
        cmd_points="SENS1:SWE:POIN {points}",
        cmd_trigger="TRIG:SEQ:SING; *OPC?",
        cmd_freq_query="SENS1:FREQ:DATA?",
        param_read_cmds={
            "S11": (None, "CALC1:TRAC1:DATA:SDAT?"),
            "S21": (None, "CALC1:TRAC2:DATA:SDAT?"),
            "S22": (None, "CALC1:TRAC3:DATA:SDAT?"),
        },
    ),
    "ceyear": VnaDialect(
        vendor_id="ceyear",
        display_name="Ceyear 思仪 / 中电41所 (3672 / 3656 / AV36xx)",
        idn_keywords=("CEYEAR", "CETC", "AV36", "3672", "3656", "3671", "41ST"),
        init_trace_cmds=(
            "INIT1:CONT OFF",
            "FORM:DATA ASC,0",
            "CALC1:PAR:DEL:ALL",
            "CALC1:PAR:DEF:EXT 'CAT_S11','S11'",
            "CALC1:PAR:DEF:EXT 'CAT_S21','S21'",
            "CALC1:PAR:DEF:EXT 'CAT_S22','S22'",
        ),
        cmd_start_hz="SENS1:FREQ:STAR {f_hz:.3f}",
        cmd_stop_hz="SENS1:FREQ:STOP {f_hz:.3f}",
        cmd_points="SENS1:SWE:POIN {points}",
        cmd_trigger="INIT1:IMM; *WAI",
        cmd_freq_query="SENS1:FREQ:DATA?",
        param_read_cmds={
            "S11": ("CALC1:PAR:SEL 'CAT_S11'", "CALC1:DATA? SDATA"),
            "S21": ("CALC1:PAR:SEL 'CAT_S21'", "CALC1:DATA? SDATA"),
            "S22": ("CALC1:PAR:SEL 'CAT_S22'", "CALC1:DATA? SDATA"),
        },
    ),
    "siglent_sna": VnaDialect(
        vendor_id="siglent_sna",
        display_name="Siglent 鼎阳 (SNA5000A / SNA6000A)",
        idn_keywords=("SIGLENT", "SNA50", "SNA60"),
        init_trace_cmds=(
            "INIT1:CONT OFF",
            "FORM:DATA ASC",
            "CALC1:PAR:COUN 3",
            "CALC1:PAR1:DEF S11",
            "CALC1:PAR2:DEF S21",
            "CALC1:PAR3:DEF S22",
        ),
        cmd_start_hz="SENS1:FREQ:STAR {f_hz:.3f}",
        cmd_stop_hz="SENS1:FREQ:STOP {f_hz:.3f}",
        cmd_points="SENS1:SWE:POIN {points}",
        cmd_trigger="INIT1:IMM; *WAI",
        cmd_freq_query="SENS1:FREQ:DATA?",
        param_read_cmds={
            "S11": ("CALC1:PAR1:SEL", "CALC1:DATA:SDAT?"),
            "S21": ("CALC1:PAR2:SEL", "CALC1:DATA:SDAT?"),
            "S22": ("CALC1:PAR3:SEL", "CALC1:DATA:SDAT?"),
        },
    ),
    "anritsu_shockline": VnaDialect(
        vendor_id="anritsu_shockline",
        display_name="Anritsu 安立 (ShockLine MS46xxx / VectorStar)",
        idn_keywords=("ANRITSU", "MS46", "SHOCKLINE", "VECTORSTAR"),
        init_trace_cmds=(
            "SENS1:HOLD:FUNC HOLD",
            "FORM:DATA ASC",
            "CALC1:PAR:COUN 3",
            "CALC1:PAR1:DEF S11",
            "CALC1:PAR2:DEF S21",
            "CALC1:PAR3:DEF S22",
        ),
        cmd_start_hz="SENS1:FREQ:STAR {f_hz:.3f}",
        cmd_stop_hz="SENS1:FREQ:STOP {f_hz:.3f}",
        cmd_points="SENS1:SWE:POIN {points}",
        cmd_trigger="TRIG:SING; *WAI",
        cmd_freq_query="SENS1:FREQ:DATA?",
        param_read_cmds={
            "S11": ("CALC1:PAR1:SEL", "CALC1:DATA:SDAT?"),
            "S21": ("CALC1:PAR2:SEL", "CALC1:DATA:SDAT?"),
            "S22": ("CALC1:PAR3:SEL", "CALC1:DATA:SDAT?"),
        },
    ),
    "nanovna": VnaDialect(
        vendor_id="nanovna",
        display_name="NanoVNA / LiteVNA (1-Path T/R SCPI Bridge)",
        idn_keywords=("NANOVNA", "LITEVNA", "HUGEN", "DISLORD"),
        init_trace_cmds=("INIT:CONT OFF", "FORM:DATA ASC"),
        cmd_start_hz="SENS:FREQ:STAR {f_hz:.0f}",
        cmd_stop_hz="SENS:FREQ:STOP {f_hz:.0f}",
        cmd_points="SENS:SWE:POIN {points}",
        cmd_trigger="INIT:IMM; *WAI",
        cmd_freq_query="SENS:FREQ:DATA?",
        param_read_cmds={
            "S11": ("CALC:PAR:SEL 'S11'", "CALC:DATA? SDATA"),
            "S21": ("CALC:PAR:SEL 'S21'", "CALC:DATA? SDATA"),
        },
        cmd_corr_state_query="SENS:CORR:STAT?",
        supports_s22=False,
        cmd_binary_format=(),
    ),
}


def detect_vna_dialect(idn_response: str, preferred_vendor: str | None = None) -> VnaDialect:
    """Auto-detect the matching SCPI VNA dialect from `*IDN?` or explicit vendor override."""
    if preferred_vendor and preferred_vendor in VNA_VENDOR_DIALECTS:
        return VNA_VENDOR_DIALECTS[preferred_vendor]
    upper = (idn_response or "").upper()
    # Check specific vendors before generic Keysight/Agilent so E5071C does not match PNA first
    for vid in (
        "keysight_ena",
        "rs_znb",
        "ceyear",
        "siglent_sna",
        "anritsu_shockline",
        "copper_mountain",
        "nanovna",
        "keysight_pna",
    ):
        dialect = VNA_VENDOR_DIALECTS[vid]
        if any(kw in upper for kw in dialect.idn_keywords):
            return dialect
    return VNA_VENDOR_DIALECTS["keysight_pna"]


def list_vna_dialects() -> list[dict[str, Any]]:
    """Return metadata for all supported hardware VNA SCPI dialects."""
    return [
        {
            "vendor_id": d.vendor_id,
            "display_name": d.display_name,
            "idn_keywords": list(d.idn_keywords),
            "freq_query": d.cmd_freq_query,
            "supports_s22": d.supports_s22,
        }
        for d in VNA_VENDOR_DIALECTS.values()
    ]


class PyVisaScpiVna:
    """Multi-vendor SCPI/PyVISA 2-port VNA driver (Keysight PNA/ENA, R&S ZNB, Copper Mountain, NanoVNA)."""

    def __init__(
        self,
        resource_name: str,
        timeout_ms: int = 5000,
        *,
        vendor_dialect: str | None = None,
        max_retries: int = 2,
        use_binary_real64: bool = True,
        visa_resource: Any | None = None,
    ) -> None:
        self._resource_name = resource_name
        self._timeout_ms = timeout_ms
        self._max_retries = max(1, int(max_retries))
        self._use_binary_real64 = bool(use_binary_real64)
        self._binary_active = False
        self._sweep_cfg: tuple[float, float, int] | None = None
        self._rm: Any | None = None
        self._inst: Any | None = None
        if visa_resource is not None:
            self._inst = visa_resource
        else:
            try:
                import pyvisa  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "PyVISA is not installed. Install pyvisa + VISA backend or use the Virtual VNA."
                ) from exc
            self._rm = pyvisa.ResourceManager()
        try:
            if self._inst is None:
                self._inst = self._rm.open_resource(resource_name)
                self._inst.timeout = timeout_ms
            idn = ""
            try:
                idn = str(self._inst.query("*IDN?")).strip()
            except Exception:  # noqa: BLE001
                idn = ""
            self.idn: str = idn
            self.dialect: VnaDialect = detect_vna_dialect(idn, preferred_vendor=vendor_dialect)
            self._init_traces()
        except Exception:
            self.close()
            raise

    @property
    def binary_real64_active(self) -> bool:
        return self._binary_active

    def _init_traces(self) -> None:
        assert self._inst is not None
        for cmd in self.dialect.init_trace_cmds:
            self._inst.write(cmd)
        self._binary_active = False
        if self._use_binary_real64 and self.dialect.cmd_binary_format:
            try:
                for b_cmd in self.dialect.cmd_binary_format:
                    self._inst.write(b_cmd)
                self._binary_active = True
            except Exception:  # noqa: BLE001
                self._binary_active = False

    def _query_float_values(self, cmd: str) -> np.ndarray:
        assert self._inst is not None
        if self._binary_active and hasattr(self._inst, "query_binary_values"):
            try:
                vals = self._inst.query_binary_values(
                    cmd,
                    datatype="d",
                    is_big_endian=False,
                    container=np.ndarray,
                )
                arr = np.asarray(vals, dtype=np.float64)
                if arr.ndim == 1 and arr.size > 0:
                    return arr
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).debug(
                    "Binary REAL64 read failed on %s (%s); clearing VISA buffer and falling back to ASCII",
                    cmd,
                    exc,
                )
            # Clear VISA I/O buffer to prevent -410 Query INTERRUPTED, and permanently disable binary
            # for this instrument so _reconnect() does not re-enable unsupported REAL,64 mode!
            if hasattr(self._inst, "clear"):
                try:
                    self._inst.clear()
                except Exception:  # noqa: BLE001
                    pass
            try:
                self._inst.write("FORM:DATA ASC")
            except Exception:  # noqa: BLE001
                pass
            self._binary_active = False
            self._use_binary_real64 = False
        return np.asarray(self._inst.query_ascii_values(cmd), dtype=np.float64)

    def close(self) -> None:
        """Close VISA instrument handle and ResourceManager cleanly."""
        inst = getattr(self, "_inst", None)
        if inst is not None:
            try:
                inst.close()
            except Exception:  # noqa: BLE001
                pass
            self._inst = None
        rm = getattr(self, "_rm", None)
        if rm is not None:
            try:
                rm.close()
            except Exception:  # noqa: BLE001
                pass
            self._rm = None

    def __enter__(self) -> PyVisaScpiVna:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _reconnect(self) -> None:
        if self._rm is None:
            return
        if getattr(self, "_inst", None) is not None:
            try:
                self._inst.close()
            except Exception:  # noqa: BLE001
                pass
        self._inst = self._rm.open_resource(self._resource_name)
        self._inst.timeout = self._timeout_ms
        self._init_traces()
        if self._sweep_cfg is not None:
            self.configure_sweep(*self._sweep_cfg)

    def check_calibration_status(self) -> bool | None:
        """Query whether VNA error-correction (SOLT/TRL calibration) is active."""
        try:
            ans = str(self._inst.query(self.dialect.cmd_corr_state_query)).strip().upper()
            if ans in ("1", "ON", "TRUE"):
                return True
            if ans in ("0", "OFF", "FALSE"):
                return False
        except Exception:  # noqa: BLE001
            return None
        return None

    def configure_sweep(self, f_start_mhz: float, f_stop_mhz: float, num_points: int) -> None:
        if f_start_mhz <= 0 or f_stop_mhz <= f_start_mhz or int(num_points) < 2:
            raise ValueError("Invalid VNA sweep bounds: require 0 < f_start < f_stop and num_points >= 2.")
        self._sweep_cfg = (float(f_start_mhz), float(f_stop_mhz), int(num_points))
        d = self.dialect
        self._inst.write(d.cmd_start_hz.format(f_hz=f_start_mhz * 1e6))
        self._inst.write(d.cmd_stop_hz.format(f_hz=f_stop_mhz * 1e6))
        self._inst.write(d.cmd_points.format(points=int(num_points)))

    def capture_sweep(self) -> VnaSweepFrame:
        d = self.dialect
        last_exc: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                if "?" in d.cmd_trigger:
                    self._inst.query(d.cmd_trigger)
                else:
                    self._inst.write(d.cmd_trigger)
                freq_hz = self._query_float_values(d.cmd_freq_query)
                if (
                    freq_hz.ndim != 1
                    or freq_hz.size < 2
                    or not np.all(np.isfinite(freq_hz))
                    or np.any(freq_hz <= 0.0)
                    or not np.all(np.diff(freq_hz) > 0.0)
                ):
                    raise ValueError(
                        f"Invalid VNA frequency axis returned ({freq_hz.size} pts; expected finite strictly increasing > 0)."
                    )
                n_pts = int(freq_hz.size)

                def _read_s(param: str, expected_pts: int = n_pts) -> np.ndarray:
                    sel_cmd, data_cmd = d.param_read_cmds[param]
                    if sel_cmd:
                        self._inst.write(sel_cmd)
                    raw = self._query_float_values(data_cmd)
                    if raw.ndim != 1 or raw.size != 2 * expected_pts:
                        raise ValueError(
                            f"VNA returned {raw.size} floats for {param}, expected {2 * expected_pts} (2 * {expected_pts} pts)."
                        )
                    s_arr = raw[0::2] + 1j * raw[1::2]
                    if not np.all(np.isfinite(s_arr)):
                        raise ValueError(f"VNA returned non-finite {param} complex values.")
                    return s_arr

                s11 = _read_s("S11")
                s21 = _read_s("S21")
                # 1-path T/R VNAs (NanoVNA) physically lack S22; mirror S11 as reciprocal placeholder
                s22 = _read_s("S22") if (d.supports_s22 and "S22" in d.param_read_cmds) else s11.copy()

                return VnaSweepFrame(
                    freq_mhz=freq_hz / 1e6,
                    s11=s11,
                    s21=s21,
                    s22=s22,
                    timestamp=time.time(),
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt + 1 < self._max_retries:
                    self._reconnect()
        raise RuntimeError(f"SCPI VNA sweep capture failed after {self._max_retries} attempts: {last_exc}") from last_exc


def is_serial_vna_resource(resource_name: str) -> bool:
    """Return True when resource_name targets a direct USB-CDC serial NanoVNA/LiteVNA port."""
    res = (resource_name or "").strip()
    upper = res.upper()
    return (
        upper.startswith("SERIAL::")
        or upper.startswith("COM")
        or res.startswith("/dev/tty")
        or res.startswith("/dev/cu.")
    )


class NanoVnaSerialVna:
    """Native USB-CDC serial adapter for NanoVNA / NanoVNA-H4 / LiteVNA (ch> shell protocol).

    Supports both ``scan <start_hz> <stop_hz> <points> 7`` (single-command combined
    frequency + S11 + S21 dump) and fallback ``sweep`` + ``frequencies`` + ``data 0/1``.
    Accepts an injectable ``serial_port`` for deterministic hardware-free unit testing.
    """

    def __init__(
        self,
        resource_name: str,
        *,
        baudrate: int = 115200,
        timeout_s: float = 8.0,
        max_points_per_segment: int = 101,
        serial_port: Any | None = None,
    ) -> None:
        self._resource_name = resource_name
        port_path = resource_name[len("SERIAL::") :] if resource_name.upper().startswith("SERIAL::") else resource_name
        self._port_path = port_path
        self._is_real_serial = serial_port is None
        self._max_points_per_segment = max(11, min(401, int(max_points_per_segment)))
        self.dialect: VnaDialect = VNA_VENDOR_DIALECTS["nanovna"]
        self._sweep_cfg: tuple[float, float, int] = (2200.0, 2600.0, 101)
        if serial_port is not None:
            self._ser = serial_port
        else:
            try:
                import serial  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "pyserial is not installed. Install pyserial to connect to NanoVNA/LiteVNA serial ports."
                ) from exc
            self._ser = serial.Serial(port_path, baudrate=baudrate, timeout=timeout_s)

    def close(self) -> None:
        ser = getattr(self, "_ser", None)
        if ser is not None:
            try:
                ser.close()
            except Exception:  # noqa: BLE001
                pass
            self._ser = None

    def configure_sweep(self, f_start_mhz: float, f_stop_mhz: float, num_points: int) -> None:
        if f_start_mhz <= 0 or f_stop_mhz <= f_start_mhz or int(num_points) < 2:
            raise ValueError("Invalid NanoVNA sweep bounds: require 0 < f_start < f_stop and num_points >= 2.")
        # Clamp to common NanoVNA/LiteVNA safe point range [11, 1001]
        pts = max(11, min(1001, int(num_points)))
        self._sweep_cfg = (float(f_start_mhz), float(f_stop_mhz), pts)

    def _send_command(self, cmd: str) -> list[str]:
        if self._ser is None:
            raise RuntimeError("NanoVNA serial port is closed.")
        if hasattr(self._ser, "reset_input_buffer"):
            try:
                self._ser.reset_input_buffer()
            except Exception:  # noqa: BLE001
                pass
        self._ser.write(f"{cmd}\r\n".encode("ascii"))
        if hasattr(self._ser, "flush"):
            self._ser.flush()
        lines: list[str] = []
        for _ in range(4096):
            raw = self._ser.readline()
            if not raw:
                break
            text = raw.decode("ascii", errors="ignore").strip()
            if not text or text == cmd:
                continue
            if text.startswith("ch>"):
                rem = text[3:].strip()
                # Real ChibiOS NanoVNA echoes `ch> <cmd>` on line 1 before emitting data rows!
                if rem == cmd and not lines:
                    continue
                if rem and rem != cmd:
                    lines.append(rem)
                break
            lines.append(text)
        return lines

    @property
    def supports_s22(self) -> bool:
        return False

    def check_calibration_status(self) -> bool | None:
        try:
            lines = self._send_command("cal")
            # Ignore ChibiOS help/usage lines (`usage: cal [on|off|...]`) that contain both words
            meaningful = [ln.strip().lower() for ln in lines if ln.strip() and not ln.strip().lower().startswith("usage:")]
            if not meaningful:
                return None
            joined = " ".join(meaningful)
            if "cal off" in joined or "calibration off" in joined or joined.strip() == "off":
                return False
            if "cal on" in joined or "calibration on" in joined or "active" in joined or joined.strip() == "on":
                return True
        except Exception:  # noqa: BLE001
            return None
        return None

    def _capture_segment(self, f_start_hz: int, f_stop_hz: int, seg_pts: int) -> tuple[list[float], list[complex], list[complex]]:
        """Capture one contiguous <=101-point segment via `scan ... 7` with `sweep` fallback."""
        rows = self._send_command(f"scan {f_start_hz} {f_stop_hz} {seg_pts} 7")
        freqs: list[float] = []
        s11_list: list[complex] = []
        s21_list: list[complex] = []
        for line in rows:
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                f_hz = float(parts[0])
                s11_c = complex(float(parts[1]), float(parts[2]))
                s21_c = complex(float(parts[3]), float(parts[4]))
            except ValueError:
                continue
            freqs.append(f_hz)
            s11_list.append(s11_c)
            s21_list.append(s21_c)

        if len(freqs) < 2:
            # Fallback protocol: pause -> sweep -> wait for fresh pass -> frequencies + data 0 + data 1
            self._send_command(f"sweep {f_start_hz} {f_stop_hz} {seg_pts}")
            if self._is_real_serial:
                time.sleep(0.35)
            f_lines = self._send_command("frequencies")
            d0_lines = self._send_command("data 0")
            d1_lines = self._send_command("data 1")
            freqs = []
            s11_list = []
            s21_list = []
            for fl, l0, l1 in zip(f_lines, d0_lines, d1_lines, strict=False):
                try:
                    p0 = l0.split()
                    p1 = l1.split()
                    if len(p0) < 2 or len(p1) < 2:
                        continue
                    freqs.append(float(fl.split()[0]))
                    s11_list.append(complex(float(p0[0]), float(p0[1])))
                    s21_list.append(complex(float(p1[0]), float(p1[1])))
                except ValueError:
                    continue
        return freqs, s11_list, s21_list

    def capture_sweep(self) -> VnaSweepFrame:
        f_start_mhz, f_stop_mhz, pts = self._sweep_cfg
        f_start_hz = int(round(f_start_mhz * 1e6))
        f_stop_hz = int(round(f_stop_mhz * 1e6))
        max_seg = self._max_points_per_segment

        # Automatically segment sweeps >101 pts so NanoVNA / NanoVNA-H firmware (SWEEP_POINTS_MAX=101)
        # and NanoVNA-H4 (401) support 201/401/801-pt sweeps seamlessly without firmware rejection!
        if pts <= max_seg:
            all_f, all_s11, all_s21 = self._capture_segment(f_start_hz, f_stop_hz, pts)
        else:
            all_grid = np.linspace(f_start_hz, f_stop_hz, pts, dtype=np.float64)
            all_f = []
            all_s11 = []
            all_s21 = []
            idx = 0
            while idx < pts:
                end_idx = min(pts, idx + max_seg)
                if end_idx - idx < 2 and idx > 0:
                    idx = max(0, pts - 2)
                    end_idx = pts
                seg_start = int(round(all_grid[idx]))
                seg_stop = int(round(all_grid[end_idx - 1]))
                seg_n = end_idx - idx
                sf, ss11, ss21 = self._capture_segment(seg_start, seg_stop, seg_n)
                for f_val, v11, v21 in zip(sf, ss11, ss21, strict=False):
                    if all_f and f_val <= all_f[-1] + 1.0:
                        continue
                    all_f.append(f_val)
                    all_s11.append(v11)
                    all_s21.append(v21)
                idx = end_idx

        freq_hz = np.asarray(all_f, dtype=np.float64)
        s11 = np.asarray(all_s11, dtype=np.complex128)
        s21 = np.asarray(all_s21, dtype=np.complex128)
        if (
            freq_hz.size < 2
            or not np.all(np.isfinite(freq_hz))
            or np.any(freq_hz <= 0.0)
            or not np.all(np.diff(freq_hz) > 0.0)
            or not np.all(np.isfinite(s11))
            or not np.all(np.isfinite(s21))
        ):
            raise RuntimeError(
                f"NanoVNA serial capture on '{self._port_path}' returned invalid data ({freq_hz.size} pts)."
            )
        return VnaSweepFrame(
            freq_mhz=freq_hz / 1e6,
            s11=s11,
            s21=s21,
            s22=s11.copy(),
            timestamp=time.time(),
        )


# ---------------------------------------------------------------------------
# Port Extension (Electrical Delay) & 2-Port Fixture T-Matrix De-Embedding
# ---------------------------------------------------------------------------


def _s_to_t_matrix(
    s11: np.ndarray,
    s21: np.ndarray,
    s12: np.ndarray,
    s22: np.ndarray,
) -> np.ndarray:
    """Convert 2-port S-parameters (N,) into wave-cascade T-matrices (N, 2, 2): [b1, a1]^T = T [a2, b2]^T."""
    n = s11.shape[0]
    s21_safe = np.where(np.abs(s21) < 1e-9, 1e-9 + 0j, s21)
    det_s = s11 * s22 - s12 * s21
    t = np.empty((n, 2, 2), dtype=np.complex128)
    t[:, 0, 0] = -det_s / s21_safe
    t[:, 0, 1] = s11 / s21_safe
    t[:, 1, 0] = -s22 / s21_safe
    t[:, 1, 1] = 1.0 / s21_safe
    return t


def _t_to_s_matrix(t_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert wave-cascade T-matrices (N, 2, 2) back into 2-port S-parameters (s11, s21, s12, s22)."""
    t22 = np.where(np.abs(t_mat[:, 1, 1]) < 1e-12, 1e-12 + 0j, t_mat[:, 1, 1])
    det_t = t_mat[:, 0, 0] * t_mat[:, 1, 1] - t_mat[:, 0, 1] * t_mat[:, 1, 0]
    s11 = t_mat[:, 0, 1] / t22
    s21 = 1.0 / t22
    s12 = det_t / t22
    s22 = -t_mat[:, 1, 0] / t22
    return s11, s21, s12, s22


def _interp_fixture_to_t(fixture: ParsedTouchstoneS2P, freq_mhz: np.ndarray) -> np.ndarray:
    """Interpolate a parsed 2-port fixture .s2p in (Mag, unwrapped Phase) onto target freq_mhz."""
    def _ci_polar(arr: np.ndarray) -> np.ndarray:
        mag = np.interp(freq_mhz, fixture.freq_mhz, np.abs(arr))
        phase = np.interp(freq_mhz, fixture.freq_mhz, np.unwrap(np.angle(arr)))
        return mag * np.exp(1j * phase)

    return _s_to_t_matrix(
        _ci_polar(fixture.s11),
        _ci_polar(fixture.s21),
        _ci_polar(fixture.s12),
        _ci_polar(fixture.s22),
    )


def _invert_t_stack(t_mat: np.ndarray) -> np.ndarray:
    """Analytically invert each 2x2 T-matrix with singular-determinant protection."""
    det = t_mat[:, 0, 0] * t_mat[:, 1, 1] - t_mat[:, 0, 1] * t_mat[:, 1, 0]
    det_safe = np.where(np.abs(det) < 1e-12, 1e-12 + 0j, det)
    inv = np.empty_like(t_mat)
    inv[:, 0, 0] = t_mat[:, 1, 1] / det_safe
    inv[:, 0, 1] = -t_mat[:, 0, 1] / det_safe
    inv[:, 1, 0] = -t_mat[:, 1, 0] / det_safe
    inv[:, 1, 1] = t_mat[:, 0, 0] / det_safe
    return inv


def apply_port_extension_and_deembed(
    frame: VnaSweepFrame,
    *,
    port1_delay_ps: float = 0.0,
    port2_delay_ps: float = 0.0,
    fixture_left: ParsedTouchstoneS2P | None = None,
    fixture_right: ParsedTouchstoneS2P | None = None,
    supports_s22: bool = True,
) -> VnaSweepFrame:
    """Remove 2-port test fixtures (T_dut = T_L^-1 T_meas T_R^-1) and electrical-delay port extensions."""
    if (fixture_left is not None or fixture_right is not None) and not supports_s22:
        raise ValueError(
            "单向 T/R 矢网（无独立 S22 通道）不支持 2 端口夹具 T 矩阵去嵌，请改用标量端口延迟补偿 (port1_delay_ps / port2_delay_ps)。"
        )
    if (
        fixture_left is None
        and fixture_right is None
        and abs(port1_delay_ps) < 1e-12
        and abs(port2_delay_ps) < 1e-12
    ):
        return frame

    s11 = np.asarray(frame.s11, dtype=np.complex128).copy()
    s21 = np.asarray(frame.s21, dtype=np.complex128).copy()
    s22 = np.asarray(frame.s22, dtype=np.complex128).copy()
    s12 = s21.copy()

    if fixture_left is not None or fixture_right is not None:
        t_cur = _s_to_t_matrix(s11, s21, s12, s22)
        if fixture_left is not None:
            t_l_inv = _invert_t_stack(_interp_fixture_to_t(fixture_left, frame.freq_mhz))
            t_cur = np.matmul(t_l_inv, t_cur)
        if fixture_right is not None:
            t_r_inv = _invert_t_stack(_interp_fixture_to_t(fixture_right, frame.freq_mhz))
            t_cur = np.matmul(t_cur, t_r_inv)
        s11, s21, _s12, s22 = _t_to_s_matrix(t_cur)

    if abs(port1_delay_ps) > 1e-12 or abs(port2_delay_ps) > 1e-12:
        f_hz = np.asarray(frame.freq_mhz, dtype=np.float64) * 1e6
        tau1 = float(port1_delay_ps) * 1e-12
        tau2 = float(port2_delay_ps) * 1e-12
        s11 = s11 * np.exp(1j * 4.0 * math.pi * f_hz * tau1)
        s21 = s21 * np.exp(1j * 2.0 * math.pi * f_hz * (tau1 + tau2))
        s22 = s22 * np.exp(1j * 4.0 * math.pi * f_hz * tau2)

    return VnaSweepFrame(
        freq_mhz=frame.freq_mhz,
        s11=s11,
        s21=s21,
        s22=s22,
        timestamp=frame.timestamp,
    )


class VirtualDetunedVna:
    """Physically realistic virtual VNA with nonlinear screw mechanics, cross-talk, Q_u & noise.

    Enables 100% deterministic blind-tuning regression testing without hardware:
    - Generates an initial severely detuned filter (S11 > -3 dB) by offsetting physical screw turns.
    - Applying coupling screw turns induces realistic parasitic frequency pull on adjacent cavities.
    - Includes mild screw-depth nonlinearity, finite cavity Q_u, port phase loading & noise floor.
    """

    def __init__(
        self,
        ideal_cm: CouplingMatrix,
        center_freq_mhz: float,
        bandwidth_mhz: float,
        detune_severity_pct: float = 22.0,
        unloaded_q: float = 3500.0,
        noise_db: float = -65.0,
        num_points: int = 161,
        span_factor: float = 3.0,
        seed: int = 42,
        tuning_screw_diameters_mm: list[float] | None = None,
        iris_screw_diameters_mm: list[float] | None = None,
    ) -> None:
        self.ideal_cm = ideal_cm
        self.center_freq_mhz = center_freq_mhz
        self.bandwidth_mhz = bandwidth_mhz
        self.unloaded_q = unloaded_q
        self.noise_db = noise_db
        self.num_points = num_points
        self.span_factor = span_factor
        self._rng = np.random.default_rng(seed)

        self.screws = build_screw_map(
            ideal_cm,
            bandwidth_mhz,
            tuning_screw_diameters_mm=tuning_screw_diameters_mm,
            iris_screw_diameters_mm=iris_screw_diameters_mm,
        )
        n_s = len(self.screws)

        # True per-screw physical slopes deviate +/-18% from nominal (tests online slope adaptation!)
        self.true_slopes = np.array(
            [sc.nominal_slope_per_turn * float(self._rng.uniform(0.84, 1.18)) for sc in self.screws],
            dtype=np.float64,
        )

        # Initial physical screw offset creating severe detuning (guaranteed RL < 3 dB when severity >= 20%)
        scale = detune_severity_pct / 100.0
        self.screw_positions = np.zeros(n_s, dtype=np.float64)

        # Random constant port phase loading + cable delay
        self.port1_phase_rad = math.radians(float(self._rng.uniform(-160.0, 160.0)))
        self.port2_phase_rad = math.radians(float(self._rng.uniform(-160.0, 160.0)))
        self.port1_slope = float(self._rng.uniform(-0.22, 0.22))
        self.port2_slope = float(self._rng.uniform(-0.22, 0.22))

        self.f_start_mhz = max(1e-3, center_freq_mhz - span_factor * bandwidth_mhz)
        self.f_stop_mhz = center_freq_mhz + span_factor * bandwidth_mhz

        def _sample_initial_offsets(boost: float) -> None:
            for idx, sc in enumerate(self.screws):
                if sc.kind == "resonator":
                    sign = 1.0 if (idx % 2 == 0) else -1.0
                    target_dm = sign * float(self._rng.uniform(0.75 * scale, 1.55 * scale)) * 1.45 * boost
                    self.screw_positions[idx] = float(
                        np.clip(target_dm / self.true_slopes[idx], -12.0, 12.0)
                    )
                else:
                    ideal_v = abs(float(ideal_cm.matrix[sc.row, sc.col]))
                    target_dm = float(self._rng.uniform(-scale, scale)) * ideal_v
                    self.screw_positions[idx] = float(
                        np.clip(target_dm / self.true_slopes[idx], -6.0, 6.0)
                    )

        _sample_initial_offsets(1.0)
        if detune_severity_pct >= 20.0:
            f_full = np.linspace(self.f_start_mhz, self.f_stop_mhz, self.num_points, dtype=np.float64)
            pb_chk = (f_full >= center_freq_mhz - 0.48 * bandwidth_mhz) & (
                f_full <= center_freq_mhz + 0.48 * bandwidth_mhz
            )
            f_probe = f_full[pb_chk] if np.any(pb_chk) else f_full
            for attempt in range(8):
                sim_chk = simulate_coupling_matrix(
                    self.current_true_matrix(),
                    center_freq_mhz=center_freq_mhz,
                    bandwidth_mhz=bandwidth_mhz,
                    freq_mhz=f_probe,
                    unloaded_q=unloaded_q,
                )
                rl_chk = float(-np.max(sim_chk.s11_db))
                if rl_chk < 2.6:
                    break
                _sample_initial_offsets(1.25 ** (attempt + 1))

    def configure_sweep(self, f_start_mhz: float, f_stop_mhz: float, num_points: int) -> None:
        self.f_start_mhz = f_start_mhz
        self.f_stop_mhz = f_stop_mhz
        self.num_points = num_points

    def apply_screw_deltas(self, delta_turns: dict[str, float]) -> None:
        """Validate and apply physical screw turn deltas atomically (positive = CW, negative = CCW)."""
        valid_ids = {sc.screw_id: idx for idx, sc in enumerate(self.screws)}
        validated: list[tuple[int, float]] = []
        for screw_id, raw_delta in delta_turns.items():
            if screw_id not in valid_ids:
                raise ValueError(
                    f"Unknown screw_id '{screw_id}'. Valid screws: {sorted(valid_ids)}."
                )
            delta = float(raw_delta)
            if not math.isfinite(delta) or abs(delta) > 10.0:
                raise ValueError(
                    f"Turn delta for '{screw_id}' must be finite and within [-10, 10] turns (got {raw_delta})."
                )
            idx = valid_ids[screw_id]
            new_pos = float(self.screw_positions[idx]) + delta
            if not math.isfinite(new_pos) or abs(new_pos) > 25.0:
                raise ValueError(
                    f"Screw '{screw_id}' position {new_pos:.2f} exceeds safe mechanical travel [-25, 25] turns."
                )
            validated.append((idx, new_pos))

        for idx, new_pos in validated:
            self.screw_positions[idx] = new_pos

    def current_true_matrix(self) -> CouplingMatrix:
        """Compute true physical coupling matrix from current screw positions (with cross-talk)."""
        m = self.ideal_cm.matrix.copy()
        n = self.ideal_cm.order
        for idx, sc in enumerate(self.screws):
            t = float(self.screw_positions[idx])
            # Mild physical nonlinearity: t_eff = t * (1 + 0.03 * tanh(t))
            t_eff = t * (1.0 + 0.03 * math.tanh(0.5 * t))
            dm = t_eff * float(self.true_slopes[idx])
            m[sc.row, sc.col] += dm
            if sc.row != sc.col:
                m[sc.col, sc.row] += dm
                # Realistic coupling-screw parasitic frequency pull on adjacent resonators
                # Pushing any coupling screw IN (t_eff > 0) adds capacitive loading -> lowers f_res -> raises M_ii > 0
                pull = 0.08 * t_eff * abs(float(self.true_slopes[idx]))
                if 1 <= sc.row <= n:
                    m[sc.row, sc.row] += pull
                if 1 <= sc.col <= n:
                    m[sc.col, sc.col] += pull
        return CouplingMatrix.from_array(m, self.ideal_cm.topology)

    def capture_sweep(self) -> VnaSweepFrame:
        cm_true = self.current_true_matrix()
        f_arr = np.linspace(self.f_start_mhz, self.f_stop_mhz, self.num_points, dtype=np.float64)
        sim = simulate_coupling_matrix(
            cm_true,
            center_freq_mhz=self.center_freq_mhz,
            bandwidth_mhz=self.bandwidth_mhz,
            freq_mhz=f_arr,
            unloaded_q=self.unloaded_q,
        )
        w = sim.omega_norm
        u_phys = 2.0 * (f_arr - float(self.center_freq_mhz)) / max(1e-9, float(self.bandwidth_mhz))
        p1 = self.port1_phase_rad + self.port1_slope * u_phys
        p2 = self.port2_phase_rad + self.port2_slope * u_phys
        s11 = sim.s11 * np.exp(2j * p1)
        s21 = sim.s21 * np.exp(1j * (p1 + p2))
        s22 = sim.s22 * np.exp(2j * p2)

        sig_n = (10.0 ** (self.noise_db / 20.0)) / math.sqrt(2.0)
        if sig_n > 0.0:
            s11 = s11 + sig_n * (self._rng.standard_normal(len(w)) + 1j * self._rng.standard_normal(len(w)))
            s21 = s21 + sig_n * (self._rng.standard_normal(len(w)) + 1j * self._rng.standard_normal(len(w)))
            s22 = s22 + sig_n * (self._rng.standard_normal(len(w)) + 1j * self._rng.standard_normal(len(w)))

        return VnaSweepFrame(freq_mhz=f_arr, s11=s11, s21=s21, s22=s22, timestamp=time.time())


@dataclass
class CatStepSnapshot:
    """Undoable CAT step checkpoint."""

    step: int
    tracked_screw_positions: np.ndarray
    vna_screw_positions: np.ndarray | None
    adapted_slopes: np.ndarray
    adapted_jacobian: np.ndarray | None
    applied_turns: dict[str, float]
    diagnosis: CatFrameDiagnosis | None
    frame: VnaSweepFrame | None
    stagnation_count: int


@dataclass
class CatSession:
    """Live interactive CAT tuning session state with per-session lock, cancel event & phase cache."""

    session_id: str
    device_resource: str
    ideal_cm: CouplingMatrix
    center_freq_mhz: float
    bandwidth_mhz: float
    target_rl_db: float
    strategy: TuningStrategy
    vna: VnaInstrument
    screws: tuple[ScrewDescriptor, ...]
    adapted_slopes: np.ndarray
    tracked_screw_positions: np.ndarray
    adapted_jacobian: np.ndarray | None = None
    interaction_mask: np.ndarray | None = None
    min_screw_positions: np.ndarray | None = None
    max_screw_positions: np.ndarray | None = None
    unloaded_q_ref: float | None = 4000.0
    sweep_points: int = 401
    port1_delay_ps: float = 0.0
    port2_delay_ps: float = 0.0
    fixture_left: ParsedTouchstoneS2P | None = None
    fixture_right: ParsedTouchstoneS2P | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)
    stop_event: threading.Event = field(default_factory=threading.Event)
    step: int = 0
    stagnation_count: int = 0
    best_step: int = 0
    best_rl_db: float = -999.0
    port_phase_cache: Any = None
    last_diagnosis: CatFrameDiagnosis | None = None
    last_frame: VnaSweepFrame | None = None
    last_frame_latency_ms: float = 0.0
    calibration_active: bool | None = None
    last_accessed: float = field(default_factory=time.time)
    history: list[dict[str, Any]] = field(default_factory=list)
    undo_stack: list[CatStepSnapshot] = field(default_factory=list)

    @property
    def stop_requested(self) -> bool:
        return self.stop_event.is_set()

    @property
    def deembed_active(self) -> bool:
        return (
            self.fixture_left is not None
            or self.fixture_right is not None
            or abs(self.port1_delay_ps) > 1e-12
            or abs(self.port2_delay_ps) > 1e-12
        )


class CatSessionManager:
    """Thread-safe in-memory manager for live CAT tuning sessions."""

    def __init__(self, *, max_terminal_sessions: int = 50, terminal_ttl_s: float = 86400.0) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, CatSession] = {}
        self._max_terminal_sessions = max_terminal_sessions
        self._terminal_ttl_s = terminal_ttl_s

    @staticmethod
    def _close_session_vna(_sid: str, sess: CatSession) -> None:
        close_fn = getattr(sess.vna, "close", None)
        if callable(close_fn):
            with sess.lock:
                close_fn()

    def _prune_sessions_locked(self) -> list[CatSession]:
        now = time.time()
        evicted: list[CatSession] = []
        prune_terminal_dict(
            self._sessions,
            max_terminal=self._max_terminal_sessions,
            ttl_s=self._terminal_ttl_s,
            is_terminal=lambda s: (
                s.stop_requested
                or (s.last_diagnosis is not None and s.last_diagnosis.converged)
                or (now - s.last_accessed) > 1800.0
            ),
            get_timestamp=lambda s: s.last_accessed,
            on_evict=lambda _sid, sess: evicted.append(sess),
            now=now,
        )
        return evicted

    def start_virtual_session(
        self,
        ideal_cm: CouplingMatrix,
        center_freq_mhz: float,
        bandwidth_mhz: float,
        target_rl_db: float = 20.0,
        strategy: TuningStrategy = "grouped_benefit",
        detune_severity_pct: float = 22.0,
        unloaded_q: float = 3500.0,
        noise_db: float = -65.0,
        seed: int = 42,
        device_resource: str = "VIRTUAL::DETUNED_VNA::0",
        vendor_dialect: str | None = None,
        tuning_screw_diameters_mm: list[float] | None = None,
        iris_screw_diameters_mm: list[float] | None = None,
        sweep_points: int = 401,
        use_binary_real64: bool = True,
        port1_delay_ps: float = 0.0,
        port2_delay_ps: float = 0.0,
        fixture_left_s2p: str | None = None,
        fixture_right_s2p: str | None = None,
    ) -> CatSession:
        parsed_left = (
            parse_touchstone_s2p_string(fixture_left_s2p, filename="fixture_left.s2p")
            if fixture_left_s2p and fixture_left_s2p.strip()
            else None
        )
        parsed_right = (
            parse_touchstone_s2p_string(fixture_right_s2p, filename="fixture_right.s2p")
            if fixture_right_s2p and fixture_right_s2p.strip()
            else None
        )
        pb_lo = max(1e-3, float(center_freq_mhz) - 0.5 * float(bandwidth_mhz))
        pb_hi = float(center_freq_mhz) + 0.5 * float(bandwidth_mhz)
        for label, parsed_fix in (("fixture_left_s2p", parsed_left), ("fixture_right_s2p", parsed_right)):
            if parsed_fix is not None:
                f_min, f_max = float(parsed_fix.freq_mhz[0]), float(parsed_fix.freq_mhz[-1])
                if f_min > pb_lo or f_max < pb_hi:
                    raise ValueError(
                        f"{label} frequency range [{f_min:.1f}, {f_max:.1f}] MHz does not cover "
                        f"filter passband [{pb_lo:.1f}, {pb_hi:.1f}] MHz."
                    )
        pts = max(51, min(1601, int(sweep_points)))
        screws = build_screw_map(
            ideal_cm,
            bandwidth_mhz,
            tuning_screw_diameters_mm=tuning_screw_diameters_mm,
            iris_screw_diameters_mm=iris_screw_diameters_mm,
        )
        vna: VnaInstrument
        hw: Any | None = None
        from app.services.scpi_vna import TcpSocketScpiVna, is_tcp_scpi_resource

        # Close any abandoned hardware session currently holding the exact same physical VNA resource
        if device_resource != "VIRTUAL::DETUNED_VNA::0":
            stale_same_hw: list[CatSession] = []
            with self._lock:
                for sid_old in [
                    sid_k
                    for sid_k, s_old in self._sessions.items()
                    if s_old.device_resource == device_resource
                ]:
                    s_pop = self._sessions.pop(sid_old)
                    s_pop.stop_event.set()
                    stale_same_hw.append(s_pop)
            for s_old in stale_same_hw:
                self._close_session_vna(s_old.session_id, s_old)

        if device_resource == "VIRTUAL::DETUNED_VNA::0":
            vna = VirtualDetunedVna(
                ideal_cm=ideal_cm,
                center_freq_mhz=center_freq_mhz,
                bandwidth_mhz=bandwidth_mhz,
                detune_severity_pct=detune_severity_pct,
                unloaded_q=unloaded_q,
                noise_db=noise_db,
                num_points=pts,
                seed=seed,
                tuning_screw_diameters_mm=tuning_screw_diameters_mm,
                iris_screw_diameters_mm=iris_screw_diameters_mm,
            )
            screws = vna.screws
        elif is_serial_vna_resource(device_resource):
            try:
                hw = NanoVnaSerialVna(device_resource)
                f_start = max(1e-3, center_freq_mhz - 3.0 * bandwidth_mhz)
                f_stop = center_freq_mhz + 3.0 * bandwidth_mhz
                hw.configure_sweep(f_start, f_stop, pts)
                vna = hw
            except Exception as exc:
                if hw is not None:
                    hw.close()
                raise ValueError(
                    f"Failed to connect to NanoVNA serial instrument '{device_resource}': {exc}"
                ) from exc
        elif is_tcp_scpi_resource(device_resource):
            try:
                hw = TcpSocketScpiVna.from_resource(
                    device_resource,
                    vendor_dialect=vendor_dialect,
                )
                f_start = max(1e-3, center_freq_mhz - 3.0 * bandwidth_mhz)
                f_stop = center_freq_mhz + 3.0 * bandwidth_mhz
                hw.configure_sweep(f_start, f_stop, pts)
                vna = hw
            except Exception as exc:
                if hw is not None:
                    hw.close()
                raise ValueError(
                    f"Failed to connect to TCP SCPI VNA '{device_resource}': {exc}"
                ) from exc
        else:
            try:
                hw = PyVisaScpiVna(
                    device_resource,
                    vendor_dialect=vendor_dialect,
                    use_binary_real64=use_binary_real64,
                )
                f_start = max(1e-3, center_freq_mhz - 3.0 * bandwidth_mhz)
                f_stop = center_freq_mhz + 3.0 * bandwidth_mhz
                hw.configure_sweep(f_start, f_stop, pts)
                vna = hw
            except Exception as exc:
                if hw is not None:
                    hw.close()
                raise ValueError(
                    f"Failed to connect to VNA instrument '{device_resource}': {exc}"
                ) from exc

        slopes = np.array([sc.nominal_slope_per_turn for sc in screws], dtype=np.float64)
        init_jac, inter_mask = build_cat_initial_jacobian(screws)
        init_positions = (
            vna.screw_positions.copy()
            if isinstance(vna, VirtualDetunedVna)
            else np.zeros(len(screws), dtype=np.float64)
        )
        session = CatSession(
            session_id=f"cat-{uuid.uuid4().hex[:10]}",
            device_resource=device_resource,
            ideal_cm=ideal_cm,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            target_rl_db=target_rl_db,
            strategy=strategy,
            vna=vna,
            screws=screws,
            adapted_slopes=slopes,
            tracked_screw_positions=init_positions,
            adapted_jacobian=init_jac,
            interaction_mask=inter_mask,
            min_screw_positions=np.full(len(screws), -25.0, dtype=np.float64),
            max_screw_positions=np.full(len(screws), 25.0, dtype=np.float64),
            unloaded_q_ref=unloaded_q if device_resource == "VIRTUAL::DETUNED_VNA::0" else None,
            sweep_points=pts,
            port1_delay_ps=float(port1_delay_ps),
            port2_delay_ps=float(port2_delay_ps),
            fixture_left=parsed_left,
            fixture_right=parsed_right,
        )
        try:
            with session.lock:
                cal_fn = getattr(session.vna, "check_calibration_status", None)
                if callable(cal_fn):
                    try:
                        session.calibration_active = cal_fn()
                    except Exception:  # noqa: BLE001
                        session.calibration_active = None
                else:
                    session.calibration_active = True
                self._measure_and_diagnose(session)
        except Exception:
            if hw is not None:
                hw.close()
            raise
        with self._lock:
            self._sessions[session.session_id] = session
            evicted_sessions = self._prune_sessions_locked()
        # Close evicted hardware VNA handles strictly outside self._lock to avoid AB-BA deadlock
        for ev_sess in evicted_sessions:
            self._close_session_vna(ev_sess.session_id, ev_sess)
        return session

    def get(self, session_id: str) -> CatSession | None:
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is not None:
                sess.last_accessed = time.time()
            return sess

    def request_stop(self, session_id: str) -> bool:
        sess = self.get(session_id)
        if sess is None:
            return False
        # Non-blocking cancellation: keep hardware handle intact so resume=True works cleanly
        # and VNA handle cleanup runs safely on session eviction/shutdown.
        sess.stop_event.set()
        return True

    def _capture_sweep_resilient(self, session: CatSession) -> VnaSweepFrame:
        """Capture one sweep; on a transient network error retry once so a CAT session survives."""
        vna = session.vna
        try:
            return vna.capture_sweep()
        except (TimeoutError, ConnectionError, OSError) as first_exc:
            reconnect_fn = getattr(vna, "reconnect", None)
            logging.getLogger(__name__).warning(
                "CAT VNA sweep capture failed (%s); reconnecting and retrying once.", first_exc
            )
            if callable(reconnect_fn):
                try:
                    reconnect_fn()
                except Exception:  # noqa: BLE001
                    raise first_exc
            return vna.capture_sweep()

    def _measure_and_diagnose(self, session: CatSession) -> CatFrameDiagnosis:
        t0 = time.perf_counter()
        raw_frame = self._capture_sweep_resilient(session)
        vna_supports_s22 = bool(
            getattr(
                session.vna,
                "supports_s22",
                getattr(getattr(session.vna, "dialect", None), "supports_s22", True),
            )
        )
        frame = apply_port_extension_and_deembed(
            raw_frame,
            port1_delay_ps=session.port1_delay_ps,
            port2_delay_ps=session.port2_delay_ps,
            fixture_left=session.fixture_left,
            fixture_right=session.fixture_right,
            supports_s22=vna_supports_s22,
        )
        session.last_accessed = time.time()
        diag = diagnose_and_advise_cat_frame(
            freq_mhz=frame.freq_mhz,
            s11=frame.s11,
            s21=frame.s21,
            s22=frame.s22,
            ideal_cm=session.ideal_cm,
            center_freq_mhz=session.center_freq_mhz,
            bandwidth_mhz=session.bandwidth_mhz,
            step=session.step,
            strategy=session.strategy,
            target_rl_db=session.target_rl_db,
            screws=session.screws,
            adapted_slopes=session.adapted_slopes,
            port_phase_cache=session.port_phase_cache,
            use_s22=vna_supports_s22,
            adapted_jacobian=session.adapted_jacobian,
            current_positions=session.tracked_screw_positions,
            min_positions=session.min_screw_positions,
            max_positions=session.max_screw_positions,
            stagnation_count=session.stagnation_count,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        prev_rl = session.last_diagnosis.current_passband_rl_db if session.last_diagnosis is not None else -999.0
        if session.step > 0:
            if diag.current_passband_rl_db <= prev_rl + 0.15 and not diag.converged:
                session.stagnation_count += 1
            else:
                session.stagnation_count = 0
        if diag.current_passband_rl_db > session.best_rl_db:
            session.best_rl_db = round(float(diag.current_passband_rl_db), 2)
            session.best_step = session.step
        session.last_frame = frame
        session.last_diagnosis = diag
        session.port_phase_cache = diag.port_phase_cache
        session.last_frame_latency_ms = latency_ms
        session.history.append(
            {
                "step": session.step,
                "passband_rl_db": diag.current_passband_rl_db,
                "matrix_error_norm": diag.matrix_error_norm,
                "max_freq_error_mhz": diag.max_freq_error_mhz,
                "max_coupling_error_pct": diag.max_coupling_error_pct,
                "selected_group": diag.selected_group,
                "frame_latency_ms": round(latency_ms, 2),
                "converged": diag.converged,
            }
        )
        if len(session.history) > 200:
            del session.history[:-200]
        return diag

    def _step_session_locked(
        self,
        session: CatSession,
        manual_turns: dict[str, float] | None = None,
    ) -> CatSession:
        assert session.last_diagnosis is not None
        prev_cm = session.last_diagnosis.extracted_matrix

        if manual_turns is not None:
            applied = manual_turns
        else:
            applied = {
                g.screw_id: g.recommended_turns
                for g in session.last_diagnosis.guidance
                if abs(g.recommended_turns) > 1e-6
            }

        # Atomically validate screw IDs, single-step bounds [-10, 10], AND cumulative travel [-25, 25]
        # across BOTH virtual and hardware VNA sessions before mutating any state.
        valid_ids = {sc.screw_id: idx for idx, sc in enumerate(session.screws)}
        validated_updates: list[tuple[int, float]] = []
        for sid, raw_val in applied.items():
            if sid not in valid_ids:
                raise ValueError(
                    f"Unknown screw_id '{sid}'. Valid screws: {sorted(valid_ids)}."
                )
            delta = float(raw_val)
            if not math.isfinite(delta) or abs(delta) > 10.0:
                raise ValueError(
                    f"Turn delta for '{sid}' must be finite and within [-10, 10] turns (got {raw_val})."
                )
            idx = valid_ids[sid]
            new_pos = float(session.tracked_screw_positions[idx]) + delta
            if not math.isfinite(new_pos) or abs(new_pos) > 25.0:
                raise ValueError(
                    f"Screw '{sid}' cumulative position {new_pos:.2f} exceeds safe travel [-25, 25] turns."
                )
            validated_updates.append((idx, new_pos))

        prev_tracked = session.tracked_screw_positions.copy()
        prev_vna_pos = (
            session.vna.screw_positions.copy()
            if isinstance(session.vna, VirtualDetunedVna)
            else None
        )
        prev_slopes = session.adapted_slopes.copy()
        prev_jac = session.adapted_jacobian.copy() if session.adapted_jacobian is not None else None
        prev_diag = session.last_diagnosis
        prev_frame = session.last_frame
        prev_stag = session.stagnation_count
        prev_step = session.step

        if isinstance(session.vna, VirtualDetunedVna):
            session.vna.apply_screw_deltas(applied)
        for idx, new_pos in validated_updates:
            session.tracked_screw_positions[idx] = new_pos

        turns_vec = np.array(
            [float(applied.get(sc.screw_id, 0.0)) for sc in session.screws], dtype=np.float64
        )
        session.step += 1
        try:
            diag = self._measure_and_diagnose(session)
        except Exception:
            session.step = prev_step
            session.tracked_screw_positions[:] = prev_tracked
            if prev_vna_pos is not None and isinstance(session.vna, VirtualDetunedVna):
                session.vna.screw_positions[:] = prev_vna_pos
            raise

        session.undo_stack.append(
            CatStepSnapshot(
                step=prev_step,
                tracked_screw_positions=prev_tracked,
                vna_screw_positions=prev_vna_pos,
                adapted_slopes=prev_slopes,
                adapted_jacobian=prev_jac,
                applied_turns={k: float(v) for k, v in applied.items()},
                diagnosis=prev_diag,
                frame=prev_frame,
                stagnation_count=prev_stag,
            )
        )
        if len(session.undo_stack) > 50:
            del session.undo_stack[:-50]

        # Online secant slope + sparse Broyden multi-screw Jacobian adaptation
        session.adapted_slopes = update_adapted_slopes(
            session.adapted_slopes,
            prev_cm,
            diag.extracted_matrix,
            turns_vec,
            session.screws,
        )
        if session.adapted_jacobian is not None and session.interaction_mask is not None:
            session.adapted_jacobian = update_cat_broyden_jacobian(
                session.adapted_jacobian,
                session.interaction_mask,
                prev_cm,
                diag.extracted_matrix,
                turns_vec,
                session.screws,
            )
        return session

    def undo_session(self, session_id: str) -> tuple[CatSession, dict[str, float]]:
        """Revert the last CAT tuning step and return reverse-turn instructions for bench VNAs."""
        session = self.get(session_id)
        if session is None:
            raise KeyError(f"CAT session '{session_id}' not found.")
        with session.lock:
            if not session.undo_stack:
                raise ValueError("当前会话没有可回退的调谐步骤。")
            snap = session.undo_stack.pop()
            reverse_turns = {k: round(-float(v), 4) for k, v in snap.applied_turns.items()}
            session.step = snap.step
            session.tracked_screw_positions = snap.tracked_screw_positions.copy()
            session.adapted_slopes = snap.adapted_slopes.copy()
            session.adapted_jacobian = (
                snap.adapted_jacobian.copy() if snap.adapted_jacobian is not None else None
            )
            session.stagnation_count = snap.stagnation_count
            if snap.vna_screw_positions is not None and isinstance(session.vna, VirtualDetunedVna):
                session.vna.screw_positions = snap.vna_screw_positions.copy()
            session.last_diagnosis = snap.diagnosis
            session.last_frame = snap.frame
            if session.history:
                session.history.pop()
            if session.history:
                best_entry = max(
                    session.history,
                    key=lambda item: float(item.get("passband_rl_db", -999.0)),
                )
                session.best_rl_db = round(float(best_entry.get("passband_rl_db", -999.0)), 2)
                session.best_step = int(best_entry.get("step", snap.step))
            else:
                session.best_rl_db = round(float(snap.diagnosis.current_passband_rl_db), 2)
                session.best_step = snap.step
            session.last_accessed = time.time()
            return session, reverse_turns

    def export_session_s2p(self, session_id: str) -> tuple[str, str]:
        """Export the latest measured/de-embedded CAT VNA sweep frame as Touchstone v1.0 .s2p."""
        session = self.get(session_id)
        if session is None:
            raise KeyError(f"CAT session '{session_id}' not found.")
        with session.lock:
            frame = session.last_frame
            if frame is None:
                raise ValueError("当前 CAT 会话尚未采集到有效 S 参数扫描帧。")
            supports_s22 = bool(
                getattr(
                    session.vna,
                    "supports_s22",
                    getattr(getattr(session.vna, "dialect", None), "supports_s22", True),
                )
            )
            lines = [
                f"! RF Filter Designer CAT Session {session.session_id} Step {session.step}",
                f"! Resource: {session.device_resource} | S22_measured={supports_s22}",
                "# MHz S RI R 50",
            ]
            for f_val, s11_v, s21_v, s22_v in zip(
                frame.freq_mhz, frame.s11, frame.s21, frame.s22, strict=True
            ):
                lines.append(
                    f"{float(f_val):.6f} {s11_v.real:.8f} {s11_v.imag:.8f} "
                    f"{s21_v.real:.8f} {s21_v.imag:.8f} "
                    f"{s21_v.real:.8f} {s21_v.imag:.8f} "
                    f"{s22_v.real:.8f} {s22_v.imag:.8f}"
                )
            fname = f"{session.session_id}_step{session.step}.s2p"
            return fname, "\n".join(lines) + "\n"

    def step_session(
        self,
        session_id: str,
        manual_turns: dict[str, float] | None = None,
    ) -> CatSession:
        session = self.get(session_id)
        if session is None:
            raise KeyError(f"CAT session '{session_id}' not found.")
        with session.lock:
            return self._step_session_locked(session, manual_turns=manual_turns)

    def auto_tune_session(
        self,
        session_id: str,
        max_steps: int = 10,
        *,
        resume: bool = False,
    ) -> CatSession:
        session = self.get(session_id)
        if session is None:
            raise KeyError(f"CAT session '{session_id}' not found.")
        if not isinstance(session.vna, VirtualDetunedVna):
            raise ValueError(
                "真实硬件矢网需要人工拧动螺钉后再采集下一帧，不支持无人值守自动连续调谐；请使用单步确认或实时监控刷新。"
            )
        with session.lock:
            if resume:
                session.stop_event.clear()
        for _ in range(max_steps):
            if session.stop_event.is_set():
                break
            with session.lock:
                if session.stop_event.is_set():
                    break
                if session.last_diagnosis is not None and session.last_diagnosis.converged:
                    break
                # Direct locked step avoids reacquiring self._lock under session.lock (prevents AB-BA deadlock)
                self._step_session_locked(session)
        return session

    def shutdown_all(self) -> None:
        """Stop all active CAT sessions and release any open hardware VNA handles cleanly."""
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for sess in sessions:
            sess.stop_event.set()
            try:
                self._close_session_vna(sess.session_id, sess)
            except Exception:  # noqa: BLE001
                pass


cat_manager = CatSessionManager()
