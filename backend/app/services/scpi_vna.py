"""Zero-dependency SCPI-over-TCP raw socket VNA driver (IEEE 488.2 / Port 5025).

Connects directly to LAN-enabled Keysight/Agilent, Rohde & Schwarz, Siglent,
Ceyear (41st Institute), Anritsu, and Copper Mountain VNAs using Python's
standard library ``socket`` module — eliminating the 2 GB NI-VISA / PyVISA
runtime requirement for lab deployments.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import re
import socket
import time
from typing import Any

import numpy as np

from app.services.cat_vna import (
    VnaDialect,
    VnaSweepFrame,
    detect_vna_dialect,
)
from app.services.touchstone import export_raw_s2p_string

_LOG = logging.getLogger("rf_filter.scpi_vna")

DEFAULT_SCPI_TCP_PORT = 5025
MAX_SCPI_RESPONSE_BYTES = 16 * 1024 * 1024  # 16 MB safety cap

_HOST_PATTERN = re.compile(r"^[A-Za-z0-9._:\-\[\]]{1,253}$")
_VISA_TCP_SOCKET_RE = re.compile(
    r"^TCPIP\d*::(\[[^\]]+\]|[^:\s]+)::(\d{1,5})::SOCKET$",
    re.IGNORECASE,
)
_SHORT_TCP_RE = re.compile(
    r"^(?:TCP|SCPI_TCP)::(\[[^\]]+\]|[^:\s]+):(\d{1,5})$",
    re.IGNORECASE,
)


def validate_scpi_endpoint(host: str, port: int = DEFAULT_SCPI_TCP_PORT) -> tuple[str, int]:
    """Validate and normalize a SCPI TCP host/port pair (blocking privileged ports by default)."""
    clean_host = (host or "").strip()
    if not clean_host or not _HOST_PATTERN.match(clean_host):
        raise ValueError(f"Invalid SCPI VNA host '{host}'. Provide a valid IP address or hostname.")
    if any(ch in clean_host for ch in ("\r", "\n", " ", "\t")):
        raise ValueError("SCPI VNA host must not contain whitespace or control characters.")
    if clean_host.startswith("[") and clean_host.endswith("]"):
        clean_host = clean_host[1:-1]
    port_i = int(port)
    if not (1 <= port_i <= 65535):
        raise ValueError(f"Invalid SCPI VNA TCP port {port}; must be between 1 and 65535.")
    allow_priv = os.environ.get("RF_SCPI_ALLOW_PRIVILEGED_PORTS", "").strip() == "1"
    if port_i < 1024 and not allow_priv:
        raise ValueError(
            f"Refusing privileged TCP port {port_i} for SCPI VNA (expected >= 1024, typically 5025)."
        )
    return clean_host, port_i


def _validate_resolved_ip_for_scpi(ip_str: str) -> None:
    """Prevent TCP SSRF against cloud metadata / link-local / public internet hosts by default."""
    allow_external = os.environ.get("RF_SCPI_ALLOW_EXTERNAL", "").strip() == "1"
    ip_obj = ipaddress.ip_address(ip_str)
    if ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_unspecified:
        raise ValueError(f"Refusing SCPI TCP connection to restricted address '{ip_str}'.")
    if not allow_external and not (ip_obj.is_private or ip_obj.is_loopback):
        raise ValueError(
            f"Refusing SCPI TCP connection to non-LAN/public address '{ip_str}'. "
            "Set RF_SCPI_ALLOW_EXTERNAL=1 only if intentionally connecting outside LAN."
        )


def parse_tcp_scpi_resource(resource_name: str) -> tuple[str, int] | None:
    """Parse ``TCPIP0::<host>::<port>::SOCKET`` or ``TCP::<host>:<port>`` into ``(host, port)``."""
    raw = (resource_name or "").strip()
    if not raw:
        return None
    m = _VISA_TCP_SOCKET_RE.match(raw)
    if m:
        return validate_scpi_endpoint(m.group(1), int(m.group(2)))
    m2 = _SHORT_TCP_RE.match(raw)
    if m2:
        return validate_scpi_endpoint(m2.group(1), int(m2.group(2)))
    return None


def is_tcp_scpi_resource(resource_name: str) -> bool:
    """Return True when resource_name targets a raw SCPI-over-TCP socket instrument."""
    try:
        return parse_tcp_scpi_resource(resource_name) is not None
    except ValueError:
        return False


def format_tcp_scpi_resource(host: str, port: int = DEFAULT_SCPI_TCP_PORT) -> str:
    """Format a validated host/port into standard VISA SOCKET resource syntax (IPv6 bracketed)."""
    clean_host, port_i = validate_scpi_endpoint(host, port)
    host_repr = f"[{clean_host}]" if ":" in clean_host else clean_host
    return f"TCPIP0::{host_repr}::{port_i}::SOCKET"


def _parse_ascii_floats(line: str) -> np.ndarray:
    """Parse comma- or whitespace-separated SCPI ASCII numeric data into float64 array."""
    stripped = line.strip()
    if not stripped:
        return np.empty(0, dtype=np.float64)
    tokens = [tok for tok in re.split(r"[\s,;]+", stripped) if tok]
    try:
        vals = np.array([float(t) for t in tokens], dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"Non-numeric SCPI response payload: {stripped[:120]!r}") from exc
    return vals


class TcpSocketScpiVna:
    """Zero-dependency raw TCP socket SCPI 2-port VNA adapter implementing ``VnaInstrument``."""

    def __init__(
        self,
        host: str,
        port: int = DEFAULT_SCPI_TCP_PORT,
        *,
        timeout_s: float = 5.0,
        vendor_dialect: str | None = None,
        init_traces: bool = True,
        require_idn: bool = False,
    ) -> None:
        self.host, self.port = validate_scpi_endpoint(host, port)
        self.resource_name = format_tcp_scpi_resource(self.host, self.port)
        self._timeout_s = max(0.2, min(30.0, float(timeout_s)))
        self._sock: socket.socket | None = None
        self._rx_buf = bytearray()
        self._sweep_cfg: tuple[float, float, int] | None = None
        self._init_traces_enabled = bool(init_traces)
        self.idn: str = ""
        self.dialect: VnaDialect = detect_vna_dialect("", preferred_vendor=vendor_dialect)
        try:
            self._connect()
            try:
                self.idn = self.query("*IDN?").strip()
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("SCPI *IDN? query failed on %s:%d: %s", self.host, self.port, exc)
                if require_idn:
                    raise
                self.idn = ""
                if self._sock is None:
                    self._connect()
            self.dialect = detect_vna_dialect(self.idn, preferred_vendor=vendor_dialect)
            if init_traces:
                self._init_traces()
        except Exception:
            self.close()
            raise

    @classmethod
    def from_resource(
        cls,
        resource_name: str,
        *,
        timeout_s: float = 5.0,
        vendor_dialect: str | None = None,
        init_traces: bool = True,
    ) -> TcpSocketScpiVna:
        parsed = parse_tcp_scpi_resource(resource_name)
        if parsed is None:
            raise ValueError(f"Not a valid TCP SCPI resource string: '{resource_name}'")
        host, port = parsed
        return cls(
            host,
            port,
            timeout_s=timeout_s,
            vendor_dialect=vendor_dialect,
            init_traces=init_traces,
        )

    def _connect(self) -> None:
        infos = socket.getaddrinfo(self.host, self.port, type=socket.SOCK_STREAM)
        if not infos:
            raise OSError(f"Could not resolve SCPI host '{self.host}'.")
        for _fam, _stype, _proto, _cname, sockaddr in infos:
            _validate_resolved_ip_for_scpi(str(sockaddr[0]))
        last_err: OSError | None = None
        sock: socket.socket | None = None
        for fam, stype, proto, _cname, sockaddr in infos:
            cand = socket.socket(fam, stype, proto)
            try:
                cand.settimeout(self._timeout_s)
                cand.connect(sockaddr)
                sock = cand
                break
            except OSError as exc:
                last_err = exc
                cand.close()
        if sock is None:
            raise last_err or OSError(f"Failed to connect to {self.host}:{self.port}")
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        self._sock = sock
        self._rx_buf.clear()

    def close(self) -> None:
        sock = self._sock
        self._sock = None
        self._rx_buf.clear()
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def __enter__(self) -> TcpSocketScpiVna:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def write(self, command: str) -> None:
        sock = self._sock
        if sock is None:
            raise RuntimeError("TCP SCPI socket is closed.")
        payload = (command.strip() + "\n").encode("ascii", errors="strict")
        try:
            sock.sendall(payload)
        except OSError:
            self.close()
            raise

    def _read_line(self) -> str:
        sock = self._sock
        if sock is None:
            raise RuntimeError("TCP SCPI socket is closed.")
        deadline = time.monotonic() + self._timeout_s
        try:
            while True:
                nl_idx = self._rx_buf.find(b"\n")
                if nl_idx != -1:
                    raw = bytes(self._rx_buf[:nl_idx])
                    del self._rx_buf[: nl_idx + 1]
                    return raw.decode("ascii", errors="replace").strip("\r\n ")
                if len(self._rx_buf) > MAX_SCPI_RESPONSE_BYTES:
                    raise RuntimeError(
                        f"SCPI TCP response exceeded safety cap ({MAX_SCPI_RESPONSE_BYTES} bytes)."
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError(
                        f"SCPI TCP response timed out after {self._timeout_s:.1f}s from {self.host}:{self.port}."
                    )
                sock.settimeout(remaining)
                try:
                    chunk = sock.recv(65536)
                except TimeoutError:
                    raise
                except OSError as exc:
                    raise ConnectionError(
                        f"SCPI TCP connection to {self.host}:{self.port} lost: {exc}"
                    ) from exc
                if not chunk:
                    if self._rx_buf:
                        raw = bytes(self._rx_buf)
                        self._rx_buf.clear()
                        return raw.decode("ascii", errors="replace").strip("\r\n ")
                    raise ConnectionError(f"SCPI peer {self.host}:{self.port} closed connection.")
                self._rx_buf.extend(chunk)
        except (TimeoutError, ConnectionError):
            # Always discard the tainted socket/buffer so a late reply cannot desync retries.
            self.close()
            raise
        finally:
            if self._sock is not None:
                try:
                    self._sock.settimeout(self._timeout_s)
                except OSError:
                    pass

    def query(self, command: str) -> str:
        try:
            self.write(command)
            return self._read_line()
        except (TimeoutError, ConnectionError, OSError):
            # Close tainted stream on timeout/disconnect so subsequent calls cannot desync
            self.close()
            raise

    def _init_traces(self) -> None:
        for cmd in self.dialect.init_trace_cmds:
            self.write(cmd)

    def check_calibration_status(self) -> bool | None:
        if self._sock is None:
            return None
        try:
            ans = self.query(self.dialect.cmd_corr_state_query).strip().upper()
            if ans in ("1", "ON", "TRUE"):
                return True
            if ans in ("0", "OFF", "FALSE"):
                return False
        except (TimeoutError, ConnectionError, OSError):
            # Reconnect cleanly and re-apply traces/sweep so subsequent capture uses sync stream
            try:
                self._reconnect_and_reapply()
            except Exception:  # noqa: BLE001
                pass
            return None
        except Exception:  # noqa: BLE001
            return None
        return None

    def configure_sweep(self, f_start_mhz: float, f_stop_mhz: float, num_points: int) -> None:
        if f_start_mhz <= 0 or f_stop_mhz <= f_start_mhz or int(num_points) < 2:
            raise ValueError(
                "Invalid VNA sweep bounds: require 0 < f_start < f_stop and num_points >= 2."
            )
        self._sweep_cfg = (float(f_start_mhz), float(f_stop_mhz), int(num_points))
        d = self.dialect
        self.write(d.cmd_start_hz.format(f_hz=float(f_start_mhz) * 1e6))
        self.write(d.cmd_stop_hz.format(f_hz=float(f_stop_mhz) * 1e6))
        self.write(d.cmd_points.format(points=int(num_points)))

    def _query_ascii_floats(self, cmd: str) -> np.ndarray:
        raw = self.query(cmd)
        return _parse_ascii_floats(raw)

    def _reconnect_and_reapply(self) -> None:
        """Close the bad socket, reconnect and replay trace init + sweep config."""
        self.close()
        self._connect()
        try:
            self._init_traces()
            if self._sweep_cfg is not None:
                self.configure_sweep(*self._sweep_cfg)
        except Exception:
            self.close()
            raise

    def reconnect(self) -> None:
        """Public safe reconnect helper used by CAT session-level retry logic."""
        self._reconnect_and_reapply()

    def _capture_sweep_once(self) -> VnaSweepFrame:
        d = self.dialect
        if "?" in d.cmd_trigger:
            self.query(d.cmd_trigger)
        else:
            self.write(d.cmd_trigger)

        freq_hz = self._query_ascii_floats(d.cmd_freq_query)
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

        def _read_s(param: str) -> np.ndarray:
            sel_cmd, data_cmd = d.param_read_cmds[param]
            if sel_cmd:
                self.write(sel_cmd)
            raw = self._query_ascii_floats(data_cmd)
            if raw.ndim != 1 or raw.size != 2 * n_pts:
                raise ValueError(
                    f"VNA returned {raw.size} floats for {param}, expected {2 * n_pts} (2 * {n_pts} pts)."
                )
            s_arr = raw[0::2] + 1j * raw[1::2]
            if not np.all(np.isfinite(s_arr)):
                raise ValueError(f"VNA returned non-finite {param} complex values.")
            return s_arr

        s11 = _read_s("S11")
        s21 = _read_s("S21")
        s22 = _read_s("S22") if (d.supports_s22 and "S22" in d.param_read_cmds) else s11.copy()
        return VnaSweepFrame(
            freq_mhz=freq_hz / 1e6,
            s11=s11,
            s21=s21,
            s22=s22,
            timestamp=time.time(),
        )

    def capture_sweep(self) -> VnaSweepFrame:
        """Capture a sweep, retrying exactly once after a safe reconnect on network/timeout errors."""
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                if self._sock is None:
                    raise ConnectionError("TCP SCPI socket is closed.")
                return self._capture_sweep_once()
            except (TimeoutError, ConnectionError, OSError) as exc:
                last_exc = exc
                self.close()
                if attempt == 0:
                    try:
                        self._reconnect_and_reapply()
                    except Exception as re_exc:  # noqa: BLE001
                        self.close()
                        raise ConnectionError(
                            f"SCPI VNA {self.host}:{self.port} 断开后自动重连失败: {re_exc}"
                        ) from exc
        assert last_exc is not None
        raise last_exc


def probe_scpi_vna(
    host: str,
    port: int = DEFAULT_SCPI_TCP_PORT,
    *,
    timeout_s: float = 2.5,
    vendor_dialect: str | None = None,
) -> dict[str, Any]:
    """Probe a LAN SCPI VNA over raw TCP (Port 5025) and identify vendor dialect + cal state."""
    t0 = time.perf_counter()
    with TcpSocketScpiVna(
        host,
        port,
        timeout_s=timeout_s,
        vendor_dialect=vendor_dialect,
        init_traces=False,
        require_idn=True,
    ) as vna:
        cal_active = vna.check_calibration_status()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "host": vna.host,
            "port": vna.port,
            "resource": vna.resource_name,
            "idn": vna.idn,
            "vendor_id": vna.dialect.vendor_id,
            "display_name": vna.dialect.display_name,
            "calibration_active": cal_active,
            "supports_s22": vna.dialect.supports_s22,
            "latency_ms": latency_ms,
        }


def capture_scpi_vna_s2p(
    host: str,
    port: int = DEFAULT_SCPI_TCP_PORT,
    *,
    f_start_mhz: float | None = None,
    f_stop_mhz: float | None = None,
    num_points: int | None = None,
    vendor_dialect: str | None = None,
    timeout_s: float = 8.0,
    fmt: str = "ri",
    name: str = "vna_tcp_capture",
) -> dict[str, Any]:
    """Capture a 2-port sweep from a LAN SCPI VNA and export Touchstone .s2p text."""
    sweep_args = (f_start_mhz, f_stop_mhz, num_points)
    if any(x is not None for x in sweep_args) and not all(x is not None for x in sweep_args):
        raise ValueError(
            "Partial sweep bounds are not allowed: provide all of f_start_mhz, f_stop_mhz, and num_points, or omit all three."
        )
    t0 = time.perf_counter()
    with TcpSocketScpiVna(
        host,
        port,
        timeout_s=timeout_s,
        vendor_dialect=vendor_dialect,
        init_traces=True,
    ) as vna:
        if f_start_mhz is not None and f_stop_mhz is not None and num_points is not None:
            vna.configure_sweep(f_start_mhz, f_stop_mhz, num_points)
        cal_active = vna.check_calibration_status()
        frame = vna.capture_sweep()
        s2p_text = export_raw_s2p_string(
            frame.freq_mhz,
            frame.s11,
            frame.s21,
            frame.s22,
            name=name,
            fmt=fmt,
        )
        floor = 1e-12
        s11_db = (20.0 * np.log10(np.maximum(np.abs(frame.s11), floor))).tolist()
        s21_db = (20.0 * np.log10(np.maximum(np.abs(frame.s21), floor))).tolist()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "host": vna.host,
            "port": vna.port,
            "resource": vna.resource_name,
            "idn": vna.idn,
            "vendor_id": vna.dialect.vendor_id,
            "display_name": vna.dialect.display_name,
            "calibration_active": cal_active,
            "num_points": int(frame.freq_mhz.size),
            "f_start_mhz": round(float(frame.freq_mhz[0]), 4),
            "f_stop_mhz": round(float(frame.freq_mhz[-1]), 4),
            "s2p_text": s2p_text,
            "freq_mhz": frame.freq_mhz.tolist(),
            "s11_db": s11_db,
            "s21_db": s21_db,
            "latency_ms": latency_ms,
        }
