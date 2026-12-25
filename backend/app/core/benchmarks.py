"""Golden benchmark dataset for Phase 0-6 accuracy verification (strictly Zero-IO)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from app.schemas import BenchmarkCase

_GOLDEN_BENCHMARKS_RAW: tuple[dict[str, Any], ...] = (
    {
        "id": "cameron_4th_allpole_rl20",
        "title": "4th-Order All-Pole Chebyshev (RL=20 dB)",
        "reference": "Cameron, Kudsia & Mansour, Microwave Filters for Communication Systems (Ch. 6 & 8)",
        "description": (
            "Baseline 4th-order symmetric Chebyshev bandpass filter with no finite transmission zeros; "
            "verifies inline/folded prototype accuracy, passband ripple, and lossless unitarity."
        ),
        "spec": {
            "name": "4th-Order Chebyshev All-Pole",
            "filter_type": "bandpass",
            "order": 4,
            "return_loss_db": 20.0,
            "center_freq_mhz": 2000.0,
            "bandwidth_mhz": 100.0,
            "unloaded_q": None,
            "transmission_zeros": [],
            "topology": "inline",
        },
        "targets": {
            "passband_return_loss_db": 20.0,
            "return_loss_tol_db": 0.01,
            "tz_omega_tol": 1e-6,
            "unitarity_tol": 1e-12,
            "expected_canonical_topology": "inline",
        },
    },
    {
        "id": "cameron_4th_cq_sym_rl20",
        "title": "4th-Order Symmetric CQ (TZ = ±j1.5, RL=20 dB)",
        "reference": "Cameron, IEEE Trans. MTT 2003 (Advanced Coupling Matrix Synthesis Techniques)",
        "description": (
            "Classic 4-2 symmetric Cascaded Quadruplet with one negative cross-coupling M14 "
            "producing a symmetric pair of transmission zeros at ±j1.5."
        ),
        "spec": {
            "name": "4-2 Symmetric CQ Filter",
            "filter_type": "bandpass",
            "order": 4,
            "return_loss_db": 20.0,
            "center_freq_mhz": 3500.0,
            "bandwidth_mhz": 150.0,
            "unloaded_q": None,
            "transmission_zeros": [
                {"real": 0.0, "imag": -1.5},
                {"real": 0.0, "imag": 1.5},
            ],
            "topology": "cq",
        },
        "targets": {
            "passband_return_loss_db": 20.0,
            "return_loss_tol_db": 0.01,
            "tz_omega_tol": 1e-6,
            "unitarity_tol": 1e-12,
            "expected_canonical_topology": "cq",
        },
    },
    {
        "id": "cameron_4th_ct_asym_rl22",
        "title": "4th-Order Asymmetric CT (TZ = +j1.3217, +j1.8082, RL=22 dB)",
        "reference": "Cameron, IEEE Trans. MTT 1999 & 2003 (4-2 Asymmetric Example)",
        "description": (
            "Classic Cameron 4-2 asymmetric generalized Chebyshev filter with two upper-stopband "
            "transmission zeros; tests non-zero diagonal self-couplings Mii."
        ),
        "spec": {
            "name": "4-2 Asymmetric Filter",
            "filter_type": "bandpass",
            "order": 4,
            "return_loss_db": 22.0,
            "center_freq_mhz": 2450.0,
            "bandwidth_mhz": 80.0,
            "unloaded_q": None,
            "transmission_zeros": [
                {"real": 0.0, "imag": 1.3217},
                {"real": 0.0, "imag": 1.8082},
            ],
            "topology": "folded",
        },
        "targets": {
            "passband_return_loss_db": 22.0,
            "return_loss_tol_db": 0.01,
            "tz_omega_tol": 1e-6,
            "unitarity_tol": 1e-12,
            "expected_canonical_topology": "folded",
        },
    },
    {
        "id": "cameron_6th_asym_2tz_rl20",
        "title": "6th-Order Asymmetric (TZ = +j1.3, +j1.8, RL=20 dB)",
        "reference": "Cameron, Microwave Filters for Communication Systems (Ch. 8 Folded & CT Synthesis)",
        "description": (
            "6th-order asymmetric filter with steep upper-band rejection; verifies higher-order "
            "polynomial recursion and cascaded triplet / folded Givens elimination."
        ),
        "spec": {
            "name": "6-2 Asymmetric High-Rejection Filter",
            "filter_type": "bandpass",
            "order": 6,
            "return_loss_db": 20.0,
            "center_freq_mhz": 1950.0,
            "bandwidth_mhz": 60.0,
            "unloaded_q": None,
            "transmission_zeros": [
                {"real": 0.0, "imag": 1.3},
                {"real": 0.0, "imag": 1.8},
            ],
            "topology": "folded",
        },
        "targets": {
            "passband_return_loss_db": 20.0,
            "return_loss_tol_db": 0.01,
            "tz_omega_tol": 1e-6,
            "unitarity_tol": 1e-12,
            "expected_canonical_topology": "folded",
        },
    },
    {
        "id": "cameron_8th_sym_4tz_rl20",
        "title": "8th-Order Symmetric 8-4 (TZ = ±j1.25, ±j1.60, RL=20 dB)",
        "reference": "Cameron, IEEE Trans. MTT 2003 (High-Order Folded & Extended Box Benchmark)",
        "description": (
            "High-order 8-4 symmetric filter with 4 finite transmission zeros; stress-tests "
            "numerical stability, rotation orthogonality, and <5 ms 1001-point evaluation speed."
        ),
        "spec": {
            "name": "8-4 Symmetric High-Order Filter",
            "filter_type": "bandpass",
            "order": 8,
            "return_loss_db": 20.0,
            "center_freq_mhz": 4900.0,
            "bandwidth_mhz": 200.0,
            "unloaded_q": None,
            "transmission_zeros": [
                {"real": 0.0, "imag": -1.6},
                {"real": 0.0, "imag": -1.25},
                {"real": 0.0, "imag": 1.25},
                {"real": 0.0, "imag": 1.6},
            ],
            "topology": "folded",
        },
        "targets": {
            "passband_return_loss_db": 20.0,
            "return_loss_tol_db": 0.01,
            "tz_omega_tol": 1e-6,
            "unitarity_tol": 1e-12,
            "expected_canonical_topology": "folded",
        },
    },
)


@lru_cache(maxsize=1)
def load_golden_benchmarks() -> list[BenchmarkCase]:
    """Return validated golden benchmark cases from in-memory constants (zero-IO)."""
    return [BenchmarkCase.model_validate(item) for item in _GOLDEN_BENCHMARKS_RAW]


def get_benchmark_by_id(benchmark_id: str) -> BenchmarkCase | None:
    """Return a single benchmark case by its unique id."""
    for case in load_golden_benchmarks():
        if case.id == benchmark_id:
            return case
    return None
