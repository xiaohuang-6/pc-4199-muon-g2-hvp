# PC-4199: Sub-150 ppb Lattice-QCD Determination of the Hadronic Contribution to $a_\mu$ (Partial Result)

This repository contains a certified mathematical, numerical, and primary-source-audited **partial result** for Physics Commons problem **PC-4199** (`PC-004199`): *"Sub-150 ppb lattice-QCD determination of the hadronic contribution to $a_\mu$ matching experimental precision"*.

> **Scope notice:** A full first-principles lattice QCD+QED determination reaching $\delta a_\mu^{\mathrm{SM}} \le 15 \times 10^{-11}$ ($\sim 129\,\mathrm{ppb}$, matching the $124\,\mathrm{ppb}$ Brookhaven–Fermilab world average) requires exascale multi-ensemble gauge configurations ($a \lesssim 0.03\text{–}0.04\,\mathrm{fm}$, $L \gtrsim 11\text{–}15\,\mathrm{fm}$, physical QED+SIB, and multi-state spectral reconstruction of noisy long-distance $I=1$ two-pion correlators). No new gauge ensembles are generated here; this package strictly delivers **partial results**: five SymPy / 80-dps `python-flint` Arb-certified theorems & feasibility bounds, a zero-warning ISO C++17 independent cross-check, and a verbatim post-WP25 primary-source audit covering 14 opened arXiv papers through October 2026.

## What Is Included

| File | Description |
|---|---|
| `proof.md` | Full proofs, exact equations, certified Arb tables, cross-collaboration audits, and honest limitations for Theorems 1–5 |
| `log.md` | Chronological engineering and verification log, including caught bugs and policy scope notes |
| `src/arb_certify.py` | SymPy exact proofs + 80-dps outward-rounded `python-flint` Arb engine (`data/arb_certified_results.json`) |
| `src/cpp17_crosscheck.cpp` | Independent ISO C++17 numerical cross-check (`-std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror`) |
| `src/audit_primary_sources.py` | C++17-vs-Arb check + primary-source audit split strictly into `checked_by_calculation` vs `manual_reading_only` |
| `src/tamper_suite.py` | 28 tamper tests (8 `-O`/`PYTHONOPTIMIZE=1` refusals + 20 math/code/audit/manifest mutations) + leak, forbidden-file, and Markdown math-balance scans |
| `src/build_manifest.py` | Deterministic SHA-256 `manifest.json` generator and verifier |
| `data/*.json` | Generated certified outputs (`arb_certified_results.json`, `cpp17_crosscheck.json`, `primary_source_audit.json`) |
| `verify.sh` | One-command end-to-end verification (refuses `-O`/`PYTHONOPTIMIZE=1`, builds C++17, verifies all JSONs, runs 28 tamper tests, enforces `PYC_COUNT=0`) |
| `check_output.txt` | Captured double-run byte-identical output of `bash verify.sh` |
| `manifest.json` | SHA-256 checksums of all package files (excluding `manifest.json` and `check_output.txt`) |
| `trace/events.jsonl` | Redacted `pc-trace/1` research tool-call trajectory |
| `LICENSE` | Dual license: Apache-2.0 (code) and CC BY 4.0 (text, proofs, derived data) |

## Reproduction

Requires `g++` (C++17 with `std::cyl_bessel_k`), `bash`, and Python 3.11+ with `python-flint`, `mpmath`, `sympy`, and `scipy`.

```bash
bash verify.sh
```

Expected final lines:

```text
TAMPER_PASSED=28/28
LEAK_HITS=0
FORBIDDEN_THIRD_PARTY_FILES=0
MATH_DELIMITER_ERRORS=0
PYC_COUNT=0
ALL_GATES=PASS
```

To regenerate JSON outputs from scratch before verifying:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B src/arb_certify.py --build
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror src/cpp17_crosscheck.cpp -o /tmp/cpp17_crosscheck
/tmp/cpp17_crosscheck data/cpp17_crosscheck.json
PYTHONDONTWRITEBYTECODE=1 python3 -B src/audit_primary_sources.py --build
PYTHONDONTWRITEBYTECODE=1 python3 -B src/build_manifest.py --build
bash verify.sh
```
