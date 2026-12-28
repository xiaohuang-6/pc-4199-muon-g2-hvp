#!/usr/bin/env python3
"""28 real math, physics, cross-check, audit, hygiene, and manifest tamper tests for PC-4199."""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "0") not in ("", "0"):
    raise SystemExit("ERROR: Refusing to run under python -O / PYTHONOPTIMIZE.")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARB_JSON = DATA_DIR / "arb_certified_results.json"
CPP_JSON = DATA_DIR / "cpp17_crosscheck.json"
AUDIT_JSON = DATA_DIR / "primary_source_audit.json"
MANIFEST_JSON = ROOT / "manifest.json"


def _run_py_expect_fail(script: Path, env_extra: dict[str, str] | None = None, args: list[str] | None = None, opt_flag: bool = False) -> bool:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if env_extra:
        env.update(env_extra)
    cmd = [sys.executable, "-B"]
    if opt_flag:
        cmd.append("-O")
    cmd.append(str(script))
    if args:
        cmd.extend(args)
    res = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return res.returncode != 0


def _test_json_mutation(target: Path, mutate_fn, verify_script: Path) -> bool:
    """Copy repo/data JSONs to temp? Better: temporarily swap target file and restore in finally."""
    orig = target.read_bytes()
    try:
        obj = json.loads(orig.decode("utf-8"))
        mutate_fn(obj)
        target.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return _run_py_expect_fail(verify_script, args=["--verify"])
    finally:
        target.write_bytes(orig)


def _check_leak_and_math() -> tuple[int, int, int]:
    """Scan all repo files for private paths/tokens/IDs, forbidden third-party files, and balanced math."""
    leak_patterns = [
        re.compile(r"/pscratch/"),
        re.compile(r"/global/homes/"),
        re.compile(r"/global/cfs/"),
        re.compile(r"(?<![A-Za-z0-9])xhuang6(?![A-Za-z0-9])"),
        re.compile(r"(?<![A-Za-z0-9])login0[0-9](?![A-Za-z0-9])"),
        re.compile(r"(?<![A-Za-z0-9])nid00[0-9]{4}(?![A-Za-z0-9])"),
        re.compile(r"(?<![A-Za-z0-9])m5446(?![A-Za-z0-9])"),
        re.compile(r"ghp_[A-Za-z0-9]{20,}"),
        re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
        re.compile(r"sk-[A-Za-z0-9]{20,}"),
        re.compile(r"f24722d8-0336-41af-a8e8-408ec3e56985"),
    ]
    forbidden_ext = {".pdf", ".tex", ".bib", ".tgz", ".gz", ".zip", ".tar", ".h5", ".hdf5", ".pyc"}
    leaks = 0
    forbidden = 0
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(".git/"):
            continue
        if p.suffix.lower() in forbidden_ext:
            forbidden += 1
        # Avoid self-matching regex literals in tamper_suite.py
        if rel == "src/tamper_suite.py":
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for rx in leak_patterns:
            if rx.search(txt):
                print(f"LEAK_HIT file={rel} pattern={rx.pattern}", file=sys.stderr)
                leaks += 1
    # Check balanced $$ and $ outside code fences in all .md files
    math_errs = 0
    for md in sorted(ROOT.glob("*.md")):
        txt = md.read_text(encoding="utf-8")
        # Strip fenced code blocks and inline backticks
        cleaned = re.sub(r"```.*?```", "", txt, flags=re.S)
        cleaned = re.sub(r"`[^`\n]+`", "", cleaned)
        dd = cleaned.count("$$")
        if dd % 2 != 0:
            print(f"MATH_UNBALANCED_DD {md.name}: count={dd}", file=sys.stderr)
            math_errs += 1
        cleaned_no_dd = cleaned.replace("$$", "")
        single = len(re.findall(r"(?<!\\)\$", cleaned_no_dd))
        if single % 2 != 0:
            print(f"MATH_UNBALANCED_D {md.name}: count={single}", file=sys.stderr)
            math_errs += 1
    return leaks, forbidden, math_errs


def main() -> None:
    arb_s = ROOT / "src" / "arb_certify.py"
    aud_s = ROOT / "src" / "audit_primary_sources.py"
    man_s = ROOT / "src" / "build_manifest.py"
    tam_s = ROOT / "src" / "tamper_suite.py"

    tests: list[tuple[str, callable]] = [
        # 1-8: Optimization flag refusal
        ("T01_refuse_pyO_arb", lambda: _run_py_expect_fail(arb_s, args=["--verify"], opt_flag=True)),
        ("T02_refuse_PYOPT1_arb", lambda: _run_py_expect_fail(arb_s, env_extra={"PYTHONOPTIMIZE": "1"}, args=["--verify"])),
        ("T03_refuse_pyO_audit", lambda: _run_py_expect_fail(aud_s, args=["--verify"], opt_flag=True)),
        ("T04_refuse_PYOPT1_audit", lambda: _run_py_expect_fail(aud_s, env_extra={"PYTHONOPTIMIZE": "1"}, args=["--verify"])),
        ("T05_refuse_pyO_manifest", lambda: _run_py_expect_fail(man_s, args=["--verify"], opt_flag=True)),
        ("T06_refuse_PYOPT1_manifest", lambda: _run_py_expect_fail(man_s, env_extra={"PYTHONOPTIMIZE": "1"}, args=["--verify"])),
        ("T07_refuse_pyO_tamper", lambda: _run_py_expect_fail(tam_s, opt_flag=True)),
        ("T08_refuse_PYOPT1_tamper", lambda: _run_py_expect_fail(tam_s, env_extra={"PYTHONOPTIMIZE": "1"})),
        # 9-17: Arb certified JSON math/physics mutations (caught by arb_certify.py --verify)
        ("T09_tamper_int_rf_dr", lambda: _test_json_mutation(ARB_JSON, lambda d: d["theorem_1_tmr_and_scale"]["sympy_proofs"].__setitem__("int_r_f_dr", "1/2"), arb_s)),
        ("T10_tamper_small_t4_coeff", lambda: _test_json_mutation(ARB_JSON, lambda d: d["theorem_1_tmr_and_scale"]["sympy_proofs"].__setitem__("small_t4_coeff", "pi^2/6"), arb_s)),
        ("T11_tamper_kernel_S_w0", lambda: _test_json_mutation(ARB_JSON, lambda d: d["theorem_1_tmr_and_scale"]["kernel_table"][3]["S_w0"].__setitem__("mid", "2.150000000000000"), arb_s)),
        ("T12_tamper_rho_pole_S_w0", lambda: _test_json_mutation(ARB_JSON, lambda d: d["theorem_1_tmr_and_scale"]["pole_elasticities"]["m_rho_775"]["S_w0"].__setitem__("mid", "1.5000000000000"), arb_s)),
        ("T13_tamper_fv_poisson_bench", lambda: _test_json_mutation(ARB_JSON, lambda d: d["theorem_2_finite_volume"]["poisson_vs_direct_benchmark"][0]["delta_G_poisson_fm3"].__setitem__("mid", "1.0e-5"), arb_s)),
        ("T14_tamper_L_min_threshold", lambda: _test_json_mutation(ARB_JSON, lambda d: d["theorem_2_finite_volume"]["L_min_unsubtracted_thresholds"]["thresh_14.5_1e11"].__setitem__("L_min_LO_sQED_fm", 8.0), arb_s)),
        ("T15_tamper_nsr_rate", lambda: _test_json_mutation(ARB_JSON, lambda d: d["theorem_3_bounding_and_nsr"]["nsr_rate_fm_inv"].__setitem__("mid", "1.5"), arb_s)),
        ("T16_tamper_non_lo_floor", lambda: _test_json_mutation(ARB_JSON, lambda d: d["theorem_4_global_sm_audit"]["non_lo_quadrature_floor"]["max_hvp_lo_for_14p5_m26_1e11"].__setitem__("mid", "14.5"), arb_s)),
        ("T17_tamper_continuum_vif", lambda: _test_json_mutation(ARB_JSON, lambda d: d["theorem_5_continuum_conditioning"]["ladders"]["ETMC26_4pt"]["vif_sqrt_2param_a2"].__setitem__("mid", "1.0"), arb_s)),
        # 18-24: C++17 cross-check & primary-source audit mutations (caught by audit_primary_sources.py --verify)
        ("T18_tamper_cpp_phi", lambda: _test_json_mutation(CPP_JSON, lambda d: d["t1_kernel"][3].__setitem__("phi", d["t1_kernel"][3]["phi"] * 1.001), aud_s)),
        ("T19_tamper_cpp_pole_rho", lambda: _test_json_mutation(CPP_JSON, lambda d: d.__setitem__("t1_pole_S_w0_rho", d["t1_pole_S_w0_rho"] + 1e-4), aud_s)),
        ("T20_tamper_cpp_fv_direct", lambda: _test_json_mutation(CPP_JSON, lambda d: d["t2_fv_bench"][0].__setitem__("direct", d["t2_fv_bench"][0]["direct"] * 1.01), aud_s)),
        ("T21_tamper_cpp_non_lo_m26", lambda: _test_json_mutation(CPP_JSON, lambda d: d.__setitem__("t4_non_lo_m26", 9.0), aud_s)),
        ("T22_tamper_cpp_ud_chi2", lambda: _test_json_mutation(CPP_JSON, lambda d: d.__setitem__("t4_ud_chi2", 1.0), aud_s)),
        ("T23_tamper_cpp_etmc_vif3", lambda: _test_json_mutation(CPP_JSON, lambda d: d.__setitem__("t5_etmc_vif3_g0p76", d["t5_etmc_vif3_g0p76"] * 0.99), aud_s)),
        ("T24_tamper_audit_calc", lambda: _test_json_mutation(AUDIT_JSON, lambda d: d["checked_by_calculation"][0].__setitem__("published", 7049.0), aud_s)),
        # 25-28: Manifest integrity & zero hardcoded verification booleans + exact Cauchy-Schwarz + sign flip
        ("T25_tamper_manifest_hash", lambda: _test_json_mutation(MANIFEST_JSON, lambda d: d["files"][0].__setitem__("sha256", "0" * 64), man_s)),
        ("T26_tamper_manifest_count", lambda: _test_json_mutation(MANIFEST_JSON, lambda d: d.__setitem__("file_count", d["file_count"] + 1), man_s)),
        ("T27_tamper_bmw_ib_quad", lambda: _test_json_mutation(ARB_JSON, lambda d: d["theorem_4_global_sm_audit"]["bmw24_v2_s16_audit"]["ib_uncorr_quad_err_1e11"].__setitem__("mid", "5.0"), arb_s)),
        ("T28_tamper_etmc_shift", lambda: _test_json_mutation(ARB_JSON, lambda d: d["theorem_4_global_sm_audit"]["etmc26_scheme_shift_1e10"]["shift_total_flag_minus_wp25"].__setitem__("mid", "0.0"), arb_s)),
    ]

    passed = 0
    for name, fn in tests:
        ok = bool(fn())
        if not ok:
            raise AssertionError(f"TAMPER TEST FAILED TO REJECT: {name}")
        passed += 1

    # Confirm zero hardcoded 'verified'/'confirmed' booleans in primary_source_audit.json
    aud_txt = AUDIT_JSON.read_text(encoding="utf-8")
    assert '"verified": true' not in aud_txt.lower() and '"confirmed": true' not in aud_txt.lower(), "Forbidden hardcoded boolean!"

    # Leak, forbidden-file, and math-delimiter checks
    leaks, forbidden, math_errs = _check_leak_and_math()
    print(f"TAMPER_PASSED={passed}/{len(tests)}")
    print(f"LEAK_HITS={leaks}")
    print(f"FORBIDDEN_THIRD_PARTY_FILES={forbidden}")
    print(f"MATH_DELIMITER_ERRORS={math_errs}")
    assert leaks == 0 and forbidden == 0 and math_errs == 0


if __name__ == "__main__":
    main()
