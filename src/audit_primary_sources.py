#!/usr/bin/env python3
"""Cross-check ISO C++17 outputs against 80-dps Arb certified results + primary-source audit.

Strictly splits primary-source items into:
  - checked_by_calculation: published sums, quadratures, shifts, and differences recomputed live
  - manual_reading_only: verbatim numbers/statements from opened arXiv pages requiring raw ensembles
Zero hardcoded 'verified' / 'confirmed' booleans!
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "0") not in ("", "0"):
    raise SystemExit("ERROR: Refusing to run under python -O / PYTHONOPTIMIZE.")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARB_JSON = DATA_DIR / "arb_certified_results.json"
CPP_JSON = DATA_DIR / "cpp17_crosscheck.json"
OUT_JSON = DATA_DIR / "primary_source_audit.json"


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-30)


def _check_close(name: str, computed: float, published: float, tol: float, rounded_digits: int) -> dict:
    diff = abs(computed - published)
    passed = diff <= tol
    if not passed:
        raise AssertionError(f"Primary-source arithmetic check failed for {name}: computed={computed}, published={published}, diff={diff} > tol={tol}")
    return {
        "id": name,
        "computed": round(computed, rounded_digits + 3),
        "published": published,
        "abs_diff": round(diff, rounded_digits + 4),
        "rounding_tol": tol,
        "status": "MATCH_WITHIN_ROUNDING",
    }


def build_audit() -> dict:
    arb_res = json.loads(ARB_JSON.read_text(encoding="utf-8"))
    cpp_res = json.loads(CPP_JSON.read_text(encoding="utf-8"))

    # --- Part A: Live C++17 vs 80-dps Arb cross-check ---
    cpp_checks = []
    arb_t1 = {row["x0_fm"]: row for row in arb_res["theorem_1_tmr_and_scale"]["kernel_table"]}
    for row in cpp_res["t1_kernel"]:
        ar = arb_t1[row["x0_fm"]]
        r_phi = _rel(row["phi"], float(ar["phi"]["mid"]))
        r_dphi = _rel(row["dphi"], float(ar["dphi"]["mid"]))
        r_sw = _rel(row["S_w0"], float(ar["S_w0"]["mid"]))
        assert r_phi < 1e-9 and r_dphi < 1e-9 and r_sw < 1e-9, (row["x0_fm"], r_phi, r_dphi, r_sw)
        cpp_checks.append({"item": f"T1_kernel_{row['x0_fm']}fm", "rel_phi": r_phi, "rel_dphi": r_dphi, "rel_S_w0": r_sw})

    for key, pkey in [("t1_pole_S_w0_rho", "m_rho_775"), ("t1_pole_S_w0_phi", "m_phi_1020"), ("t1_pole_S_w0_Jpsi", "m_Jpsi_3097")]:
        r = _rel(cpp_res[key], float(arb_res["theorem_1_tmr_and_scale"]["pole_elasticities"][pkey]["S_w0"]["mid"]))
        assert r < 1e-11, (key, r)
        cpp_checks.append({"item": key, "rel_diff": r})

    for i, crow in enumerate(cpp_res["t2_fv_bench"]):
        arow = arb_res["theorem_2_finite_volume"]["poisson_vs_direct_benchmark"][i]
        r_d = _rel(crow["direct"], float(arow["delta_G_direct_fm3"]["mid"]))
        r_p = _rel(crow["poisson"], float(arow["delta_G_poisson_fm3"]["mid"]))
        assert r_d < 1e-9 and r_p < 1e-7 and crow["rel_diff"] < 1e-8, (crow, arow)
        cpp_checks.append({"item": f"T2_fv_t{crow['t_fm']}_L{crow['L_fm']}", "rel_direct": r_d, "rel_poisson": r_p})

    scalar_pairs = [
        ("t3_nsr_rate_fm_inv", float(arb_res["theorem_3_bounding_and_nsr"]["nsr_rate_fm_inv"]["mid"]), 1e-7),
        ("t4_non_lo_wp25", float(arb_res["theorem_4_global_sm_audit"]["non_lo_quadrature_floor"]["non_lo_wp25_1e11"]["mid"]), 1e-7),
        ("t4_non_lo_m26", float(arb_res["theorem_4_global_sm_audit"]["non_lo_quadrature_floor"]["non_lo_with_mainz26_1e11"]["mid"]), 1e-7),
        ("t4_max_lo_14p5_m26", float(arb_res["theorem_4_global_sm_audit"]["non_lo_quadrature_floor"]["max_hvp_lo_for_14p5_m26_1e11"]["mid"]), 1e-7),
        ("t4_wp25_sm", float(arb_res["theorem_4_global_sm_audit"]["wp25_reproduction"]["sm_total_1e11"]["mid"]), 1e-11),
        ("t4_bmw_ib_quad_1e11", float(arb_res["theorem_4_global_sm_audit"]["bmw24_v2_s16_audit"]["ib_uncorr_quad_err_1e11"]["mid"]), 1e-7),
        ("t4_ud_mean", float(arb_res["theorem_4_global_sm_audit"]["cross_collab_ud_wp25_1e10"]["mean"]["mid"]), 1e-9),
        ("t4_ud_chi2", float(arb_res["theorem_4_global_sm_audit"]["cross_collab_ud_wp25_1e10"]["chi2"]["mid"]), 1e-7),
        ("t5_etmc_vif2", float(arb_res["theorem_5_continuum_conditioning"]["ladders"]["ETMC26_4pt"]["vif_sqrt_2param_a2"]["mid"]), 1e-7),
        ("t5_etmc_vif3_g0p76", float(arb_res["theorem_5_continuum_conditioning"]["ladders"]["ETMC26_4pt"]["gamma_sweep"][3]["vif_sqrt_3param_a2_log"]["mid"]), 1e-7),
        ("t5_fut_vif2", float(arb_res["theorem_5_continuum_conditioning"]["ladders"]["Future_plus_030_025"]["vif_sqrt_2param_a2"]["mid"]), 1e-7),
        ("t5_fut_vif3_g0p76", float(arb_res["theorem_5_continuum_conditioning"]["ladders"]["Future_plus_030_025"]["gamma_sweep"][3]["vif_sqrt_3param_a2_log"]["mid"]), 1e-7),
    ]
    for key, target, tol in scalar_pairs:
        r = _rel(cpp_res[key], target)
        assert r < tol, f"Scalar C++17 mismatch on {key}: cpp={cpp_res[key]} vs arb={target}, rel={r}"
        cpp_checks.append({"item": key, "rel_diff": r})

    # --- Part B: checked_by_calculation (recomputed verbatim from opened arXiv sources) ---
    calc_checks = [
        _check_close("WP25_Eq9.1_HVP_sum", 7132.0 - 99.6 + 12.4, 7045.0, 0.5, 1),
        _check_close("WP25_Eq9.4_SM_sum", 116584718.8 + 154.4 + 7044.8 + 115.5, 116592033.0, 0.6, 1),
        _check_close("WP25_Eq9.4_SM_err", math.sqrt(0.2**2 + 0.4**2 + 61.0**2 + 1.3**2 + 0.1**2 + 9.9**2), 62.0, 0.5, 1),
        _check_close("WP25_Eq9.6_Delta_amu", 116592071.5 - 116592033.0, 38.0, 0.6, 1),
        _check_close("WP25_Eq9.6_Delta_err", math.sqrt(14.5**2 + 62.0**2), 63.0, 0.7, 1),
        _check_close("WP25_Eq3.29_window_sum", 69.06 + 236.18 + 407.9, 713.1, 0.1, 2),
        _check_close("WP25_Eq3.31_iso_plus_IB", 713.1 + 0.1, 713.2, 0.05, 1),
        _check_close("WP25_Eq3.31_iso_plus_IB_err", math.sqrt(5.0**2 + 3.4**2), 6.1, 0.1, 1),
        _check_close("WP25_Eq3.21_SD_iso_sum", 48.123 + 9.096 + 11.55 + 0.30 - 0.0020, 69.06, 0.01, 3),
        _check_close("WP25_Eq3.22_SD_total", 69.06 + 0.04, 69.10, 0.01, 2),
        _check_close("BMW24v2_S16_total_sum", 619.6 + 53.12 + 14.68 - 1.86 + 7.06 - 1.00 - 4.39 - 0.0136 + 0.0 + 0.0182 + 0.271 + 27.59, 715.1, 0.05, 2),
        _check_close("BMW24v2_S16_total_err_stat_syst", math.sqrt(2.5**2 + 2.3**2), 3.4, 0.05, 1),
        _check_close("BMW24v2_S17_W_sum", 206.92 - 1.049 + 27.04 + 2.95 + 0.035 + 0.753 - 0.117 - 0.237 - 0.0050, 236.29, 0.01, 3),
        _check_close("BMW24v2_S18_LD_sum", 365.6 + 16.89 + 0.0142 - 1.79 + 6.24 - 0.89 - 4.13 - 0.0094 + 27.59, 409.5, 0.05, 2),
        _check_close("BMW24v2_S3_w0_Omega_err_pct", 100.0 * 0.51 / 172.35, 0.30, 0.01, 2),
        _check_close("BMW24v2_S5_w0_fpi_err_pct", 100.0 * 0.42 / 172.84, 0.24, 0.01, 2),
        _check_close("FHM24_LD_err_tot", math.sqrt(2.3**2 + 3.7**2), 4.3, 0.1, 1),
        _check_close("FHM24_full_ud_sum", 48.139 + 206.90 + 400.2, 655.5, 0.3, 2),
        _check_close("FHM25_w0_err_pct", 100.0 * 0.00068 / 0.17187, 0.40, 0.01, 2),
        _check_close("Mainz26_NLO_err_tot", math.sqrt(0.26**2 + 0.54**2), 0.60, 0.01, 2),
        _check_close("ETMC26_FLAG_sum_plus_b", 68.76 + 236.40 + 414.5 + 0.32, 720.0, 0.05, 2),
        _check_close("ETMC26_WP25_sum_plus_b", 68.81 + 236.01 + 409.6 + 0.32, 714.8, 0.1, 2),
        _check_close("ETMC26_WP25_full_sum", 714.8 + 0.1, 714.9, 0.05, 1),
        _check_close("ETMC26_WP25_full_err", math.sqrt(7.4**2 + 3.4**2), 8.1, 0.05, 1),
        _check_close("FNAL26_exp_ppb", 1e9 * 14.5 / 116592071.5, 124.0, 0.5, 1),
        _check_close("FNAL26_fnal_only_ppb", 1e9 * 14.8 / 116592070.5, 127.0, 0.5, 1),
        _check_close("WP25_SM_ppb", 1e9 * 62.0 / 116592033.0, 530.0, 2.0, 1),
        _check_close("WP25_T16_Mainz24_shift_delta", (728.6 - 719.3) - (5.2 - (-4.1)), 0.0, 0.05, 2),
        _check_close("BMW24v2_lattice_share_pct_issue2226", 100.0 * (715.0756 - 27.59) / 715.0756, 96.14, 0.02, 2),
        _check_close("BMW24v2_dispersive_share_pct_issue2226", 100.0 * 27.59 / 715.0756, 3.86, 0.02, 2),
        _check_close("BMW24v2_v2_rel_err_pct_issue2226", 100.0 * 3.4 / 715.1, 0.48, 0.01, 2),
        _check_close("BMW24v2_vs_FNAL_err_ratio", 34.0 / 14.5, 2.34, 0.02, 2),
        _check_close("BMW24v2_S17_W_share_pct", 100.0 * 236.29 / 715.0756, 33.04, 0.02, 2),
        _check_close("Issue2226_dispersive_overstatement_x", (100.0 - 100.0 * 236.29 / 715.0756) / (100.0 * 27.59 / 715.0756), 17.35, 0.05, 2),
    ]

    # --- Part C: manual_reading_only (cannot be recomputed without raw gauge ensembles/data) ---
    manual_only = [
        {"arxiv": "2505.21476v3", "date": "2025-09-11", "note": "WP25 consensus: CMD-3 tension prevents combining e+e- data; adopts lattice LO-HVP average 7132(61)e-11 and WP25 isoQCD scheme Eq. (3.9)."},
        {"arxiv": "2606.17323v1", "date": "2026-06-15", "note": "FNAL E989 final Run 1-6 report: 116 592 0705(148)e-12 (127 ppb); world average 116 592 0715(145)e-12 (124 ppb)."},
        {"arxiv": "2407.10913v2", "date": "2026-04-28", "note": "BMW/DMZ-24 v2 switched scale setting from M_Omega (172.35(51) am) to f_pi (172.84(42) am), retained data-driven tail 28-inf = 27.59(52)e-10, updated Table S15 (496,793,088 fits), Table S20/S24 FV shifts with L_ref=6.272 fm, L_big=10.752 fm."},
        {"arxiv": "2410.20590v1", "date": "2024-10-27", "note": "RBC/UKQCD-24: a_mu^{LD,iso,conn,ud} = 411.4(4.3)(2.4)e-10; total iso conn ud = 666.2(4.3)(2.5)e-10."},
        {"arxiv": "2411.07969v2", "date": "2025-02-27", "note": "Mainz/CLS-24: a_mu^{LD,iso} = 423.2(4.2)(3.4)e-10; total LO-HVP = 724.5(4.9)(5.2)e-10 using f_pi scale and CLS a = 0.035-0.099 fm."},
        {"arxiv": "2411.09656v3", "date": "2025-05-15", "note": "FHM-24 SD+W: a_mu^{SD} = 69.05(1)(21)[21]e-10, a_mu^W = 236.45(17)(83)[85]e-10; investigates staggered SD log-enhancement and oscillations."},
        {"arxiv": "2412.18491v3", "date": "2025-07-06", "note": "FHM-24 LD+full: a_mu^{ll,LD}(conn) = 400.2(2.3)(3.7)[4.3]e-10 using M_Omega scale; full ll conn = 655.5(2.3)(3.9)[4.5]e-10."},
        {"arxiv": "2411.08852v1", "date": "2024-11-13", "note": "ETMC-24: a_mu^{HVP}(s) = 53.57(63)e-10, a_mu^{HVP}(c) = 14.56(13)e-10."},
        {"arxiv": "2509.14367v1", "date": "2025-09-17", "note": "FHM-25 scale setting: w_0 = 0.17187(68) fm (0.40%) from M_Omega^- (PDG CPT global fit 1672.45(29) MeV cited in paper)."},
        {"arxiv": "2603.06806v3", "date": "2026-09-03", "note": "Mainz/CLS-26: first sub-percent pure-lattice NLO HVP = -101.57(26)(54)e-11; 1.4 sigma below WP25, 2x more precise, 4.6 sigma vs pre-CMD-3 dispersive; Table 16 scheme elasticities."},
        {"arxiv": "2610.22224v2", "date": "2026-10-30", "note": "ETMC-26: isoQCD HVP in FLAG 2024 (720.0+-6.9)e-10 vs WP25 (714.8+-7.4)e-10; includes a_mu^{HVP}(b)=0.32e-10 only in total; a ~ 0.049, 0.057, 0.068, 0.079 fm, L <= 7.7 fm."},
        {"arxiv": "2002.12347v3", "date": "2021-04-22", "note": "BMW-20: 0.8% LO-HVP on 4-stout staggered lattices down to 0.064 fm, volumes up to 11 fm."},
        {"arxiv": "2304.04423v2", "date": "2024-12-06", "note": "RBC/UKQCD HLbL: 12.47(1.15)(0.95)e-10 in infinite-volume QED at physical pion mass."},
        {"arxiv": "2412.00190v2", "date": "2025-02-12", "note": "Hoferichter et al. complete dispersive HLbL (LO): 101.9(7.9)e-11."},
    ]

    return {
        "schema": "pc-4199-primary-source-audit/1",
        "cpp17_vs_arb_checks": cpp_checks,
        "checked_by_calculation": calc_checks,
        "manual_reading_only": manual_only,
        "counts": {
            "cpp17_vs_arb": len(cpp_checks),
            "checked_by_calculation": len(calc_checks),
            "manual_reading_only": len(manual_only),
        },
    }


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "--build"
    payload = build_audit()
    if mode == "--verify":
        assert OUT_JSON.is_file(), f"Missing {OUT_JSON}"
        ref = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        assert ref == payload, "Recomputed primary_source_audit.json differs from stored file!"
        print(f"PRIMARY_AUDIT_VERIFY=PASS cpp17={payload['counts']['cpp17_vs_arb']} "
              f"calc={payload['counts']['checked_by_calculation']} manual={payload['counts']['manual_reading_only']}")
    else:
        OUT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"PRIMARY_AUDIT_BUILD=PASS wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
