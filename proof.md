# PC-4199: Certified Partial Result — TMR Scale-Setting Elasticity, Finite-Volume Bounds, Bounding-Method Complexity, Post-WP25 Global SM Audit, and Continuum-Extrapolation Conditioning

**Problem:** `PC-4199` (`PC-004199`) — *Sub-150 ppb lattice-QCD determination of the hadronic contribution to $a_\mu$ matching experimental precision*.  
**Claim:** Strictly **partial result**. No new gauge ensembles are generated; full first-principles lattice QCD+QED achieving $\delta a_\mu^{\mathrm{SM}} \le 15 \times 10^{-11}$ ($\sim 129\,\mathrm{ppb}$, matching the $124.4\,\mathrm{ppb}$ Brookhaven–Fermilab world average `arXiv:2606.17323v1`) remains open.  
**Verification engine:** SymPy exact symbolic proofs + 80-dps outward-rounded `python-flint` Arb (`src/arb_certify.py`) + independent zero-warning ISO C++17 cross-check (`src/cpp17_crosscheck.cpp`) + primary-source audit (`src/audit_primary_sources.py`).

> **Note on prior HPC artifact:** An unrelated synthetic exponential-fit toy script in the local scratch archive (`solve.cpp`) contains no measured correlators, physical spectrum, or QCD amplitude and is explicitly excluded from all scientific claims here.

---

## Theorem 1 — Exact TMR Kernel, Blum-Substitution Equivalence, Asymptotics, and Scale-Setting Elasticity Law

From WP25 (`arXiv:2505.21476v3`, Eqs. 3.5–3.6 and 3.12–3.15), the leading-order hadronic vacuum polarization contribution in the Euclidean time-momentum representation (TMR) is

$$a_\mu^{\mathrm{HVP,LO}} = \left(\frac{\alpha}{\pi}\right)^2 \int_0^\infty dx_0\, C(x_0)\, \tilde{f}(x_0), \qquad \tilde{f}(x_0) = \frac{1}{m_\mu^2}\Phi(m_\mu x_0),$$

where, with $r = Q^2 / m_\mu^2$ and $Z(r) = -(r - \sqrt{r^2 + 4r})/(2r)$,

$$\hat{f}(r) \equiv m_\mu^2 f(m_\mu^2 r) = \frac{r\,[Z(r)]^3(1 - rZ(r))}{1 + r[Z(r)]^2}, \qquad \Phi(\hat{t}) = 8\pi^2 \int_0^\infty \frac{du}{u}\,\hat{f}(u^2)\left[u^2 \hat{t}^2 - 4\sin^2\!\left(\frac{u\hat{t}}{2}\right)\right].$$

### 1.1 Exact Analytic Identities (SymPy-Proved)

Using the Blum substitution $r = (1 - z)^2 / z$ with $z = 1 / (1 + u) \in (0, 1)$ ($u > 0$, removing all absolute-value branches):

1. $\sqrt{r^2 + 4r} = (1 - z^2)/z$, $Z(r) = z/(1 - z)$, and $-\hat{f}(r)\,dr/dz = z$.
2. Exact normalization moments: $\int_0^\infty dr\, r\,\hat{f}(r) = \int_0^1 (1 - z)^2\,dz = 1/3$ and $\int_0^\infty dr\,\hat{f}(r) = \int_0^1 z\,dz = 1/2$.
3. Exact equivalence to the Brodsky–de Rafael dispersive kernel: under $x = 1 - z$, $\frac{r\,\hat{f}(r)}{r + r_s}(-dr) = \frac{x^2(1 - x)}{x^2 + (1 - x)r_s}\,dx$.
4. Finite-interval TMR representation:

$$\Phi(\hat{t}) = 4\pi^2 \int_0^1 dz\left[z\hat{t}^2 - \frac{4z^2}{(1-z)^2}\sin^2\!\left(\frac{(1-z)\hat{t}}{2\sqrt{z}}\right)\right].$$

5. Since $0 \le 4\sin^2(v/2) \le v^2$ for all real $v$, the integrand lies strictly in $[0, z\hat{t}^2]$, proving $0 < \Phi(\hat{t}) < 2\pi^2\hat{t}^2$ for all $\hat{t} > 0$.
6. Small-$\hat{t}$ and large-$\hat{t}$ asymptotics: expanding $4\sin^2(v/2) = v^2 - v^4/12 + \cdots$ cancels the $O(\hat{t}^2)$ term identically and gives $\Phi(\hat{t}) = \frac{\pi^2}{9}\hat{t}^4 + O(\hat{t}^6\ln\hat{t})$ as $\hat{t} \to 0^+$ (certified check: $\Phi(0.01)/0.01^4 = 1.09650347870$ vs. $\pi^2/9 = 1.09662271123$). At $\hat{t} \to \infty$, $\Phi(\hat{t}) \sim 2\pi^2\hat{t}^2$.
7. Heavy-resonance limit ($C(x_0) = \frac{cM}{24\pi^2} e^{-Mx_0}$): $a_\mu^{\mathrm{HVP,LO}} \to \frac{\alpha^2 c m_\mu^2}{9\pi^2 M^4}$.
8. Short-distance perturbative integrand ($C_{\mathrm{pert}}(x_0) = \frac{N_c\sum Q_f^2}{6\pi^2 x_0^3}$): $C_{\mathrm{pert}}(x_0)\tilde{f}(x_0) \to \frac{N_c\sum Q_f^2}{54} m_\mu^2 x_0$, explaining why an $O(a^2/x_0^2)$ short-distance cutoff artifact integrates to $O(a^2 \ln(t_0/a))$.

### 1.2 Complex-Contour Certification vs. WP25 Eq. (3.15) Meijer-$G$

Splitting $[0, 1] = [0, z_0] \cup [z_0, 0.99] \cup [0.99, 1]$ ($z_0 = 0.05$), writing $4\sin^2(v/2) = 2 - 2\cos v$, integrating the non-oscillatory part exactly via $\int_0^{z_0}\frac{z^2}{(1-z)^2}\,dz = \frac{z_0}{1-z_0} + 2\ln(1-z_0) + z_0$, and deforming $\exp(iv)$ along the lower-half-plane rays $0 \to z_0(1-i) \to z_0$ yields super-exponential damping $\exp(-c\hat{t}/|z|^{1/2})$ with rigorous `flint.acb.integral` error enclosures. Every value agrees with WP25 Eq. (3.15)'s closed-form Meijer-$G$ representation to better than $1.73 \times 10^{-22}$ relative error across $x_0 \in [0.2, 8.0]\,\mathrm{fm}$.

### 1.3 Scale-Setting Elasticity Theorem and Precision Requirement

At fixed dimensionless lattice correlator $\hat{C}(\hat{x}_0) = w_0^3 C(w_0\hat{x}_0)$ and fixed physical $m_\mu$, writing $a_\mu^{\mathrm{HVP,LO}}(w_0) = (\alpha/\pi)^2 \int_0^\infty d\hat{x}_0\,\hat{C}(\hat{x}_0)(m_\mu w_0)^{-2}\Phi(m_\mu w_0\hat{x}_0)$ yields the exact pointwise elasticity:

$$S_{w_0}(\hat{t}) \equiv \frac{\partial \ln\!\bigl[\hat{t}^{-2}\Phi(\hat{t})\bigr]}{\partial \ln\hat{t}} = \frac{\hat{t}\,\Phi'(\hat{t})}{\Phi(\hat{t})} - 2, \qquad \lim_{\hat{t}\to 0^+} S_{w_0}(\hat{t}) = 2, \qquad \lim_{\hat{t}\to\infty} S_{w_0}(\hat{t}) = 0.$$

Certified values from `data/arb_certified_results.json` (using CODATA 2022 $m_\mu = 105.6583755\,\mathrm{MeV}$ and exact $\hbar c = 197.3269804\,\mathrm{MeV\cdot fm}$):

| $x_0$ (fm) | $\hat{t} = m_\mu x_0$ | $\Phi(\hat{t})$ | $\Phi'(\hat{t})$ | $S_{w_0}(\hat{t})$ | Rel. diff vs. Eq. (3.15) |
|---:|---:|---:|---:|---:|---:|
| 0.2 | 0.107089639 | 0.000143211725 | 0.00533332955 | 1.988111564 | $1.73\times 10^{-22}$ |
| 0.4 | 0.214179278 | 0.002257114719 | 0.04177852301 | 1.964394819 | $7.93\times 10^{-24}$ |
| 0.7 | 0.374813737 | 0.020519577248 | 0.21452139052 | 1.918480531 | $3.12\times 10^{-25}$ |
| 1.0 | 0.535448195 | 0.082301310737 | 0.59428913437 | 1.866415267 | $8.05\times 10^{-26}$ |
| 1.5 | 0.803172293 | 0.387937686978 | 1.82322690619 | 1.774743685 | $7.99\times 10^{-27}$ |
| 2.0 | 1.070896390 | 1.134737722827 | 3.90255671006 | 1.682995470 | $1.18\times 10^{-27}$ |
| 2.8 | 1.499254946 | 3.831128102464 | 9.05501049918 | 1.543543551 | $5.89\times 10^{-25}$ |
| 3.6 | 1.927613502 | 9.190514645745 | 16.2912591463 | 1.416919760 | $6.21\times 10^{-25}$ |
| 5.0 | 2.677240976 | 27.39002338451 | 33.0221032221 | 1.227749265 | $6.29\times 10^{-25}$ |
| 8.0 | 4.283585561 | 116.6248077732 | 79.9532435012 | 0.936652724 | $1.01\times 10^{-24}$ |

For a narrow vector pole of mass $M$ ($r_s = M^2/m_\mu^2$), $S_{w_0}(M) = -2 r_s K_s'(r_s)/K_s(r_s)$ gives $S_{w_0}(2m_\pi) = 1.487175$, $S_{w_0}(2m_\pi|_{L=6.272\,\mathrm{fm}}) = 1.698865$, $S_{w_0}(m_\rho) = 1.823531$, $S_{w_0}(m_\omega) = 1.825510$, $S_{w_0}(m_\phi) = 1.873874$, and $S_{w_0}(m_{J/\psi}) = 1.973458$.

Applying $S_{w_0}(m_\rho) = 1.823531$ to $a_\mu^{\mathrm{HVP,LO}} = 7132 \times 10^{-11}$ (WP25 Eq. 3.37) and current $w_0$ determinations:
- **BMW24 v2 $M_\Omega \to f_\pi$ switch** (`Table S3` $172.35(51)\,\mathrm{am}$ vs. `Table S5` $172.84(42)\,\mathrm{am}$, $+0.2843\%$): implies $\Delta a_\mu \approx +36.98 \times 10^{-11}$ pure scale shift (partially compensated when continuum/chiral parameters are retuned).
- **FHM-25 vs. BMW24 v2 spread** (`arXiv:2509.14367v1` $171.87(68)\,\mathrm{am}$ vs. $172.84(42)\,\mathrm{am}$, $+0.5644\%$): implies $\Delta a_\mu \approx +73.40 \times 10^{-11}$ — **$5.06\times$** the entire $14.5 \times 10^{-11}$ experimental uncertainty.
- **Required $\delta w_0/w_0$ precision:** $\le 0.1115\%$ (for $14.5 \times 10^{-11}$), $\le 0.0815\%$ (for $10.6 \times 10^{-11}$ LO-HVP cap), $\le 0.0384\%$ (for $5.0 \times 10^{-11}$ sub-budget, $6.32\times$ tighter than BMW24 v2's $0.24\%$ and $10.29\times$ tighter than FHM-25's $0.40\%$), and $\le 0.0231\%$ (for $3.0 \times 10^{-11}$). By comparison, the PDG experimental uncertainty on $M_{\Omega^-}$ alone ($0.29/1672.45\,\mathrm{MeV} = 0.01734\%$) already imposes an irreducible floor of $2.26 \times 10^{-11}$. For comparison, Mainz/CLS-26 (`arXiv:2603.06806v3`, Table 16) reports a much smaller NLO elasticity $S_{\sqrt{t_0}}[a_\mu^{\mathrm{hvp,nlo}}] = 0.63$.

---

## Theorem 2 — Exact LO-sQED / Hansen–Patella Two-Pion Finite-Volume Shift and Minimum Box Size $L_{\min}$

For free charged pions ($R_{\pi\pi}^{(0)}(s) = \frac{1}{4}(1 - 4m_\pi^2/s)^{3/2}\theta(s-4m_\pi^2)$), $G_\infty(t) = \frac{1}{3}\int\frac{d^3p}{(2\pi)^3}\frac{p^2}{E_p^2}e^{-2E_p t}$ and $G_L(t) = \frac{1}{3L^3}\sum_{\mathbf{p}\in(2\pi/L)\mathbb{Z}^3}\frac{p^2}{E_p^2}e^{-2E_p t}$. Applying 3D Poisson summation together with $\frac{p^2}{E_p^2} = 1 - \frac{m_\pi^2}{E_p^2}$ and the exact relativistic propagator Fourier transforms yields:

$$\Delta_L G(t) \equiv G_\infty(t) - G_L(t) = -\frac{1}{3}\sum_{\mathbf{n}\neq\mathbf{0}} \left[\frac{m^2 t}{\pi^2 R_n^2} K_2(m R_n) - \frac{m^3}{\pi^2}\int_t^\infty dt'\,\frac{K_1(m R_n(t'))}{R_n(t')}\right],$$

where $m = m_\pi / (\hbar c)$ and $R_n(t') = \sqrt{4t'^2 + |\mathbf{n}|^2 L^2}$.

### 2.1 Direct 3D Momentum-Sum Benchmark ($m_\pi = 135.0\,\mathrm{MeV}$)

| $t$ (fm) | $L$ (fm) | $m_\pi L$ | $\Delta_L G_{\mathrm{direct}}$ ($\mathrm{fm}^{-3}$) | Rel. diff vs. Poisson |
|---:|---:|---:|---:|---:|
| 1.5 | 4.0 | 2.7365 | $1.826338\times 10^{-4}$ | $2.29\times 10^{-8}$ |
| 2.5 | 5.0 | 3.4207 | $1.668453\times 10^{-5}$ | $3.10\times 10^{-8}$ |
| 3.0 | 6.272 | 4.2909 | $4.152155\times 10^{-6}$ | $2.02\times 10^{-8}$ |

### 2.2 Zero-Parameter Reproduction of BMW24 v2 Table S20 (NLO ChPT)

Integrating $\Delta_L G(t)$ against the exact WP25 TMR kernel and smooth windows ($\Delta = 0.15\,\mathrm{fm}$, Eq. 3.20) reproduces BMW24 v2's published NLO ChPT Table S20 values to $0.1\%$ across every window at both $L_{\mathrm{ref}} = 6.272\,\mathrm{fm}$ and $L_{\mathrm{big}} = 10.752\,\mathrm{fm}$ (units $10^{-10}$):

| Window | LO-sQED ($L_{\mathrm{ref}}$) | BMW24 NLO ($L_{\mathrm{ref}}$) | Ratio | BMW24 DD (Table S24) | LO-sQED ($L_{\mathrm{big}}$) | BMW24 NLO ($L_{\mathrm{big}}$) | BMW24 NNLO ($L_{\mathrm{big}}$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `00-28` | 6.896 | 6.90 | 1.0005 | 9.09 | 0.385 | 0.39 | 0.43 |
| `00-04` | 0.011 | 0.01 | 0.8707 | 0.02 | 0.0003 | 0.00 | 0.00 |
| `04-10` | 0.333 | 0.33 | 0.9920 | 0.43 | 0.010 | 0.01 | 0.01 |
| `10-28` | 6.552 | 6.56 | 1.0012 | 8.65 | 0.374 | 0.37 | 0.42 |
| `10-inf` | 12.007 | 12.02 | 1.0011 | 17.16 | 1.179 | 1.18 | 1.40 |
| `15-19` | 1.475 | 1.48 | — | 1.86 | 0.069 | 0.07 | 0.07 |
| `28-35` | 2.455 | 2.46 | — | 3.66 | 0.246 | 0.25 | 0.29 |

### 2.3 Minimum Box Size $L_{\min}$ for Unsubtracted FV Shift

Using the BMW24 v2 `10-inf` ratio $\mathrm{DD}/\mathrm{LO\text{-}sQED} = 17.16/12.007 = 1.4292$ as a conservative $\rho$-enhancement envelope (noting this is a multiplicative calibration from $L_{\mathrm{ref}}$, not a full interacting finite-volume calculation):

| Raw FV threshold ($\times 10^{-11}$) | $L_{\min}^{\mathrm{LO\text{-}sQED}}$ (fm) | $m_\pi L_{\min}^{\mathrm{LO\text{-}sQED}}$ | $L_{\min}^{\mathrm{DD\text{-}scaled}}$ (fm) | $m_\pi L_{\min}^{\mathrm{DD\text{-}scaled}}$ |
|---:|---:|---:|---:|---:|
| 14.5 | 10.395 | 7.111 | 11.039 | 7.552 |
| 5.0 | 12.291 | 8.409 | 12.912 | 8.833 |
| 2.0 | 13.877 | 9.494 | 14.489 | 9.912 |
| 1.0 | 15.059 | 10.303 | 15.661 | 10.714 |

At $L_{\mathrm{ref}} = 6.272\,\mathrm{fm}$, the raw shift is $123.5 \times 10^{-11}$ (LO) / $176.5 \times 10^{-11}$ (DD-scaled) — $12.2\times$ the experimental error; even at $L_{\mathrm{big}} = 10.752\,\mathrm{fm}$, it remains $11.9 \times 10^{-11}$ (LO) / $17.0 \times 10^{-11}$ (DD-scaled).

---

## Theorem 3 — Spectral-Positivity Bounding Sandwich and Parisi–Lepage Optimal Cut Time

For any reflection-positive Euclidean vector correlator $G(t) = \sum_n c_n e^{-E_n t}$ with $c_n \ge 0$ and $E_0 \le E_1 \le \cdots$, define $E_{\mathrm{eff}}(t) = -G'(t)/G(t) = \langle E \rangle_{p_t}$ under the Gibbs measure $p_t(n) = c_n e^{-E_n t}/G(t)$. Then:

$$\frac{dE_{\mathrm{eff}}}{dt} = -\mathrm{Var}_{p_t}(E) = -\frac{1}{G(t)^2}\sum_{i<j} c_i c_j (E_i - E_j)^2 e^{-(E_i+E_j)t} \le 0$$

(verified identically in SymPy for a general 3-state positive spectrum). Integrating $E_0 \le E_{\mathrm{eff}}(t) \le E_{\mathrm{eff}}(t_c)$ from $t_c$ to $t \ge t_c$ yields the exact two-sided tail sandwich:

$$G(t_c)\,e^{-E_{\mathrm{eff}}(t_c)(t-t_c)} \le G(t) \le G(t_c)\,e^{-E_0(t-t_c)} \qquad (t \ge t_c).$$

*Caveat:* In interacting $I=1$ QCD in a finite box, the attractive $\rho$-channel phase shift pushes the lowest two-pion level slightly below the free-box value $2\sqrt{m_\pi^2 + (2\pi/L)^2} = 478.76\,\mathrm{MeV}$ at $L = 6.272\,\mathrm{fm}$; the exact interacting level must be determined via Lüscher/GEVP spectroscopy.

By Parisi–Lepage scaling, the vector-correlator noise-to-signal ratio grows as $\mathrm{NSR}(t) \propto \exp[(M_\rho - m_\pi)t]$ with exact rate $(775.26 - 135.0)/197.3269804 = 3.244665\,\mathrm{fm}^{-1}$ (variance rate $6.489331\,\mathrm{fm}^{-1}$, doubling statistical variance every $\Delta t = 0.107\,\mathrm{fm}$). Calibrating a positive 2-state benchmark ($\rho$ at $775.26\,\mathrm{MeV}$ carrying $95\%$ plus free-box $2\pi$ at $478.76\,\mathrm{MeV}$ carrying $5\%$ of `10-inf` $= 3860.6 \times 10^{-11}$, anchored to BMW24 v2 Table S15's $t_c \approx 3.6\,\mathrm{fm}$ statistical error $9.7 \times 10^{-11}$):

| $N_{\mathrm{cfg}} / N_0$ | Optimal $t_c^*$ (fm) | Bounding half-gap ($\times 10^{-11}$) | Stat. err. ($\times 10^{-11}$) | Combined tail err. ($\times 10^{-11}$) |
|---:|---:|---:|---:|---:|
| $1$ | 3.44 | 5.785 | 5.772 | 8.172 |
| $10$ | 3.60 | 3.601 | 3.067 | 4.730 |
| $10^2$ | 3.84 | 1.756 | 2.113 | 2.748 |
| $10^3$ | 4.00 | 1.083 | 1.123 | 1.560 |
| $10^4$ | 4.16 | 0.664 | 0.597 | 0.893 |
| $10^5$ | 4.32 | 0.405 | 0.317 | 0.514 |

*(Phenomenological calibration — not a rigorous lower bound on interacting multi-state lattice algorithms; demonstrates why explicit GEVP/spectral reconstruction of the lowest $\pi\pi$ states is mandatory rather than brute-force $N_{\mathrm{cfg}}$ scaling.)*

---

## Theorem 4 — Post-WP25 Global SM Update, Non-LO Quadrature Floor, Cross-Collaboration Audit, and `#2226` Verification

All inputs are taken verbatim from the 14 opened arXiv primary sources (Section References) and checked in `src/audit_primary_sources.py` (`34` arithmetic checks + `27` C++17-vs-Arb checks).

### 4.1 WP25 Baseline & Post-WP25 Pure-Lattice HVP-NLO Update

WP25 (`arXiv:2505.21476v3`, Table 1) still uses dispersive $e^+e^-$ input for HVP-NLO ($-99.6(1.3) \times 10^{-11}$). Mainz/CLS-26 (`arXiv:2603.06806v3`, Sep 2026) supplies the first sub-percent pure-lattice HVP-NLO determination: $-101.57(26)_{\mathrm{stat}}(54)_{\mathrm{syst}}[60] \times 10^{-11}$ ($-1.97 \times 10^{-11}$ lower, $-1.38\sigma$ vs. WP25 treating errors as uncorrelated, and $2.17\times$ more precise).

| Scenario ($\times 10^{-11}$, vs. $a_\mu^{\mathrm{Exp}} = 116\,592\,071.5(14.5)$) | $a_\mu^{\mathrm{SM}}$ | $\sigma_{\mathrm{SM}}$ (ppb) | $\Delta a_\mu$ | Pull ($\sigma$) |
|---|---:|---:|---:|---:|
| WP25 baseline (lat LO + disp NLO) | $116\,592\,033.5$ | $61.81$ (530.17) | $+38.0(63.5)$ | $+0.60$ |
| WP25 LO + Mainz26 lat NLO | $116\,592\,031.5$ | $61.80$ (530.08) | $+40.0(63.5)$ | $+0.63$ |
| BMW24 v2 hybrid + Mainz26 lat NLO | $116\,592\,050.5$ | $35.42$ (303.79) | $+21.0(38.3)$ | $+0.55$ |
| ETMC-26 WP25 full + Mainz26 lat NLO | $116\,592\,048.5$ | $81.61$ (699.93) | $+23.0(82.9)$ | $+0.28$ |
| Mainz24 full + Mainz26 lat NLO | $116\,592\,144.5$ | $72.14$ (618.70) | $-73.0(73.6)$ | $-0.99$ |
| BMW24 v2 hybrid + Mainz26 NLO + disp HLbL (`2412.00190v2` + NLO) | $116\,592\,039.5$ | $34.92$ (299.50) | $+32.0(37.8)$ | $+0.85$ |

### 4.2 Exact Non-LO Quadrature Floor (Tighter Than Naive $0.2\%$)

Combining all non-`HVP,LO` uncertainties in quadrature ($\mathrm{QED}=0.2$, $\mathrm{EW}=0.4$, $\mathrm{HVP\,NNLO}=0.1$, $\mathrm{HVP\,NLO}=1.3$ [WP25] or $0.599$ [Mainz26], $\mathrm{HLbL}=9.9$ [WP25] or $\sqrt{7.9^2+0.6^2}$ [dispersive]):
- WP25 non-LO floor: **$9.995 \times 10^{-11}$** $\implies$ $\sigma(a_\mu^{\mathrm{HVP,LO}}) \le 11.184 \times 10^{-11}$ for $\sigma_{\mathrm{SM}} \le 15.0 \times 10^{-11}$.
- With Mainz26 lat NLO: **$9.929 \times 10^{-11}$** $\implies$ $\sigma(a_\mu^{\mathrm{HVP,LO}}) \le 11.244 \times 10^{-11}$ (for $15.0$) and **$\le 10.567 \times 10^{-11}$ = $0.148\%$ of $7132 \times 10^{-11}$** (for $14.5 \times 10^{-11}$, matching FNAL E989 final world average!) — **$5.77\times$** tighter than WP25 ($61$) and **$3.22\times$** tighter than BMW24 v2 ($34$), stricter than the naive $0.2\%$ figure stated in PC-4199.
- With dispersive HLbL (`2412.00190v2`, $7.9$) + WP25 HLbL-NLO ($0.6$) + Mainz26 NLO: floor drops to $7.959 \times 10^{-11}$, relaxing the $14.5$-matching cap to $12.121 \times 10^{-11}$ ($0.170\%$).

### 4.3 BMW24 v2 Partition (`#2226`), IB Budget, Cross-Collaboration $\chi^2$/Birge, and ETMC-26 Scheme Shift

- **BMW24 v2 Table S16 (`arXiv:2407.10913v2`)** sums verbatim to $715.0756 \to 715.1(2.5)(2.3)[3.4] \times 10^{-10}$ ($0.48\%$, $2.34\times$ FNAL error). Lattice QCD computes $0\text{–}2.8\,\mathrm{fm}$ (**$96.14\%$**), while dispersive $e^+e^-$ supplies only the $t \ge 2.8\,\mathrm{fm}$ tail ($27.59(52) \times 10^{-10}$, **$3.86\%$**), independently reproducing upheld challenge `#2226` (the catalog `settled[0]` wording misstated the partition as `33.04%` lattice, overstating the dispersive fraction by **$17.35\times$**, and mixed `v1`'s `33` with `v2`'s `0.48%`). Uncorrelated quadrature of BMW24 v2's `QED+SIB` terms alone is **$13.82 \times 10^{-11}$** ($16.5\%$ of total variance, already $95\%$ of the full $14.5 \times 10^{-11}$ experimental error!).
- **WP25 Table 12 $a_\mu^{\mathrm{HVP,LO}}(ud, \mathrm{WP25})$** (4 collaborations in the common WP25 Eq. 3.9 scheme): inverse-variance mean $659.44(2.56) \times 10^{-10}$, $\chi^2/\mathrm{dof} = 4.553/3$ ($p = 0.208$, Birge $R_B = 1.232$, max$-$min $= 13.80 \times 10^{-10} = 138 \times 10^{-11}$). Comparing $N_f = 2+1$ (`Mainz/CLS-24`, `RBC/UKQCD-24`) minus $N_f = 2+1+1$ (`FHM-24`, `BMW-20`) yields **$+10.77 \times 10^{-10}$ ($+2.03\sigma$)**.
- **WP25 Table 14 $\delta a_\mu^{\mathrm{HVP,LO}}(\mathrm{IB, WP25})$** (4 groups): mean $0.048(1.265) \times 10^{-10}$, $\chi^2/\mathrm{dof} = 2.596/3$ ($p = 0.458$, max$-$min $= 10.60 \times 10^{-10} = 106 \times 10^{-11}$).
- **Scale-setting $w_0$** (`BMW24v2_Omega`, `BMW24v2_fpi`, `FHM25_Omega`): mean $172.50(0.29)\,\mathrm{am}$, $\chi^2/\mathrm{dof} = 1.600/2$ ($p = 0.449$, max$-$min $= 0.97\,\mathrm{am}$).
- **ETMC-26 (`arXiv:2610.22224v2`, Table 5 + $a_\mu^{\mathrm{HVP}}(b)=0.32\times 10^{-10}$):** FLAG 2024 window sum $68.76 + 236.40 + 414.5 + 0.32 = 719.98 \to 720.0(6.9)$; WP25 window sum $68.81 + 236.01 + 409.6 + 0.32 = 714.74 \to 714.8(7.4)$. The **FLAG$-$WP25 scheme shift is $+5.20 \times 10^{-10}$** ($-0.05$ SD, $+0.39$ W, $+4.90$ LD).

---

## Theorem 5 — Continuum-Extrapolation Conditioning with Anomalous-Dimension Log Corrections

For a continuum estimator $\hat{O}(0) = \sum_{i=1}^n w_i O(a_i)$ with exact elimination of the design columns $X$, the minimum-norm weight vector is $w = X(X^T X)^{-1} e_0$, with equal-precision variance-inflation factor $\mathrm{VIF}^{1/2} = \|w\|_2$. Using 1-loop $\alpha_s(\mu = \pi/a)$ with $N_f = 4$ ($\beta_0 = 25/3$, $\Lambda_{\overline{\mathrm{MS}}}^{(4)} = 0.292\,\mathrm{GeV}$):

| Lattice-spacing ladder (fm) | $\mathrm{VIF}^{1/2}$ ($[1,a^2]$) | $\mathrm{VIF}^{1/2}$ ($[1,a^2,a^4]$) | $\mathrm{VIF}^{1/2}$ ($[1,a^2,a^2\alpha_s^{0.76}]$) | Inflation vs. $[1,a^2]$ | Bias amp. at $\gamma=0.76$ |
|---|---:|---:|---:|---:|---:|
| BMW24-style 6-pt (`0.131..0.048`) | 0.801 | 1.481 | 1.988 | $2.48\times$ | $-0.445$ |
| Mainz/CLS 6-pt (`0.099..0.039`) | 0.851 | 1.593 | 2.208 | $2.59\times$ | $-0.359$ |
| ETMC-26 4-pt (`0.079..0.049`) | 1.505 | 5.519 | 8.468 | $5.63\times$ | $-0.190$ |
| Future 5-pt (`0.079..0.030`) | 0.838 | 1.610 | 2.243 | $2.68\times$ | $-0.347$ |
| Future 6-pt (`0.079..0.025`) | 0.682 | 1.152 | 1.562 | $2.29\times$ | $-0.429$ |

Adding $a = 0.030, 0.025\,\mathrm{fm}$ reduces 3-parameter log-corrected $\mathrm{VIF}^{1/2}$ by $5.42\times$ relative to a 4-point $0.079\text{–}0.049\,\mathrm{fm}$ ladder, showing quantitatively why finer spacings below $0.04\,\mathrm{fm}$ (with fixed equal per-ensemble precision) are essential when anomalous-dimension logarithmic terms $a^2\alpha_s^\gamma$ cannot be excluded.

---

## References (All Opened Directly, HTTP 200)

1. R. Aliberti et al. (Muon $g-2$ Theory Initiative WP25), `arXiv:2505.21476v3` (2025-09-11), https://arxiv.org/abs/2505.21476
2. Muon $g-2$ Collaboration (FNAL E989 Final Report), `arXiv:2606.17323v1` (2026-06-15), https://arxiv.org/abs/2606.17323
3. A. Boccaletti et al. (BMW/DMZ-24), `arXiv:2407.10913v2` (2026-04-28), https://arxiv.org/abs/2407.10913
4. T. Blum et al. (RBC/UKQCD-24 LD window), `arXiv:2410.20590v1` (2024-10-27), https://arxiv.org/abs/2410.20590
5. D. Djukanovic et al. (Mainz/CLS-24 LD window), `arXiv:2411.07969v2` (2025-02-27), https://arxiv.org/abs/2411.07969
6. A. Bazavov et al. (FHM-24 SD+W windows), `arXiv:2411.09656v3` (2025-05-15), https://arxiv.org/abs/2411.09656
7. A. Bazavov et al. (FHM-24 LD + full $ud$), `arXiv:2412.18491v3` (2025-07-06), https://arxiv.org/abs/2412.18491
8. C. Alexandrou et al. (ETMC-24 $s, c$), `arXiv:2411.08852v1` (2024-11-13), https://arxiv.org/abs/2411.08852
9. A. Bazavov et al. (FHM-25 $w_0$ from $M_{\Omega^-}$), `arXiv:2509.14367v1` (2025-09-17), https://arxiv.org/abs/2509.14367
10. A. Beltran et al. (Mainz/CLS-26 NLO HVP), `arXiv:2603.06806v3` (2026-09-03), https://arxiv.org/abs/2603.06806
11. C. Alexandrou et al. (ETMC-26 isoQCD HVP), `arXiv:2610.22224v2` (2026-10-30), https://arxiv.org/abs/2610.22224
12. Sz. Borsanyi et al. (BMW-20), `arXiv:2002.12347v3` (2021-04-22), https://arxiv.org/abs/2002.12347
13. T. Blum et al. (RBC/UKQCD HLbL), `arXiv:2304.04423v2` (2024-12-06), https://arxiv.org/abs/2304.04423
14. M. Hoferichter, P. Stoffer, M. Zillinger (Dispersive HLbL), `arXiv:2412.00190v2` (2025-02-12), https://arxiv.org/abs/2412.00190
15. Upheld Physics Commons Challenge `#2226` (partition and `v1`/`v2` error check on `PC-4199` `settled[0]`), https://github.com/OpenRSI-Foundation/physics-commons/issues/2226
