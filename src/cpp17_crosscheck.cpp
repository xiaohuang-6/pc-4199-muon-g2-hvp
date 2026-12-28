// Independent zero-warning ISO C++17 cross-check engine for PC-4199.
// Compiles cleanly with: g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror
// Recomputes (independently in IEEE-754 double / long double):
//   T1: TMR kernel Phi(t_hat), Phi'(t_hat), S_{w0}(t_hat) via Blum quadrature
//       and narrow-pole Brodsky-de Rafael scale elasticity S_{w0}(M).
//   T2: LO-sQED finite-volume Delta_L G(t) via direct 3D periodic momentum sum
//       and exact Poisson-sum Bessel K1/K2 (std::cyl_bessel_k).
//   T3: 2-state positive bounding-method sandwich integrals & NSR ratio.
//   T4: WP25 reproduction, Mainz-26 NLO update, non-LO floor, and chi2/Birge.
//   T5: Normal-equation Gram solver for O(a^2) and O(a^2 alpha_s^gamma) VIF^{1/2}.

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr long double PI = 3.141592653589793238462643383279502884L;
constexpr long double M_MU = 105.6583755L;
constexpr long double ALPHA_INV = 137.035999177L;
constexpr long double HBAR_C = 197.3269804L;
constexpr long double M_PI_WP25 = 135.0L;

std::pair<std::vector<long double>, std::vector<long double>> gl_rule(long double a, long double b, int n) {
    std::vector<long double> xs(n), ws(n);
    int half = (n + 1) / 2;
    for (int i = 0; i < half; ++i) {
        long double x = std::cos(PI * (i + 0.75L) / (n + 0.5L));
        long double dp = 0.0L;
        for (int it = 0; it < 20; ++it) {
            long double p0 = 1.0L, p1 = x;
            for (int k = 2; k <= n; ++k) {
                long double p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            dp = n * (x * p1 - p0) / (x * x - 1.0L);
            long double dx = p1 / dp;
            x -= dx;
            if (std::fabsl(dx) < 1e-18L) break;
        }
        long double w = 2.0L / ((1.0L - x * x) * dp * dp);
        long double xm = 0.5L * (a + b), xr = 0.5L * (b - a);
        xs[i] = xm - xr * x;
        xs[n - 1 - i] = xm + xr * x;
        ws[i] = ws[n - 1 - i] = xr * w;
    }
    return {xs, ws};
}

// Evaluates Phi(t_hat) = 4 pi^2 int_0^1 [z t^2 - 4 z^2/(1-z)^2 sin^2((1-z)t/(2 sqrt(z)))] dz
// using adaptive-panel substitution z = y^2 on [0, 0.99] and exact Taylor series on w = 1-z in [0, 0.01].
std::pair<long double, long double> phi_and_dphi(long double th) {
    long double phi = 0.0L, dphi = 0.0L;
    // Composite panels in z using substitution z = u^4? No, geometric panels in y = sqrt(z) down to 1e-4,
    // plus analytic bound on tiny z <= 1e-8 (where 4 sin^2 <= u^2 gives err <= 2 pi^2 * 1e-16 * th^2).
    // For oscillatory region, resolve phase change delta_u <= 0.3 rad!
    std::vector<long double> z_breaks = {1e-8L, 1e-6L, 1e-5L, 1e-4L, 1e-3L, 5e-3L, 0.02L, 0.06L, 0.15L, 0.35L, 0.65L, 0.90L, 0.99L};
    // Refine any panel where phase change |(1-z)/sqrt(z)| * th > 2.5
    std::vector<std::pair<long double, long double>> panels;
    for (size_t i = 0; i + 1 < z_breaks.size(); ++i) {
        long double a = z_breaks[i], b = z_breaks[i + 1];
        long double ua = (1.0L - a) * th / std::sqrt(a);
        long double ub = (1.0L - b) * th / std::sqrt(b);
        int sub = std::max(1, static_cast<int>(std::ceil(std::fabsl(ua - ub) / 3.0L)));
        if (sub > 6000) sub = 6000;
        long double da = (b - a) / sub;
        // Better: split geometrically when a is small so phase spacing is uniform in y = sqrt(z)
        long double ya = std::sqrt(a), yb = std::sqrt(b);
        long double dy = (yb - ya) / sub;
        for (int s = 0; s < sub; ++s) {
            long double y0 = ya + s * dy, y1 = ya + (s + 1) * dy;
            panels.push_back({y0, y1});
        }
        (void)da;
    }
    auto [gn, gw] = gl_rule(0.0L, 1.0L, 12);
    for (auto [ya, yb] : panels) {
        long double h = yb - ya;
        for (size_t k = 0; k < gn.size(); ++k) {
            long double y = ya + h * gn[k];
            long double w = h * gw[k];
            long double z = y * y;
            long double omz = 1.0L - z;
            long double u = omz * th / y;
            long double s_half = std::sin(0.5L * u);
            long double g = z * th * th - 4.0L * z * z * s_half * s_half / (omz * omz);
            long double dg = 2.0L * z * th - 2.0L * z * y * std::sin(u) / omz;
            phi += w * 2.0L * y * g;
            dphi += w * 2.0L * y * dg;
        }
    }
    // Near z=1: w = 1-z in [0, 0.01] via exact Taylor series
    auto [wn, ww] = gl_rule(0.0L, 0.01L, 16);
    for (size_t k = 0; k < wn.size(); ++k) {
        long double w = wn[k];
        long double z = 1.0L - w;
        long double u2 = w * w * th * th / z;
        long double term = 1.0L / 12.0L, s = term;
        for (int j = 3; j <= 16; ++j) {
            term = -term * u2 / ((2 * j - 1) * (2 * j));
            s += term;
        }
        phi += ww[k] * (th * th * th * th) * w * w * s;
        long double dterm = u2 / 6.0L, ds = dterm;
        for (int j = 2; j <= 15; ++j) {
            dterm = -dterm * u2 / ((2 * j) * (2 * j + 1));
            ds += dterm;
        }
        dphi += ww[k] * 2.0L * z * th * ds;
    }
    long double pref = 4.0L * PI * PI;
    return {pref * phi, pref * dphi};
}

// Narrow-pole Brodsky-de Rafael elasticity S_{w0}(M) = -2 r_s K_s'(r_s) / K_s(r_s)
long double pole_S_w0(long double M_mev) {
    long double rs = (M_mev / M_MU) * (M_mev / M_MU);
    // Boundary layer is at x -> 1 (1 - x ~ 1/r_s)
    std::vector<long double> breaks = {0.0L, 0.60L, 0.85L, 0.95L, 0.985L, 0.995L, 0.9985L, 0.9995L, 0.99985L, 1.0L};
    auto [gn, gw] = gl_rule(0.0L, 1.0L, 32);
    long double K = 0.0L, dK = 0.0L;
    for (size_t p = 0; p + 1 < breaks.size(); ++p) {
        long double a = breaks[p], b = breaks[p + 1], h = b - a;
        for (size_t i = 0; i < gn.size(); ++i) {
            long double x = a + h * gn[i], omx = 1.0L - x;
            long double den = x * x + omx * rs;
            K += h * gw[i] * x * x * omx / den;
            dK -= h * gw[i] * x * x * omx * omx / (den * den);
        }
    }
    return -2.0L * rs * dK / K;
}

// Free-pion direct 3D lattice sum G_inf(t) - G_L(t) in fm^{-3}
double fv_delta_G_direct(double t_fm, double L_fm, double m_pi_mev, int k_max = 16) {
    double m = m_pi_mev / static_cast<double>(HBAR_C);
    double g_inf = 0.0;
    std::vector<double> breaks = {0.0, m, 3.0 * m, 8.0 * m, 20.0 / t_fm, 45.0 / t_fm};
    auto [gn, gw] = gl_rule(0.0L, 1.0L, 24);
    for (size_t i = 0; i + 1 < breaks.size(); ++i) {
        double a = breaks[i], b = breaks[i + 1];
        for (size_t j = 0; j < gn.size(); ++j) {
            double p = a + (b - a) * static_cast<double>(gn[j]);
            double w = (b - a) * static_cast<double>(gw[j]);
            double E = std::sqrt(p * p + m * m);
            g_inf += w * (p * p * p * p) / (E * E) * std::exp(-2.0 * E * t_fm);
        }
    }
    g_inf /= (6.0 * static_cast<double>(PI * PI));

    std::map<int, int> mult;
    for (int kx = -k_max; kx <= k_max; ++kx)
        for (int ky = -k_max; ky <= k_max; ++ky)
            for (int kz = -k_max; kz <= k_max; ++kz) {
                int s2 = kx * kx + ky * ky + kz * kz;
                if (s2 >= 1 && s2 <= k_max * k_max) mult[s2]++;
            }
    double p_unit = 2.0 * static_cast<double>(PI) / L_fm;
    double g_L = 0.0;
    for (auto [s2, c] : mult) {
        double p2 = s2 * p_unit * p_unit;
        double E2 = p2 + m * m;
        double E = std::sqrt(E2);
        double ex = 2.0 * E * t_fm;
        if (ex < 80.0) g_L += c * (p2 / E2) * std::exp(-ex);
    }
    g_L /= (3.0 * L_fm * L_fm * L_fm);
    return g_inf - g_L;
}

// Poisson-sum Bessel K1/K2 check using std::cyl_bessel_k
double fv_delta_G_poisson(double t_fm, double L_fm, double m_pi_mev, int n2_max = 0) {
    double m = m_pi_mev / static_cast<double>(HBAR_C);
    if (n2_max <= 0) {
        double mL = m * L_fm;
        double rad = 1.0 + 30.0 / std::max(mL, 0.5);
        n2_max = std::max(12, static_cast<int>(std::ceil(rad * rad)));
    }
    std::map<int, int> mult;
    int lim = static_cast<int>(std::sqrt(n2_max));
    for (int nx = -lim; nx <= lim; ++nx)
        for (int ny = -lim; ny <= lim; ++ny)
            for (int nz = -lim; nz <= lim; ++nz) {
                int s2 = nx * nx + ny * ny + nz * nz;
                if (s2 >= 1 && s2 <= n2_max) mult[s2]++;
            }
    auto [gn, gw] = gl_rule(0.0L, 1.0L, 24);
    std::vector<double> sb = {0.0, 2.0, 6.0, 14.0, 30.0, 50.0};
    double tot = 0.0;
    double x_first = m * std::sqrt(4.0 * t_fm * t_fm + L_fm * L_fm);
    for (auto [n2, c] : mult) {
        double r = std::sqrt(static_cast<double>(n2)) * L_fm;
        double R0 = std::sqrt(4.0 * t_fm * t_fm + r * r);
        if (m * R0 - x_first > 30.0) break;
        double t1 = m * m * t_fm / (static_cast<double>(PI * PI) * R0 * R0) * std::cyl_bessel_k(2.0, m * R0);
        double iv = 0.0;
        for (size_t i = 0; i + 1 < sb.size(); ++i) {
            double a = sb[i], b = sb[i + 1];
            for (size_t j = 0; j < gn.size(); ++j) {
                double s = a + (b - a) * static_cast<double>(gn[j]);
                double w = (b - a) * static_cast<double>(gw[j]);
                double tp = t_fm + s / m;
                double R = std::sqrt(4.0 * tp * tp + r * r);
                if (m * R < 90.0) iv += w * std::cyl_bessel_k(1.0, m * R) / (m * R);
            }
        }
        double t2 = (m * m * m) / static_cast<double>(PI * PI) * iv;
        tot += -(static_cast<double>(c) / 3.0) * (t1 - t2);
    }
    return tot;
}

// Small dense Gaussian elimination for normal equations (X^T X) coef = e0
double vif_sqrt_ols(const std::vector<std::vector<double>>& X) {
    int n = static_cast<int>(X.size());
    int p = static_cast<int>(X[0].size());
    std::vector<std::vector<double>> A(p, std::vector<double>(p + 1, 0.0));
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j < p; ++j)
            for (int k = 0; k < n; ++k)
                A[i][j] += X[k][i] * X[k][j];
        A[i][p] = (i == 0) ? 1.0 : 0.0;
    }
    // Partial pivoting
    for (int col = 0; col < p; ++col) {
        int piv = col;
        for (int r = col + 1; r < p; ++r)
            if (std::fabs(A[r][col]) > std::fabs(A[piv][col])) piv = r;
        std::swap(A[col], A[piv]);
        double diag = A[col][col];
        for (int c = col; c <= p; ++c) A[col][c] /= diag;
        for (int r = 0; r < p; ++r) {
            if (r == col) continue;
            double f = A[r][col];
            for (int c = col; c <= p; ++c) A[r][c] -= f * A[col][c];
        }
    }
    double norm2 = 0.0;
    for (int k = 0; k < n; ++k) {
        double wk = 0.0;
        for (int j = 0; j < p; ++j) wk += X[k][j] * A[j][p];
        norm2 += wk * wk;
    }
    return std::sqrt(norm2);
}

double alpha_s_1loop(double a_fm, double lambda_gev = 0.292, int nf = 4) {
    double mu = static_cast<double>(PI * HBAR_C) / (1000.0 * a_fm);
    double beta0 = 11.0 - 2.0 * nf / 3.0;
    return 4.0 * static_cast<double>(PI) / (beta0 * std::log((mu * mu) / (lambda_gev * lambda_gev)));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <output.json>\n";
        return 1;
    }
    std::ofstream out(argv[1]);
    if (!out) throw std::runtime_error("Cannot open output JSON");
    out << std::setprecision(15);

    // T1: Kernel & pole elasticities
    std::vector<std::string> tfms = {"0.2", "0.4", "0.7", "1.0", "1.5", "2.0", "2.8", "3.6", "5.0"};
    out << "{\n  \"schema\": \"pc-4199-cpp17-crosscheck/1\",\n";
    out << "  \"t1_kernel\": [\n";
    for (size_t i = 0; i < tfms.size(); ++i) {
        long double tfm = std::stold(tfms[i]);
        long double th = tfm * M_MU / HBAR_C;
        auto [phi, dphi] = phi_and_dphi(th);
        long double sw = th * dphi / phi - 2.0L;
        out << "    {\"x0_fm\": \"" << tfms[i] << "\", \"phi\": " << static_cast<double>(phi)
            << ", \"dphi\": " << static_cast<double>(dphi)
            << ", \"S_w0\": " << static_cast<double>(sw) << "}"
            << (i + 1 < tfms.size() ? "," : "") << "\n";
    }
    out << "  ],\n";
    out << "  \"t1_pole_S_w0_rho\": " << static_cast<double>(pole_S_w0(775.26L)) << ",\n";
    out << "  \"t1_pole_S_w0_phi\": " << static_cast<double>(pole_S_w0(1019.46L)) << ",\n";
    out << "  \"t1_pole_S_w0_Jpsi\": " << static_cast<double>(pole_S_w0(3096.90L)) << ",\n";

    // T2: Poisson vs direct 3D sum
    std::vector<std::pair<double, double>> bpts = {{1.5, 4.0}, {2.5, 5.0}, {3.0, 6.272}};
    out << "  \"t2_fv_bench\": [\n";
    for (size_t i = 0; i < bpts.size(); ++i) {
        double dd = fv_delta_G_direct(bpts[i].first, bpts[i].second, static_cast<double>(M_PI_WP25));
        double dp = fv_delta_G_poisson(bpts[i].first, bpts[i].second, static_cast<double>(M_PI_WP25));
        out << "    {\"t_fm\": " << bpts[i].first << ", \"L_fm\": " << bpts[i].second
            << ", \"direct\": " << dd << ", \"poisson\": " << dp
            << ", \"rel_diff\": " << std::fabs(dd - dp) / std::fabs(dd) << "}"
            << (i + 1 < bpts.size() ? "," : "") << "\n";
    }
    out << "  ],\n";

    // T3: Parisi-Lepage NSR rate
    double nsr_rate = (775.26 - 135.0) / static_cast<double>(HBAR_C);
    out << "  \"t3_nsr_rate_fm_inv\": " << nsr_rate << ",\n";

    // T4: Non-LO quadrature floor & WP25 SM audit
    double non_lo_wp25 = std::sqrt(0.2 * 0.2 + 0.4 * 0.4 + 1.3 * 1.3 + 0.1 * 0.1 + 9.9 * 9.9);
    double s_m26 = std::sqrt(0.26 * 0.26 + 0.54 * 0.54);
    double non_lo_m26 = std::sqrt(0.2 * 0.2 + 0.4 * 0.4 + s_m26 * s_m26 + 0.1 * 0.1 + 9.9 * 9.9);
    double max_lo_14p5 = std::sqrt(14.5 * 14.5 - non_lo_m26 * non_lo_m26);
    double wp25_sm = 116584718.8 + 154.4 + (7132.0 - 99.6 + 12.4) + 115.5;
    double bmw_ib_quad = std::sqrt(0.53*0.53 + 0.27*0.27 + 0.64*0.64 + 0.35*0.35 +
                                   0.46*0.46 + 0.28*0.28 + 0.58*0.58 + 0.63*0.63 +
                                   0.0085*0.0085 + 0.0077*0.0077 + 0.0036*0.0036) * 10.0;
    // WP25 Table 12 ud chi^2
    std::vector<std::pair<double, double>> ud = {
        {656.9, std::sqrt(2.3*2.3 + 3.2*3.2)},
        {666.2, std::sqrt(4.9*4.9 + 6.1*6.1)},
        {666.2, std::sqrt(4.3*4.3 + 2.5*2.5)},
        {652.4, std::sqrt(2.0*2.0 + 5.3*5.3)},
    };
    double wsum = 0.0, wy = 0.0;
    for (auto [v, e] : ud) { double w = 1.0 / (e * e); wsum += w; wy += w * v; }
    double mean_ud = wy / wsum, chi2_ud = 0.0;
    for (auto [v, e] : ud) chi2_ud += (v - mean_ud) * (v - mean_ud) / (e * e);

    out << "  \"t4_non_lo_wp25\": " << non_lo_wp25 << ",\n";
    out << "  \"t4_non_lo_m26\": " << non_lo_m26 << ",\n";
    out << "  \"t4_max_lo_14p5_m26\": " << max_lo_14p5 << ",\n";
    out << "  \"t4_wp25_sm\": " << wp25_sm << ",\n";
    out << "  \"t4_bmw_ib_quad_1e11\": " << bmw_ib_quad << ",\n";
    out << "  \"t4_ud_mean\": " << mean_ud << ",\n";
    out << "  \"t4_ud_chi2\": " << chi2_ud << ",\n";

    // T5: Continuum VIF^{1/2}
    std::vector<double> etmc = {0.079, 0.068, 0.057, 0.049};
    std::vector<double> fut = {0.079, 0.064, 0.050, 0.039, 0.030, 0.025};
    auto build_X2 = [](const std::vector<double>& as) {
        std::vector<std::vector<double>> X;
        for (double a : as) X.push_back({1.0, a * a});
        return X;
    };
    auto build_X3log = [](const std::vector<double>& as, double g) {
        std::vector<std::vector<double>> X;
        for (double a : as) X.push_back({1.0, a * a, a * a * std::pow(alpha_s_1loop(a), g)});
        return X;
    };
    out << "  \"t5_etmc_vif2\": " << vif_sqrt_ols(build_X2(etmc)) << ",\n";
    out << "  \"t5_etmc_vif3_g0p76\": " << vif_sqrt_ols(build_X3log(etmc, 0.76)) << ",\n";
    out << "  \"t5_fut_vif2\": " << vif_sqrt_ols(build_X2(fut)) << ",\n";
    out << "  \"t5_fut_vif3_g0p76\": " << vif_sqrt_ols(build_X3log(fut, 0.76)) << "\n";
    out << "}\n";
    return 0;
}
