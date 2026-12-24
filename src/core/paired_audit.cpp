#include "dts/bank.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "dts/fast_math.hpp"

namespace dts {

PairedAuditAccumulator::PairedAuditAccumulator(std::span<const float> branching,
                                               double r,
                                               double w_terminal,
                                               SizeType ntrials)
    : m_nstages(branching.size()),
      m_n(ntrials),
      m_n_d(static_cast<double>(ntrials)),
      m_r(r),
      m_w(w_terminal),
      m_c0(branching.empty() ? 1.0 : 1.0 + static_cast<double>(branching[0])),
      m_cumul_b(branching.size(), 1.0),
      m_x(ntrials, 0.0),
      m_w_acc(ntrials, 0.0),
      m_x_tot(ntrials, 0.0),
      m_c_s(ntrials > 1 ? m_n_d / (m_n_d - 1.0) : 1.0),
      m_c_base(m_c0),
      m_c_trial(m_c0) {
    if (branching.empty()) {
        throw std::invalid_argument(
            "paired_union_audit: branching pattern is empty");
    }
    if (ntrials < 1) {
        throw std::invalid_argument(
            "paired_union_audit: ntrials must be >= 1");
    }
    if (!utils::is_finite(r) || !(r > 0.0)) {
        throw std::invalid_argument(
            "paired_union_audit: r must be finite and > 0");
    }
    if (!utils::is_finite(w_terminal) || !(w_terminal >= 0.0)) {
        throw std::invalid_argument(
            "paired_union_audit: w_terminal must be finite and >= 0");
    }
    for (SizeType s = 0; s < m_nstages; ++s) {
        m_cumul_b[s] = (s == 0 ? 1.0 : m_cumul_b[s - 1]) *
                       static_cast<double>(branching[s]);
    }
}

SizeType PairedAuditAccumulator::add_stage(SizeType istage,
                                           std::span<const uint8_t> alive_bits,
                                           std::span<const uint32_t> root) {
    const double a_s = (istage + 1 < m_nstages) ? m_cumul_b[istage + 1]
                                                : (m_w * m_cumul_b[istage]);
    const double w_u = (a_s * m_z) / m_n_d;

    std::ranges::fill(m_x, 0.0);
    SizeType k0 = 0;
    SizeType k1 = 0;
    SizeType k  = 0;
    for (SizeType i = 0; i < m_n; ++i) {
        const uint8_t bits = alive_bits[i];
        const uint8_t b0   = bits & 1U;
        const uint8_t b1   = (bits >> 1U) & 1U;
        k0 += b0;
        k1 += b1;
        if ((b0 | b1) != 0U) {
            ++k;
            const double u = w_u * (static_cast<double>(b1) -
                                    (m_r * static_cast<double>(b0)));
            m_x[root[i]] += u;
        }
    }
    m_c_base += w_u * static_cast<double>(k0);
    m_c_trial += w_u * static_cast<double>(k1);

    double d_s = 0.0;
    double xx  = 0.0;
    double xw  = 0.0;
    for (SizeType rt = 0; rt < m_n; ++rt) {
        const double xr = m_x[rt];
        d_s += xr;
        xx += xr * xr;
        xw += xr * m_w_acc[rt];
        m_x_tot[rt] += xr;
    }
    m_v_hat += (m_c_s * xx) - ((m_c_s - 1.0) * d_s * d_s) +
               (2.0 * (xw + (d_s * (m_u - m_w_plus))));
    for (SizeType rt = 0; rt < m_n; ++rt) {
        m_w_acc[rt] += m_c_s * m_x[rt];
    }
    m_u += d_s;
    m_w_plus += m_c_s * d_s;

    m_stages_run = istage + 1;
    m_final_k    = k;
    if (k > 0 && istage + 1 < m_nstages) {
        if (k > 1 && k < m_n) {
            const double kd  = static_cast<double>(k);
            const double nu  = m_n_d / kd;
            const double v   = (nu - 1.0) * (1.0 - (1.0 / kd));
            const double b_s = (nu * nu) / ((nu * nu) - (v / (kd - 1.0)));
            m_c_s *= b_s;
        }
        m_z *= static_cast<double>(k) / m_n_d;
    }
    return k;
}

PairedAuditResult PairedAuditAccumulator::finish() const {
    double d_star  = 0.0;
    double sum_abs = 0.0;
    double sum_sq  = 0.0;
    double max_abs = 0.0;
    for (SizeType rt = 0; rt < m_n; ++rt) {
        const double xr  = m_x_tot[rt];
        const double axr = std::abs(xr);
        d_star += xr;
        sum_abs += axr;
        sum_sq += xr * xr;
        max_abs = std::max(max_abs, axr);
    }
    const double delta = ((1.0 - m_r) * m_c0) + d_star;
    const double v_root =
        m_n > 1 ? ((m_n_d * sum_sq) - (d_star * d_star)) / (m_n_d - 1.0) : 0.0;
    PairedAuditResult res;
    res.delta          = delta;
    res.c_base         = m_c_base;
    res.c_trial        = m_c_trial;
    res.v_hat          = m_v_hat;
    res.v_root         = v_root;
    res.eff_roots      = sum_sq > 0.0 ? (sum_abs * sum_abs) / sum_sq : 0.0;
    res.max_root_share = sum_abs > 0.0 ? max_abs / sum_abs : 0.0;
    res.stages_run     = m_stages_run;
    res.final_union_k  = m_final_k;
    return res;
}

} // namespace dts
