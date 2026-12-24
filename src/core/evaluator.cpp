#include "dts/evaluator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "dts/keyed_rng.hpp"
#include "dts/scorer.hpp"

namespace dts {

std::vector<MorphologySpec> standard_7_morphologies(SizeType nbins,
                                                    float target_snr) {
    auto make_erf = [&](const std::string& name, float ducy) {
        MorphologySpec m;
        m.name       = name;
        m.target_snr = target_snr;
        m.profile.assign(nbins, 0.0F);
        fill_erf_profile(m.profile, nbins, ducy, 0.5F);
        return m;
    };

    MorphologySpec del1;
    del1.name       = "del1";
    del1.target_snr = target_snr;
    del1.profile.assign(nbins, 0.0F);
    del1.profile[nbins / 2] = 1.0F;

    MorphologySpec dbl_s;
    dbl_s.name       = "dblS";
    dbl_s.target_snr = target_snr;
    dbl_s.profile.assign(nbins, 0.0F);
    fill_double_profile(dbl_s.profile, nbins, 0.08F, 0.08F, 0.5F, 1.0F, 0.25F);

    MorphologySpec dbl_a;
    dbl_a.name       = "dblA";
    dbl_a.target_snr = target_snr;
    dbl_a.profile.assign(nbins, 0.0F);
    fill_double_profile(dbl_a.profile, nbins, 0.06F, 0.10F, 0.25F, 0.7F, 0.25F);

    return {
        make_erf("ref10", 0.10F),
        make_erf("nar02", 0.02F),
        std::move(del1),
        make_erf("wid28", 0.28F),
        make_erf("wid45", 0.45F),
        std::move(dbl_s),
        std::move(dbl_a),
    };
}

FreshBankEvaluator::FreshBankEvaluator(const BankEngine& engine, Config config)
    : m_engine(engine),
      m_cfg(config) {}

EvalReport FreshBankEvaluator::evaluate(std::span<const float> thresholds,
                                        double claimed_c,
                                        double claimed_pd,
                                        uint64_t seed_override) const {
    const auto t0      = std::chrono::steady_clock::now();
    const uint64_t sd  = seed_override != 0 ? seed_override : m_cfg.seed;
    const auto& prob   = m_engine.problem();
    const double w     = static_cast<double>(prob.w_terminal);
    const SizeType m   = m_engine.nstages();

    m_engine.reset_telemetry();
    const auto states = m_engine.evaluate_schedule(
        thresholds, m_cfg.n_h0, rng::derive_seed(sd, 0xE7A10001ULL),
        /*h0_only=*/true);
    const SizeType h1_surv = m_engine.count_h1_survivors(
        thresholds, m_cfg.n_h1, rng::derive_seed(sd, 0xE7A10002ULL));
    const auto t1 = std::chrono::steady_clock::now();

    EvalReport rep;
    rep.states = states;
    rep.real_c = total_cost(states.back(), w);
    rep.real_pd =
        static_cast<double>(h1_surv) / static_cast<double>(m_cfg.n_h1);
    rep.real_pd_se =
        std::sqrt(rep.real_pd * (1.0 - rep.real_pd) /
                  static_cast<double>(m_cfg.n_h1));
    rep.real_cost = rep.real_pd > 0.0
                        ? (rep.real_c / rep.real_pd)
                        : std::numeric_limits<double>::max();

    rep.stage_n.resize(m, 0.0);
    rep.stage_scored.resize(m, 0.0);
    double prev_n = 1.0;
    for (SizeType s = 0; s < m; ++s) {
        if (states[s].is_empty) {
            break;
        }
        const double ns     = static_cast<double>(states[s].complexity);
        rep.stage_n[s]      = ns;
        rep.stage_scored[s] = prev_n *
                              static_cast<double>(prob.branching_pattern[s]);
        if (ns > rep.peak_n) {
            rep.peak_n     = ns;
            rep.peak_stage = s;
        }
        prev_n = ns;
    }

    rep.claimed_c  = claimed_c;
    rep.claimed_pd = claimed_pd;
    if (claimed_c > 0.0 && rep.real_c > 0.0) {
        rep.wc_c_error = (claimed_c / rep.real_c) - 1.0;
    }
    if (claimed_pd > 0.0 && rep.real_pd > 0.0) {
        rep.wc_pd_error = (claimed_pd / rep.real_pd) - 1.0;
    }
    rep.telemetry = m_engine.telemetry();
    rep.telemetry.solve_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    return rep;
}

MultiShapeReport FreshBankEvaluator::evaluate_morphologies(
    std::span<const float> thresholds,
    std::span<const MorphologySpec> morphologies,
    uint64_t seed_override) const {
    const auto t0     = std::chrono::steady_clock::now();
    const uint64_t sd = seed_override != 0 ? seed_override : m_cfg.seed;
    const auto& prob  = m_engine.problem();
    const double w    = static_cast<double>(prob.w_terminal);
    const SizeType m  = m_engine.nstages();

    m_engine.reset_telemetry();
    const auto states = m_engine.evaluate_schedule(
        thresholds, m_cfg.n_h0, rng::derive_seed(sd, 0xE7A10001ULL),
        /*h0_only=*/true);

    MultiShapeReport rep;
    rep.real_c = total_cost(states.back(), w);
    rep.stage_scored.resize(m, 0.0);
    double prev_n = 1.0;
    for (SizeType s = 0; s < m; ++s) {
        if (states[s].is_empty) {
            break;
        }
        const double ns     = static_cast<double>(states[s].complexity);
        rep.stage_scored[s] = prev_n *
                              static_cast<double>(prob.branching_pattern[s]);
        rep.peak_n          = std::max(rep.peak_n, ns);
        prev_n              = ns;
    }

    rep.shape_names.reserve(morphologies.size());
    rep.shape_pds.reserve(morphologies.size());
    rep.shape_pd_ses.reserve(morphologies.size());
    rep.shape_l.reserve(morphologies.size());

    for (SizeType i = 0; i < morphologies.size(); ++i) {
        const auto& morph  = morphologies[i];
        const uint64_t msd = rng::derive_seed(sd, 0xE7A20000ULL + i);
        const SizeType cnt = m_engine.count_h1_survivors_for_profile(
            thresholds, morph.profile, morph.target_snr, m_cfg.n_h1, msd);
        const double pd =
            static_cast<double>(cnt) / static_cast<double>(m_cfg.n_h1);
        const double se =
            std::sqrt(pd * (1.0 - pd) / static_cast<double>(m_cfg.n_h1));
        const double l_val =
            pd > 0.0 ? (rep.real_c / pd)
                     : std::numeric_limits<double>::max();
        rep.shape_names.push_back(morph.name);
        rep.shape_pds.push_back(pd);
        rep.shape_pd_ses.push_back(se);
        rep.shape_l.push_back(l_val);
        if (l_val > rep.max_l) {
            rep.max_l         = l_val;
            rep.worst_l_shape = morph.name;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    rep.telemetry = m_engine.telemetry();
    rep.telemetry.solve_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    return rep;
}

std::vector<float>
FreshBankEvaluator::pin_to_target(std::span<const float> thresholds,
                                  double target_pd,
                                  SizeType cal_trials,
                                  uint64_t seed_override) const {
    const uint64_t sd = seed_override != 0 ? seed_override : m_cfg.seed;
    const SizeType m  = m_engine.nstages();
    if (thresholds.size() != m) {
        throw std::invalid_argument(
            "pin_to_target: thresholds length must equal nstages");
    }
    const auto scores = m_engine.simulate_h1_scores(
        cal_trials, rng::derive_seed(sd, 0xE7A30001ULL));

    // Per-stage empirical signal SD for uniform z-shift pinning.
    std::vector<double> sd_s(m, 1.0);
    const auto n_d = static_cast<double>(cal_trials);
    for (SizeType s = 0; s < m; ++s) {
        const float* row = scores.data() + (s * cal_trials);
        double sum       = 0.0;
        double sq        = 0.0;
        for (SizeType t = 0; t < cal_trials; ++t) {
            const double v = row[t];
            sum += v;
            sq += v * v;
        }
        const double mu = sum / n_d;
        sd_s[s]         = std::sqrt(std::max((sq / n_d) - (mu * mu), 0.05 * 0.05));
    }

    std::vector<double> u(cal_trials, std::numeric_limits<double>::max());
    for (SizeType s = 0; s < m; ++s) {
        const float* row = scores.data() + (s * cal_trials);
        const double inv = 1.0 / sd_s[s];
        const double gs  = static_cast<double>(thresholds[s]);
        for (SizeType t = 0; t < cal_trials; ++t) {
            u[t] = std::min(u[t], (static_cast<double>(row[t]) - gs) * inv);
        }
    }
    const SizeType required = std::clamp<SizeType>(
        static_cast<SizeType>(std::ceil(target_pd * n_d)), 1, cal_trials);
    const auto rank =
        u.begin() + static_cast<std::ptrdiff_t>(cal_trials - required);
    std::ranges::nth_element(u, rank);
    const double shift =
        std::nextafter(*rank, std::numeric_limits<double>::lowest());

    std::vector<float> out(m);
    for (SizeType s = 0; s < m; ++s) {
        out[s] = static_cast<float>(static_cast<double>(thresholds[s]) +
                                    (shift * sd_s[s]));
    }
    return out;
}

} // namespace dts
