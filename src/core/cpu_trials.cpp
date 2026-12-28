#include "core/cpu_trials.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

namespace dts::detail {

std::vector<float> red_noise_kernel(SizeType nbins, float alpha, float q) {
    if (!(q > 0.0F)) {
        return {};
    }
    std::vector<float> kernel(nbins);
    const auto n = static_cast<double>(nbins);
    for (SizeType d = 0; d < nbins; ++d) {
        double acc = 1.0; // k = 0
        for (SizeType k = 1; k < nbins; ++k) {
            const double psd =
                1.0 + (static_cast<double>(q) *
                       std::pow(static_cast<double>(std::min(k, nbins - k)),
                                -static_cast<double>(alpha)));
            // k d mod nbins keeps the phase small.
            const double ang = 2.0 * std::numbers::pi *
                               static_cast<double>((k * d) % nbins) / n;
            acc += std::sqrt(psd) * std::cos(ang);
        }
        kernel[d] = static_cast<float>(acc / n);
    }
    return kernel;
}

CpuTrials::CpuTrials(const ThresholdProblem& problem)
    : m_mode(problem.score_mode),
      m_snr_final(problem.snr_final),
      m_tau_scale(problem.wlse_tau_scale),
      m_nstages(problem.nstages()) {
    if (!is_pulsar_mode(m_mode)) {
        m_signal = make_scalar_model(problem);
        m_nbins  = m_signal.profile.size();
        return;
    }
    m_nbins  = problem.nbins;
    m_signal = make_signal_model(problem);
    m_red_kernel =
        red_noise_kernel(m_nbins, problem.red_noise_alpha, problem.red_noise_q);
    if (m_mode == ScoreMode::kDoubleBoxcarGlrt) {
        m_double =
            DoubleBoxcarScorer(m_nbins, m_signal.widths, m_signal.double_c2);
    } else if (is_wlse_mode(m_mode)) {
        m_wlse =
            BoxcarWlseScorer(m_nbins, m_signal.widths, m_signal.wlse_priors);
    } else {
        m_glrt = BoxcarGlrtScorer(m_nbins, m_signal.widths);
    }
}

void CpuTrials::add_segment(rng::PCG32& gen,
                            const float* in,
                            std::span<const float> profile,
                            float bias,
                            std::span<float> noise,
                            float* out) const noexcept {
    const SizeType n = m_nbins;
    float* white     = noise.data();
    rng::NormalSampler::generate(gen, noise.first(n), 0.0F, 1.0F);
    if (!m_red_kernel.empty()) {
        float* colored = white + n;
        std::fill_n(colored, n, 0.0F);
        for (SizeType m = 0; m < n; ++m) {
            const float w = white[m];
            for (SizeType j = 0; j < m; ++j) {
                colored[j] += m_red_kernel[j + n - m] * w;
            }
            for (SizeType j = m; j < n; ++j) {
                colored[j] += m_red_kernel[j - m] * w;
            }
        }
        white = colored;
    }
    if (in == nullptr) {
        for (SizeType j = 0; j < n; ++j) {
            out[j] = white[j] + (bias * profile[j]);
        }
        return;
    }
    for (SizeType j = 0; j < n; ++j) {
        out[j] = in[j] + white[j] + (bias * profile[j]);
    }
}

void CpuTrials::score_stage(std::span<const float> folds,
                            std::span<float> scores,
                            SizeType nprofiles,
                            SizeType istage,
                            int nthreads) const {
    const auto nseg = static_cast<float>(istage + 2);
    const float sd  = std::sqrt(nseg);
    switch (m_mode) {
    case ScoreMode::kBoxcarGlrt:
        m_glrt.score_batch(folds, scores, nprofiles, sd, nthreads);
        break;
    case ScoreMode::kDoubleBoxcarGlrt:
        m_double.score_batch(folds, scores, nprofiles, sd, nthreads);
        break;
    case ScoreMode::kBoxcarWlseOup4:
    case ScoreMode::kBoxcarWlseUsh6:
        m_wlse.score_batch(
            folds, scores, nprofiles, sd,
            wlse_stage_tau(m_snr_final, istage, m_nstages, m_tau_scale),
            nthreads);
        break;
    case ScoreMode::kGaussian1D: {
        const float inv_sd = 1.0F / sd;
        for (SizeType i = 0; i < nprofiles; ++i) {
            scores[i] = folds[i] * inv_sd;
        }
        break;
    }
    case ScoreMode::kFstat:
        for (SizeType i = 0; i < nprofiles; ++i) {
            const float* x = folds.data() + (4 * i);
            scores[i]      = std::sqrt((x[0] * x[0]) + (x[1] * x[1]) +
                                       (x[2] * x[2]) + (x[3] * x[3])) /
                        sd;
        }
        break;
    }
}

} // namespace dts::detail
