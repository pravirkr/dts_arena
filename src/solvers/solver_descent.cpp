#include "dts/solver.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#if DTS_HAS_OPENMP
#include <omp.h>
#endif

#include "dts/fast_math.hpp"
#include "dts/keyed_rng.hpp"

namespace dts {

namespace {

constexpr uint64_t kSignalDescent = 0xDE5C0001ULL;
constexpr uint64_t kNoiseDescent  = 0xDE5C1000ULL;
constexpr uint64_t kBankPin       = 0xDE5C0002ULL;
constexpr uint64_t kBankReport    = 0xDE5C0003ULL;
constexpr uint64_t kNoiseReport   = 0xDE5C0004ULL;
constexpr uint64_t kNoiseStart    = 0xDE5C0005ULL;
constexpr uint64_t kNoiseAudit    = 0xDE5C0006ULL;
constexpr uint64_t kNoiseProp     = 0xDE5C0007ULL;

constexpr SizeType kStartTrials     = SizeType{1} << 12U;
constexpr double kAuditKappa        = 1.645;
constexpr double kAuditMinEffRoots  = 32.0;
constexpr double kAuditMaxRootShare = 0.10;
constexpr double kRepeatDrop        = 0.25;
constexpr float kMarginGuard        = 0.02F;
constexpr double kMinScoreSd        = 0.05;
constexpr double kAccept            = 1.0 - 1e-4;

struct Block {
    SizeType a;
    SizeType b;
};

std::vector<Block> make_blocks(SizeType top, SizeType size, SizeType offset) {
    std::vector<Block> out;
    SizeType lo = 0;
    SizeType hi = offset > 0 ? size - offset : size;
    while (lo < top) {
        out.push_back({lo, std::min(hi, top)});
        lo = hi;
        hi += size;
    }
    return out;
}

class SignalSample {
public:
    SignalSample(const std::vector<float>& stage_major,
                 SizeType nstages,
                 SizeType n)
        : m_nstages(nstages),
          m_n(n),
          m_scores(nstages * n),
          m_mean(nstages),
          m_sd(nstages),
          m_margin(n) {
        m_active.reserve(n);
        const auto n_d = static_cast<double>(n);
        for (SizeType s = 0; s < nstages; ++s) {
            const float* src = stage_major.data() + (s * n);
            double sum       = 0.0;
            double sq        = 0.0;
            for (SizeType t = 0; t < n; ++t) {
                const double v = src[t];
                sum += v;
                sq += v * v;
            }
            const double mu = sum / n_d;
            m_mean[s]       = static_cast<float>(mu);
            m_sd[s]         = static_cast<float>(std::sqrt(
                std::max((sq / n_d) - (mu * mu), kMinScoreSd * kMinScoreSd)));
        }
        constexpr SizeType kTileS = 32;
        constexpr SizeType kTileT = 64;
        std::array<std::array<float, kTileS + 1>, kTileT> tile{};
        for (SizeType s0 = 0; s0 < nstages; s0 += kTileS) {
            const SizeType ds = std::min(kTileS, nstages - s0);
            for (SizeType t0 = 0; t0 < n; t0 += kTileT) {
                const SizeType dt = std::min(kTileT, n - t0);
                for (SizeType ks = 0; ks < ds; ++ks) {
                    const float* src =
                        stage_major.data() + ((s0 + ks) * n) + t0;
                    for (SizeType kt = 0; kt < dt; ++kt) {
                        tile[kt][ks] = src[kt];
                    }
                }
                for (SizeType kt = 0; kt < dt; ++kt) {
                    float* dst = m_scores.data() + ((t0 + kt) * nstages) + s0;
                    std::copy_n(tile[kt].data(), ds, dst);
                }
            }
        }
    }

    SizeType size() const { return m_n; }

    void prepare_pass(std::span<const float> g_ref) {
        m_g_ref.assign(g_ref.begin(), g_ref.end());
        m_active.clear();
        const SizeType nstages = m_nstages;
        const float* scores    = m_scores.data();
        for (SizeType t = 0; t < m_n; ++t) {
            const float* row = scores + (t * nstages);
            bool ok          = true;
            for (SizeType s = 0; s < nstages && ok; ++s) {
                ok = row[s] > g_ref[s];
            }
            if (ok) {
                m_active.push_back(t);
            }
        }
    }

    std::pair<std::vector<float>, std::vector<float>> moments() const {
        return {m_mean, m_sd};
    }

    float score(SizeType trial, SizeType stage) const {
        return m_scores[(trial * m_nstages) + stage];
    }

    void pin_sd(std::vector<float>& g, double target) const {
        std::vector<double> inv_sd(m_nstages);
        for (SizeType s = 0; s < m_nstages; ++s) {
            inv_sd[s] = 1.0 / static_cast<double>(m_sd[s]);
        }
        std::vector<double> u(m_n);
        for (SizeType t = 0; t < m_n; ++t) {
            const float* row = m_scores.data() + (t * m_nstages);
            double m         = std::numeric_limits<double>::max();
            for (SizeType s = 0; s < m_nstages; ++s) {
                m = std::min(m, (static_cast<double>(row[s]) -
                                 static_cast<double>(g[s])) *
                                    inv_sd[s]);
            }
            u[t] = m;
        }
        const SizeType required = std::clamp<SizeType>(
            static_cast<SizeType>(std::ceil(target * static_cast<double>(m_n))),
            1, m_n);
        const auto rank =
            u.begin() + static_cast<std::ptrdiff_t>(m_n - required);
        std::ranges::nth_element(u, rank);
        const double shift =
            std::nextafter(*rank, std::numeric_limits<double>::lowest());
        for (SizeType s = 0; s < m_nstages; ++s) {
            g[s] = static_cast<float>(static_cast<double>(g[s]) +
                                      (shift * static_cast<double>(m_sd[s])));
        }
    }

    double pd(std::span<const float> g, SizeType ntrials) const {
        SizeType count = 0;
        for (SizeType t = 0; t < ntrials; ++t) {
            const float* row = m_scores.data() + (t * m_nstages);
            bool alive       = true;
            for (SizeType s = 0; s < m_nstages && alive; ++s) {
                alive = row[s] > g[s];
            }
            count += alive ? 1 : 0;
        }
        return static_cast<double>(count) / static_cast<double>(ntrials);
    }

    double pd_active(std::span<const float> g) const {
        if (m_active.empty()) {
            return pd(g, m_n);
        }
        SizeType count = 0;
        for (const SizeType t : m_active) {
            const float* row = m_scores.data() + (t * m_nstages);
            bool alive       = true;
            for (SizeType s = 0; s < m_nstages && alive; ++s) {
                alive = row[s] > g[s];
            }
            count += alive ? 1 : 0;
        }
        return static_cast<double>(count) / static_cast<double>(m_n);
    }

    double ceiling(float threshold) const {
        SizeType count = 0;
        for (SizeType t = 0; t < m_n; ++t) {
            count +=
                m_scores[(t * m_nstages) + m_nstages - 1] > threshold ? 1 : 0;
        }
        return static_cast<double>(count) / static_cast<double>(m_n);
    }

    float
    pin_shift(std::span<const float> g, double target, SizeType nfree) const {
        const SizeType nstages  = m_nstages;
        const float* scores     = m_scores.data();
        const SizeType required = std::clamp<SizeType>(
            static_cast<SizeType>(std::ceil(target * static_cast<double>(m_n))),
            1, m_n);
        if (!m_g_ref.empty() && m_active.size() >= required) {
            bool fixed_above = true;
            for (SizeType s = nfree; s < nstages && fixed_above; ++s) {
                fixed_above = g[s] > m_g_ref[s];
            }
            if (fixed_above) {
                const SizeType nact = m_active.size();
                m_margin_act.resize(nact);
                for (SizeType k = 0; k < nact; ++k) {
                    const float* row = scores + (m_active[k] * nstages);
                    float m          = std::numeric_limits<float>::max();
                    for (SizeType s = 0; s < nfree; ++s) {
                        m = std::min(m, row[s] - g[s]);
                    }
                    for (SizeType s = nfree; s < nstages; ++s) {
                        if (row[s] <= g[s]) {
                            m = std::numeric_limits<float>::lowest();
                        }
                    }
                    m_margin_act[k] = m;
                }
                const auto rank = m_margin_act.begin() +
                                  static_cast<std::ptrdiff_t>(nact - required);
                std::ranges::nth_element(m_margin_act, rank);
                const float r = *rank;
                if (r > std::numeric_limits<float>::lowest() / 2.0F) {
                    const float shift =
                        std::nextafter(r, std::numeric_limits<float>::lowest());
                    bool free_above = true;
                    for (SizeType s = 0; s < nfree && free_above; ++s) {
                        free_above = (g[s] + shift) > m_g_ref[s];
                    }
                    if (free_above) {
                        return shift;
                    }
                }
            }
        }
        for (SizeType t = 0; t < m_n; ++t) {
            const float* row = scores + (t * nstages);
            float m          = std::numeric_limits<float>::max();
            for (SizeType s = 0; s < nfree; ++s) {
                m = std::min(m, row[s] - g[s]);
            }
            for (SizeType s = nfree; s < nstages; ++s) {
                if (row[s] <= g[s]) {
                    m = std::numeric_limits<float>::lowest();
                }
            }
            m_margin[t] = m;
        }
        const float shift = shift_of(m_margin, target);
        return shift > std::numeric_limits<float>::lowest() / 2.0F ? shift
                                                                   : 0.0F;
    }

    static float shift_of(std::vector<float>& margin, double target) {
        const SizeType n        = margin.size();
        const SizeType required = std::clamp<SizeType>(
            static_cast<SizeType>(std::ceil(target * static_cast<double>(n))),
            1, n);
        const auto rank =
            margin.begin() + static_cast<std::ptrdiff_t>(n - required);
        std::ranges::nth_element(margin, rank);
        return std::nextafter(*rank, std::numeric_limits<float>::lowest());
    }

    void block_deltas(std::span<const float> g,
                      std::span<const Block> blocks,
                      float d,
                      std::span<const float> down,
                      std::vector<double>& up,
                      std::vector<double>& dn,
                      int nthreads) const {
        std::vector<SizeType> n_up(blocks.size(), 0);
        std::vector<SizeType> n_dn(blocks.size(), 0);
        std::vector<SizeType> block_of(m_nstages, blocks.size());
        for (SizeType k = 0; k < blocks.size(); ++k) {
            for (SizeType s = blocks[k].a; s < blocks[k].b; ++s) {
                block_of[s] = k;
            }
        }
        const SizeType nblocks   = blocks.size();
        const SizeType nstages   = m_nstages;
        const float* scores      = m_scores.data();
        const bool use_active    = !m_active.empty();
        const SizeType* active_p = m_active.data();
        const auto nwork =
            static_cast<std::int64_t>(use_active ? m_active.size() : m_n);
#if DTS_HAS_OPENMP
#pragma omp parallel if (nthreads > 1 && nwork >= 4096) num_threads(nthreads)
#endif
        {
            std::vector<SizeType> t_up(nblocks, 0);
            std::vector<SizeType> t_dn(nblocks, 0);
            std::vector<float> m(nstages);
#if DTS_HAS_OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (std::int64_t idx = 0; idx < nwork; ++idx) {
                const SizeType trial =
                    use_active ? active_p[idx] : static_cast<SizeType>(idx);
                const float* row = scores + (trial * nstages);
                SizeType first   = nstages;
                bool lost        = false;
                for (SizeType s = 0; s < nstages; ++s) {
                    const float v = row[s] - g[s];
                    m[s]          = v;
                    if (v <= 0.0F) {
                        if (v <= -down[s] || block_of[s] == nblocks ||
                            (first != nstages &&
                             block_of[first] != block_of[s])) {
                            lost = true;
                            break;
                        }
                        first = std::min(first, s);
                    }
                }
                if (lost) {
                    continue;
                }
                if (first != nstages) {
                    ++t_dn[block_of[first]];
                    continue;
                }
                for (SizeType k = 0; k < nblocks; ++k) {
                    float inside = std::numeric_limits<float>::max();
                    for (SizeType s = blocks[k].a; s < blocks[k].b; ++s) {
                        inside = std::min(inside, m[s]);
                    }
                    t_up[k] += inside <= d ? 1 : 0;
                }
            }
#if DTS_HAS_OPENMP
#pragma omp critical
#endif
            for (SizeType k = 0; k < nblocks; ++k) {
                n_up[k] += t_up[k];
                n_dn[k] += t_dn[k];
            }
        }
        up.resize(blocks.size());
        dn.resize(blocks.size());
        const auto n = static_cast<double>(m_n);
        for (SizeType k = 0; k < blocks.size(); ++k) {
            up[k] = -static_cast<double>(n_up[k]) / n;
            dn[k] = static_cast<double>(n_dn[k]) / n;
        }
        (void)nthreads;
    }

private:
    SizeType m_nstages;
    SizeType m_n;
    std::vector<float> m_scores;
    std::vector<float> m_mean;
    std::vector<float> m_sd;
    mutable std::vector<float> m_margin;
    mutable std::vector<float> m_margin_act;
    std::vector<float> m_g_ref;
    std::vector<SizeType> m_active;
};

class NoiseBank {
public:
    NoiseBank(NoiseGenealogy genealogy,
              std::span<const float> branching,
              double w_terminal)
        : m_g(std::move(genealogy)),
          m_nstages(branching.size()),
          m_n(m_g.ntrials),
          m_w(w_terminal),
          m_bp(branching.begin(), branching.end()),
          m_unit(m_nstages),
          m_offset(m_nstages + 1, 0),
          m_score(m_g.scores.data()),
          m_pre(m_nstages * m_n, 0),
          m_alive(m_nstages * m_n, 0),
          m_subtree(m_nstages * m_n, 0.0),
          m_alive_list((m_nstages * m_n) + 1, 0),
          m_alive_count(m_nstages, 0),
          m_pre_spare(m_nstages * m_n, 0),
          m_alive_spare(m_nstages * m_n, 0),
          m_alive_list_spare((m_nstages * m_n) + 1, 0),
          m_alive_count_spare(m_nstages, 0) {
        for (SizeType s = 0; s <= m_nstages; ++s) {
            m_offset[s] = s * m_n;
        }
        double scale = 1.0 / static_cast<double>(m_n);
        for (SizeType s = 0; s < m_nstages; ++s) {
            scale *= m_bp[s];
            m_unit[s] = scale;
            scale *= m_g.pass_rate[s];
        }
    }

    double evaluate(std::span<const float> g, float d) {
        swap_buffers();
        return forward(g, true, d);
    }
    void reject() { swap_buffers(); }

    void accept(std::span<const float> g) {
        m_schedule.assign(g.begin(), g.end());
        const SizeType last = m_nstages - 1;
        std::fill(m_subtree.begin() +
                      static_cast<std::ptrdiff_t>(m_offset[last]),
                  m_subtree.end(), m_w * m_unit[last]);
        for (SizeType s = last; s-- > 0;) {
            double* e = m_subtree.data() + m_offset[s];
            std::fill_n(e, m_offset[s + 1] - m_offset[s],
                        m_bp[s + 1] * m_unit[s]);
            const uint32_t* list   = m_alive_list.data() + m_offset[s + 1];
            const SizeType count   = m_alive_count[s + 1];
            const SizeType base    = m_offset[s + 1];
            const uint32_t* parent = parents_of(s + 1);
            for (SizeType j = 0; j < count; ++j) {
                e[parent[list[j]]] += m_subtree[base + list[j]];
            }
        }
    }

    void block_deltas(std::span<const Block> blocks,
                      float d,
                      std::span<const float> down,
                      std::vector<double>& up,
                      std::vector<double>& dn,
                      int nthreads) {
        up.assign(blocks.size(), 0.0);
        dn.assign(blocks.size(), 0.0);
        const auto nblocks = static_cast<std::int64_t>(blocks.size());
#if DTS_HAS_OPENMP
#pragma omp parallel for if (nthreads > 1 && nblocks > 1)                      \
    num_threads(nthreads) schedule(dynamic)
#endif
        for (std::int64_t kb = 0; kb < nblocks; ++kb) {
            const auto k    = static_cast<SizeType>(kb);
            const Block blk = blocks[k];
            double c[3]     = {0.0, 0.0, 0.0};
            for (SizeType s = blk.a; s < blk.b; ++s) {
                const SizeType lo = m_offset[s];
                const SizeType hi = m_offset[s + 1];
                const float g0    = m_schedule[s];
                const float gu    = g0 + d;
                const float gd    = g0 - down[s];
                const bool first  = s == blk.a;
                const uint8_t* prv =
                    m_alive.data() + (first ? 0 : m_offset[s - 1]);
                const uint32_t* parent = first ? nullptr : parents_of(s);
                if (s + 1 == blk.b) {
                    double e0 = 0.0;
                    double e1 = 0.0;
                    double e2 = 0.0;
                    for (SizeType i = lo; i < hi; ++i) {
                        const uint8_t p =
                            first ? (m_pre[i] != 0 ? uint8_t{7} : uint8_t{0})
                                  : prv[parent[i - lo]];
                        const float v  = m_score[i];
                        const double x = m_subtree[i];
                        e0 += static_cast<double>((p & 1U) &
                                                  (v > g0 ? 1U : 0U)) *
                              x;
                        e1 += static_cast<double>(((p >> 1U) & 1U) &
                                                  (v > gu ? 1U : 0U)) *
                              x;
                        e2 += static_cast<double>(((p >> 2U) & 1U) &
                                                  (v > gd ? 1U : 0U)) *
                              x;
                    }
                    c[0] += e0;
                    c[1] += e1;
                    c[2] += e2;
                    break;
                }
                SizeType count[3] = {0, 0, 0};
                for (SizeType i = lo; i < hi; ++i) {
                    const uint8_t p =
                        first ? (m_pre[i] != 0 ? uint8_t{7} : uint8_t{0})
                              : prv[parent[i - lo]];
                    const float v   = m_score[i];
                    const auto bits = static_cast<uint8_t>(
                        p & ((v > g0 ? 1U : 0U) | (v > gu ? 2U : 0U) |
                             (v > gd ? 4U : 0U)));
                    m_alive[i] = bits;
                    count[0] += bits & 1U;
                    count[1] += (bits >> 1U) & 1U;
                    count[2] += (bits >> 2U) & 1U;
                }
                const double scored = m_bp[s + 1] * m_unit[s];
                for (int j = 0; j < 3; ++j) {
                    c[j] += scored * static_cast<double>(count[j]);
                }
            }
            up[k] = c[1] - c[0];
            dn[k] = c[2] - c[0];
        }
        (void)nthreads;
    }

private:
    const uint32_t* parents_of(SizeType s) const {
        return m_g.parent.data() + m_offset[s - 1];
    }

    void swap_buffers() {
        m_pre.swap(m_pre_spare);
        m_alive.swap(m_alive_spare);
        m_alive_list.swap(m_alive_list_spare);
        m_alive_count.swap(m_alive_count_spare);
    }

    double forward(std::span<const float> g, bool keep, float d) {
        double c = 1.0 + m_bp[0];
        for (SizeType s = 0; s < m_nstages; ++s) {
            const SizeType lo     = m_offset[s];
            const SizeType hi     = m_offset[s + 1];
            const float threshold = g[s];
            const uint8_t* prv =
                s > 0 ? m_alive.data() + m_offset[s - 1] : nullptr;
            const uint32_t* parent = s > 0 ? parents_of(s) : nullptr;
            SizeType count         = 0;
            if (keep) {
                const float low = threshold - d;
                uint32_t* list  = m_alive_list.data() + lo;
                SizeType k      = 0;
                if (s == 0) {
                    for (SizeType i = lo; i < hi; ++i) {
                        const auto above =
                            static_cast<uint8_t>(m_score[i] > threshold);
                        const auto r = static_cast<uint8_t>(m_score[i] > low)
                                       << 1U;
                        m_pre[i]   = 1U;
                        m_alive[i] = above | r;
                        count += above;
                        list[k] = static_cast<uint32_t>(i - lo);
                        k += above;
                    }
                } else {
                    for (SizeType i = lo; i < hi; ++i) {
                        const uint8_t p = prv[parent[i - lo]];
                        const auto above =
                            static_cast<uint8_t>(m_score[i] > threshold);
                        const auto a = static_cast<uint8_t>(p & above);
                        const auto r = static_cast<uint8_t>(
                            (p & 2U) &
                            (static_cast<uint8_t>(m_score[i] > low) << 1U));
                        m_pre[i]   = p & 1U;
                        m_alive[i] = a | r;
                        count += a;
                        list[k] = static_cast<uint32_t>(i - lo);
                        k += (p >> 1U) & above;
                    }
                }
                m_alive_count[s] = k;
            } else if (s == 0) {
                for (SizeType i = lo; i < hi; ++i) {
                    const auto a = static_cast<uint8_t>(m_score[i] > threshold);
                    m_alive[i]   = a;
                    count += a;
                }
            } else {
                for (SizeType i = lo; i < hi; ++i) {
                    const auto a = static_cast<uint8_t>(
                        prv[parent[i - lo]] &
                        static_cast<uint8_t>(m_score[i] > threshold));
                    m_alive[i] = a;
                    count += a;
                }
            }
            const double pop = m_unit[s] * static_cast<double>(count);
            c += s + 1 < m_nstages ? m_bp[s + 1] * pop : m_w * pop;
            if (count == 0 && !keep) {
                break;
            }
        }
        return c;
    }

    NoiseGenealogy m_g;
    SizeType m_nstages;
    SizeType m_n;
    double m_w;
    std::vector<double> m_bp;
    std::vector<double> m_unit;
    std::vector<SizeType> m_offset;
    const float* m_score;
    std::vector<float> m_schedule;
    std::vector<uint8_t> m_pre;
    std::vector<uint8_t> m_alive;
    std::vector<double> m_subtree;
    std::vector<uint32_t> m_alive_list;
    std::vector<SizeType> m_alive_count;
    std::vector<uint8_t> m_pre_spare;
    std::vector<uint8_t> m_alive_spare;
    std::vector<uint32_t> m_alive_list_spare;
    std::vector<SizeType> m_alive_count_spare;
};

double choose_moves(std::span<const double> dc_up,
                    std::span<const double> dp_up,
                    std::span<const double> dc_dn,
                    std::span<const double> dp_dn,
                    std::span<const uint8_t> room_dn,
                    double lam,
                    std::vector<int>& step) {
    double dp = 0.0;
    for (SizeType k = 0; k < step.size(); ++k) {
        const double gain_up = -dc_up[k] + (lam * dp_up[k]);
        const double gain_dn = room_dn[k] != 0
                                   ? (lam * dp_dn[k]) - dc_dn[k]
                                   : std::numeric_limits<double>::lowest();
        step[k]              = 0;
        if (gain_up > 0.0 && gain_up >= gain_dn) {
            step[k] = 1;
            dp += dp_up[k];
        } else if (gain_dn > 0.0) {
            step[k] = -1;
            dp += dp_dn[k];
        }
    }
    return dp;
}

std::vector<float> zscore_start(const SignalSample& signal,
                                std::span<const float> mean,
                                std::span<const float> sd,
                                double target) {
    const SizeType nstages = mean.size();
    const SizeType ntrials = std::min<SizeType>(signal.size(), 4096);
    std::vector<float> g(nstages);
    double lo = -2.0;
    double hi = 8.0;
    for (int i = 0; i < 24; ++i) {
        const double z = 0.5 * (lo + hi);
        for (SizeType s = 0; s < nstages; ++s) {
            g[s] = mean[s] - (static_cast<float>(z) * sd[s]);
        }
        (signal.pd(g, ntrials) < target ? lo : hi) = z;
    }
    for (SizeType s = 0; s < nstages; ++s) {
        g[s] = mean[s] - (static_cast<float>(hi) * sd[s]);
    }
    return g;
}

std::vector<float> smooth_start(std::span<const float> mean,
                                std::span<const float> sd) {
    constexpr std::array<float, 4> kX = {0.0F, 0.04F, 0.16F, 1.0F};
    constexpr std::array<float, 4> kZ = {2.0F, 0.0F, -0.1F, 1.7F};
    const SizeType nstages            = mean.size();
    std::vector<float> g(nstages);
    for (SizeType s = 0; s < nstages; ++s) {
        const float x = nstages > 1 ? static_cast<float>(s) /
                                          static_cast<float>(nstages - 1)
                                    : 0.0F;
        SizeType k    = 1;
        while (k + 1 < kX.size() && x > kX[k]) {
            ++k;
        }
        const float t = (x - kX[k - 1]) / (kX[k] - kX[k - 1]);
        const float z = kZ[k - 1] + (t * (kZ[k] - kZ[k - 1]));
        g[s]          = mean[s] - (z * sd[s]);
    }
    return g;
}

double normal_cdf(double x) {
    return 0.5 * std::erfc(-x / std::numbers::sqrt2);
}

double log_normal_cdf(double x) {
    if (x >= -25.0) {
        return std::log(normal_cdf(x));
    }
    const double u = -x / std::numbers::sqrt2;
    return (-u * u) - (0.5 * std::log(4.0 * std::numbers::pi)) - std::log(u) +
           std::log1p(-0.5 / (u * u));
}

double log_add_exp(double a, double b) {
    const double hi = std::max(a, b);
    return hi + std::log1p(std::exp(-std::abs(a - b)));
}

double log_m_transfer(double d, double m, double k_eff) {
    const double l2 = (d * m) - (0.5 * d * d) - std::log(k_eff);
    if (k_eff <= 1.0 + 1e-12) {
        return l2;
    }
    const double l1 = std::log(1.0 - (1.0 / k_eff)) + log_normal_cdf(m - d) -
                      log_normal_cdf(m);
    return log_add_exp(l1, l2);
}

double infer_effective_templates(double mu0, double d0) {
    double lo = 0.0;
    double hi = std::log(1e6);
    for (int iter = 0; iter < 22; ++iter) {
        const double mid = 0.5 * (lo + hi);
        const double km1 = std::expm1(mid);
        double v         = d0;
        for (int j = 0; j < 90; ++j) {
            const double x = -5.0 + ((static_cast<double>(j) + 0.5) / 6.0);
            const double log_phi_x = x >= 0.0 ? std::log1p(-normal_cdf(-x))
                                              : std::log(normal_cdf(x));
            v -= normal_cdf(x - d0) * std::expm1(km1 * log_phi_x) / 6.0;
        }
        (v < mu0 ? lo : hi) = mid;
    }
    return std::exp(lo);
}

std::pair<std::vector<double>, std::vector<uint8_t>>
solve_scalar_backward(std::span<const float> branching,
                      std::span<const double> d,
                      double w_terminal) {
    constexpr int kBins = 160;
    constexpr int kQuad = 40;
    const SizeType m    = branching.size();
    std::vector<double> b(m, 0.0);
    std::vector<uint8_t> has_b(m, 0U);
    std::vector<double> p_dist(kBins + 1, 0.0);
    std::vector<double> q_dist(kBins + 1, 0.0);
    std::vector<double> j_mom(kBins + 1, 0.0);
    std::vector<double> grid_exp(kBins + 1, 0.0);
    const double dx = 10.0 / static_cast<double>(kBins);
    for (int j = 0; j <= kBins; ++j) {
        grid_exp[j] = std::exp(dx * static_cast<double>(j));
    }
    std::array<double, kQuad> r_pts{};
    std::array<double, kQuad> t_pts{};
    std::array<double, kQuad> weight{};
    double w_sum = 0.0;
    for (int i = 0; i < kQuad; ++i) {
        r_pts[i]  = (14.0 * (static_cast<double>(i) + 0.5) /
                     static_cast<double>(kQuad)) -
                    7.0;
        weight[i] = std::exp(-0.5 * r_pts[i] * r_pts[i]);
        w_sum += weight[i];
    }
    for (double& w : weight) {
        w /= w_sum;
    }

    double log_a_cumul = 0.0;
    for (SizeType s = 0; s < m; ++s) {
        log_a_cumul +=
            std::log(std::max(static_cast<double>(branching[s]), 1e-12));
    }
    p_dist[0] = 1.0;
    if (w_terminal > 0.0) {
        b[m - 1]     = log_a_cumul + std::log(w_terminal);
        has_b[m - 1] = 1U;
    }
    for (SizeType s = m - 1; s-- > 0;) {
        const double log_b_next =
            std::log(std::max(static_cast<double>(branching[s + 1]), 1e-12));
        if (has_b[s + 1] == 0U) {
            b[s]     = log_a_cumul;
            has_b[s] = 1U;
            log_a_cumul -= log_b_next;
            continue;
        }
        const double dt  = std::max(0.0, (d[s + 1] * d[s + 1]) - (d[s] * d[s]));
        const double sig = std::sqrt(dt);
        double t_max     = std::numeric_limits<double>::lowest();
        for (int i = 0; i < kQuad; ++i) {
            t_pts[i] = sig * r_pts[i];
            t_max    = std::max(t_max, t_pts[i]);
        }
        double sw = 0.0;
        for (int i = 0; i < kQuad; ++i) {
            sw += std::exp(t_pts[i] - t_max) * weight[i];
        }
        const double shift = t_max + std::log(sw);

        double mass = 0.0;
        double mom  = 0.0;
        for (int j = 0; j <= kBins; ++j) {
            mass += p_dist[j];
            mom += p_dist[j] * grid_exp[j];
            q_dist[j] = mass;
            j_mom[j]  = mom;
        }
        const double a = std::exp(std::min(log_a_cumul - b[s + 1], 500.0));
        double y       = std::log(a + mom);
        for (int it = 0; it < 32; ++it) {
            double u_sum = 0.0;
            double v_sum = 0.0;
            for (int i = 0; i < kQuad; ++i) {
                const int j = std::min(
                    kBins,
                    static_cast<int>(std::floor((y - t_pts[i] + shift) / dx)));
                if (j >= 0) {
                    u_sum += weight[i] * q_dist[j];
                    v_sum += weight[i] * j_mom[j] * std::exp(t_pts[i] - shift);
                }
            }
            if (u_sum <= 1e-300) {
                break;
            }
            const double z = std::log((a + v_sum) / u_sum);
            if (std::abs(y - z) < 1e-10) {
                y = z;
                break;
            }
            y = z;
        }
        b[s]     = b[s + 1] + y;
        has_b[s] = 1U;
        std::ranges::fill(q_dist, 0.0);
        const double expm1_dx = std::expm1(dx);
        for (int i = 0; i < kQuad; ++i) {
            const double u = (t_pts[i] - shift - y) / dx;
            const int k    = static_cast<int>(std::floor(u));
            const double f =
                std::expm1((u - static_cast<double>(k)) * dx) / expm1_dx;
            const double c   = weight[i] * (1.0 - f);
            const double e   = weight[i] * f;
            const int start  = std::clamp(-k, 0, kBins + 1);
            const int finish = std::clamp(kBins - k, 0, kBins + 1);
            if (start > 0) {
                double head = 0.0;
                for (int j = 0; j < start; ++j) {
                    head += p_dist[j];
                }
                q_dist[0] += weight[i] * head;
            }
            for (int j = start; j < finish; ++j) {
                q_dist[j + k] += p_dist[j] * c;
                q_dist[j + k + 1] += p_dist[j] * e;
            }
            if (finish <= kBins) {
                double tail = 0.0;
                for (int j = finish; j <= kBins; ++j) {
                    tail += p_dist[j];
                }
                q_dist[kBins] += weight[i] * tail;
            }
        }
        p_dist.swap(q_dist);
        log_a_cumul -= log_b_next;
    }
    return {std::move(b), std::move(has_b)};
}

std::vector<float> analytical_start(const SignalSample& signal,
                                    std::span<const float> mean,
                                    std::span<const float> sd,
                                    std::span<const float> branching,
                                    double target,
                                    double w_terminal) {
    const SizeType m = mean.size();
    if (m < 2 || signal.size() < 2) {
        return {};
    }
    const double mu_last = std::max(static_cast<double>(mean[m - 1]), 1e-6);
    std::vector<double> d(m);
    for (SizeType s = 0; s < m; ++s) {
        d[s] = mu_last * std::sqrt(static_cast<double>(s + 2) /
                                   static_cast<double>(m + 1));
    }
    const auto [b, has_b] = solve_scalar_backward(branching, d, w_terminal);
    const double k_eff =
        infer_effective_templates(static_cast<double>(mean[0]), d[0]);
    const SizeType pilot = std::min<SizeType>(256, signal.size());
    std::vector<double> a(pilot, std::numeric_limits<double>::lowest());
    constexpr int kGrid = 80;
    std::array<double, kGrid + 1> tab{};
    for (SizeType s = 0; s < m; ++s) {
        if (has_b[s] == 0U) {
            continue;
        }
        const double x_lo =
            mean[s] > 16.0F
                ? std::max(0.0, static_cast<double>(mean[s]) -
                                    (6.0 * static_cast<double>(sd[s])))
                : 0.0;
        const double x_hi =
            std::max(16.0, static_cast<double>(mean[s]) +
                               (6.0 * static_cast<double>(sd[s])));
        const double span     = std::max(x_hi - x_lo, 1.0);
        const double step     = span / static_cast<double>(kGrid);
        const double inv_step = static_cast<double>(kGrid) / span;
        for (int j = 0; j <= kGrid; ++j) {
            tab[j] = b[s] - log_m_transfer(d[s], x_lo + (j * step), k_eff);
        }
        const double hi_clamp = static_cast<double>(kGrid) - 1e-4;
        for (SizeType i = 0; i < pilot; ++i) {
            const double u = std::clamp(
                (static_cast<double>(signal.score(i, s)) - x_lo) * inv_step,
                0.0, hi_clamp);
            const auto j = static_cast<int>(u);
            const double v =
                tab[j] + ((u - static_cast<double>(j)) * (tab[j + 1] - tab[j]));
            a[i] = std::max(a[i], v);
        }
    }
    const SizeType k_idx = std::min<SizeType>(
        static_cast<SizeType>(target * static_cast<double>(pilot)), pilot - 1);
    std::ranges::nth_element(a, a.begin() + static_cast<std::ptrdiff_t>(k_idx));
    const double ell = a[k_idx];
    if (!utils::is_finite(ell)) {
        return {};
    }
    std::vector<float> g(m, 0.0F);
    for (SizeType s = 0; s < m; ++s) {
        if (has_b[s] == 0U) {
            g[s] = mean[s] - (4.0F * sd[s]);
            continue;
        }
        double lo = 0.0;
        double hi = std::max(20.0, static_cast<double>(mean[s]) +
                                       (8.0 * static_cast<double>(sd[s])));
        const double rhs = b[s] - ell;
        while (log_m_transfer(d[s], hi, k_eff) < rhs && hi < 1e4) {
            hi *= 2.0;
        }
        for (int it = 0; it < 32; ++it) {
            const double mid = 0.5 * (lo + hi);
            (log_m_transfer(d[s], mid, k_eff) > rhs ? hi : lo) = mid;
        }
        const double floor_z =
            static_cast<double>(mean[s]) - (2.5 * static_cast<double>(sd[s]));
        g[s] = static_cast<float>(std::max(hi, floor_z));
        if (!utils::is_finite(g[s])) {
            return {};
        }
    }
    signal.pin_sd(g, target);
    for (const float v : g) {
        if (!utils::is_finite(v)) {
            return {};
        }
    }
    return g;
}

void validate_descent_config(const DescentConfig& config, SizeType nstages) {
    constexpr SizeType kMaxTrials = SizeType{1} << 20U;
    if (!utils::is_finite(config.fap) || config.fap < 0.0 ||
        config.fap >= 1.0) {
        throw std::invalid_argument("descent: fap must be in [0, 1)");
    }
    if (!utils::is_finite(config.final_threshold) ||
        config.final_threshold < 0.0F) {
        throw std::invalid_argument(
            "descent: final_threshold must be finite and >= 0");
    }
    if (config.nsignal == 0 || config.nsignal > kMaxTrials) {
        throw std::invalid_argument("descent: nsignal must be in [1, 2^20]");
    }
    for (SizeType i = 0; i < config.passes.size(); ++i) {
        const auto& pass = config.passes[i];
        if (pass.ntrials == 0 || pass.ntrials > kMaxTrials) {
            throw std::invalid_argument(
                "descent: pass ntrials must be in [1, 2^20]");
        }
        if (!utils::is_finite(pass.margin) || pass.margin <= 0.0F ||
            !utils::is_finite(pass.step) || pass.step <= 0.0F ||
            pass.step >= pass.margin ||
            (pass.margin - pass.step) <= kMarginGuard) {
            throw std::invalid_argument(
                "descent: pass margin/step must satisfy 0 < step < margin - 0.02");
        }
        if (pass.min_block == 0 || pass.min_block > pass.max_block) {
            throw std::invalid_argument(
                "descent: pass requires 1 <= min_block <= max_block");
        }
    }
    if (!config.start.empty()) {
        if (config.start.size() != nstages) {
            throw std::invalid_argument(
                "descent: start must have one starting threshold per stage");
        }
        if (!utils::all_finite(config.start)) {
            throw std::invalid_argument("descent: start must be finite");
        }
    }
}

} // namespace

SolverResult solve_descent(const BankEngine& engine,
                           const DescentConfig& config) {
    const auto t_start = std::chrono::steady_clock::now();
    engine.reset_telemetry();

    const auto& prob       = engine.problem();
    const SizeType nstages = engine.nstages();
    validate_descent_config(config, nstages);
    const uint64_t seed    = prob.seed;
    const auto& branching  = prob.branching_pattern;
    const double p         = static_cast<double>(prob.min_pd);
    const double w_term    = static_cast<double>(prob.w_terminal);
    const bool free_pd     = prob.pd_policy == PdPolicy::kFree;

    const SizeType nbank =
        config.nbank > 0 ? config.nbank : (SizeType{1} << 17U);
    const SizeType nnoise =
        config.nnoise > 0 ? config.nnoise : (SizeType{1} << 15U);
    const double target =
        config.disable_pin_guard
            ? p
            : std::min(1.0, p + (2.0 * std::sqrt(p * (1.0 - p) /
                                                 static_cast<double>(nbank))));

    float eff_floor = config.final_threshold;
    if (config.fap > 0.0) {
        const double ntemplates =
            is_pulsar_mode(prob.score_mode)
                ? static_cast<double>(engine.nbins() * engine.widths().size())
                : 1.0;
        eff_floor = std::max(eff_floor, fap_threshold(config.fap, ntemplates));
    }
    const bool has_floor = eff_floor > 0.0F;
    const float floor    = has_floor ? eff_floor
                                     : std::numeric_limits<float>::lowest();
    const int nthreads   = std::max(config.nthreads, 1);

    SolverResult out;
    out.solver_name = "descent";

    constexpr SizeType kAll         = SizeType{1} << 20U;
    std::vector<DescentPass> levels = {
        {SizeType{1} << 12U, 0.4F, 0.2F, 1, kAll},
        {SizeType{1} << 13U, 0.3F, 0.1F, 1, 32},
        {SizeType{1} << 13U, 0.2F, 0.05F, 1, 8}};
    const bool adaptive = config.passes.empty();

    SignalSample signal(engine.simulate_h1_scores(
                            config.nsignal,
                            rng::derive_seed(seed, kSignalDescent)),
                        nstages, config.nsignal);

    double ceiling = 1.0;
    if (has_floor) {
        ceiling = signal.ceiling(floor);
        out.diagnostics.emplace_back("pd_ceiling", ceiling);
        if (ceiling < target) {
            out.claimed_pd = ceiling;
            out.delivery   = Delivery::kShort;
            return out;
        }
    }

    const auto [mean, sd] = signal.moments();

    const auto pin_to = [&](std::vector<float>& schedule, double target_pd) {
        schedule[nstages - 1] = std::max(schedule[nstages - 1], floor);
        if (has_floor && schedule[nstages - 1] <= floor) {
            schedule[nstages - 1] = floor;
            const float rest =
                signal.pin_shift(schedule, target_pd, nstages - 1);
            for (SizeType s = 0; s + 1 < nstages; ++s) {
                schedule[s] += rest;
            }
            return;
        }
        const float shift = signal.pin_shift(schedule, target_pd, nstages);
        if (schedule[nstages - 1] + shift >= floor) {
            for (SizeType s = 0; s < nstages; ++s) {
                schedule[s] += shift;
            }
            return;
        }
        schedule[nstages - 1] = floor;
        const float rest = signal.pin_shift(schedule, target_pd, nstages - 1);
        for (SizeType s = 0; s + 1 < nstages; ++s) {
            schedule[s] += rest;
        }
    };
    const auto pin = [&](std::vector<float>& schedule) {
        pin_to(schedule, target);
    };

    const double se_search =
        std::sqrt(target * (1.0 - target) / static_cast<double>(signal.size()));
    const double interior_margin =
        std::max(0.15 * std::min(target, 1.0 - target), 6.0 * se_search);

    bool flat_or_interior_start = false;
    bool chose_analytical       = false;
    std::vector<float> g_analytical;
    std::vector<float> g;

    if (config.start.empty()) {
        g = zscore_start(signal, mean, sd, target);
        pin(g);
        std::vector<float> smooth = smooth_start(mean, sd);
        pin(smooth);
        std::vector<float> analytical =
            analytical_start(signal, mean, sd, branching, target, w_term);
        const bool has_analytical = !analytical.empty();
        if (has_analytical) {
            pin(analytical);
            g_analytical = analytical;
        }

        const uint64_t noise_seed = rng::derive_seed(seed, kNoiseStart);
        const auto cost_of        = [&](const std::vector<float>& schedule) {
            return total_cost(
                engine.evaluate_schedule(schedule, kStartTrials, noise_seed, true)
                    .back(),
                w_term);
        };
        const double cost_flat       = cost_of(g);
        const double cost_smooth     = cost_of(smooth);
        const double cost_analytical = has_analytical
                                           ? cost_of(analytical)
                                           : std::numeric_limits<double>::max();
        const double best_shaped = std::min(cost_smooth, cost_analytical);
        out.diagnostics.emplace_back("start_cost_ratio",
                                     best_shaped / cost_flat);
        if (has_analytical) {
            out.diagnostics.emplace_back("start_analytical_ratio",
                                         cost_analytical / cost_flat);
        }

        int start_kind   = 0;
        double best_rank = cost_flat;
        if (!free_pd) {
            if (cost_smooth < best_rank) {
                g          = std::move(smooth);
                best_rank  = cost_smooth;
                start_kind = 1;
            }
            if (has_analytical && cost_analytical < best_rank) {
                g          = std::move(analytical);
                best_rank  = cost_analytical;
                start_kind = 2;
            }
            flat_or_interior_start = (start_kind == 0);
        } else {
            const double pd_flat     = signal.pd(g, signal.size());
            const double pd_smooth   = signal.pd(smooth, signal.size());
            const double rank_flat   = cost_flat / std::max(pd_flat, 1e-9);
            const double rank_smooth = cost_smooth / std::max(pd_smooth, 1e-9);
            best_rank                = rank_flat;
            if (rank_smooth < best_rank) {
                g          = std::move(smooth);
                best_rank  = rank_smooth;
                start_kind = 1;
            }
            if (has_analytical) {
                const double pd_ana = signal.pd(analytical, signal.size());
                const double rank_ana =
                    cost_analytical / std::max(pd_ana, 1e-9);
                if (rank_ana < best_rank) {
                    g          = std::move(analytical);
                    best_rank  = rank_ana;
                    start_kind = 2;
                }
            }
            const double p_max = std::min(0.995, has_floor ? ceiling : 1.0);
            const double p_first =
                std::min(p_max, std::max(target * 1.4, target + 0.03));
            const auto probe_flat = [&](double p_try) {
                std::vector<float> cand = zscore_start(signal, mean, sd, p_try);
                pin_to(cand, p_try);
                const double pd_c = signal.pd(cand, signal.size());
                const double rk   = cost_of(cand) / std::max(pd_c, 1e-9);
                return std::tuple{std::move(cand), pd_c, rk};
            };
            if (p_first > target + 1e-4) {
                auto [cand1, pd1, rk1] = probe_flat(p_first);
                if (rk1 < rank_flat) {
                    std::vector<std::pair<double, double>> pts = {
                        {target, rank_flat}, {p_first, rk1}};
                    double best_p = p_first;
                    if (rk1 < best_rank) {
                        g          = std::move(cand1);
                        best_rank  = rk1;
                        best_p     = p_first;
                        start_kind = 0;
                    }
                    constexpr std::array<double, 9> kLadder = {
                        0.14, 0.22, 0.35, 0.50, 0.65, 0.80, 0.90, 0.96, 0.995};
                    for (double p_raw : kLadder) {
                        const double p_try = std::min(p_raw, p_max);
                        if (p_try <= pts.back().first + 0.01) {
                            continue;
                        }
                        auto [cand, pd_c, rk] = probe_flat(p_try);
                        pts.emplace_back(p_try, rk);
                        if (rk < best_rank) {
                            g          = std::move(cand);
                            best_rank  = rk;
                            best_p     = p_try;
                            start_kind = 0;
                        } else if (rk > 1.02 * best_rank) {
                            break;
                        }
                        if (p_try >= p_max - 1e-4) {
                            break;
                        }
                    }
                    SizeType ibest = 0;
                    for (SizeType i = 1; i < pts.size(); ++i) {
                        if (pts[i].second < pts[ibest].second) {
                            ibest = i;
                        }
                    }
                    double p_lo = ibest > 0 ? pts[ibest - 1].first : target;
                    double p_hi =
                        ibest + 1 < pts.size() ? pts[ibest + 1].first : p_max;
                    double p_mid = pts[ibest].first;
                    for (int iter = 0; iter < 3; ++iter) {
                        const double p_try = (p_hi - p_mid > p_mid - p_lo)
                                                 ? 0.5 * (p_mid + p_hi)
                                                 : 0.5 * (p_lo + p_mid);
                        if (std::abs(p_try - p_mid) < 0.005) {
                            break;
                        }
                        auto [cand, pd_c, rk] = probe_flat(p_try);
                        if (rk < best_rank) {
                            if (p_try < p_mid) {
                                p_hi = p_mid;
                            } else {
                                p_lo = p_mid;
                            }
                            p_mid      = p_try;
                            g          = std::move(cand);
                            best_rank  = rk;
                            best_p     = p_try;
                            start_kind = 0;
                        } else if (p_try < p_mid) {
                            p_lo = p_try;
                        } else {
                            p_hi = p_try;
                        }
                    }
                    if (best_p > target + 1e-4) {
                        std::vector<float> smooth_hi = smooth_start(mean, sd);
                        pin_to(smooth_hi, best_p);
                        const double pd_sh =
                            signal.pd(smooth_hi, signal.size());
                        const double rk_sh =
                            cost_of(smooth_hi) / std::max(pd_sh, 1e-9);
                        if (rk_sh < best_rank) {
                            g          = std::move(smooth_hi);
                            best_rank  = rk_sh;
                            start_kind = 1;
                        }
                        std::vector<float> ana_hi = analytical_start(
                            signal, mean, sd, branching, best_p, w_term);
                        if (!ana_hi.empty()) {
                            pin_to(ana_hi, best_p);
                            const double pd_ah =
                                signal.pd(ana_hi, signal.size());
                            const double rk_ah =
                                cost_of(ana_hi) / std::max(pd_ah, 1e-9);
                            if (rk_ah < best_rank) {
                                g          = std::move(ana_hi);
                                best_rank  = rk_ah;
                                start_kind = 2;
                            }
                        }
                    }
                }
            }
            const double pd_start = signal.pd(g, signal.size());
            flat_or_interior_start =
                (start_kind == 0) || (pd_start > target + interior_margin);
        }
        chose_analytical = (start_kind == 2);
        out.diagnostics.emplace_back("start_kind",
                                     static_cast<double>(start_kind));
    } else {
        g = config.start;
        if (config.start_zscores) {
            for (SizeType s = 0; s < nstages; ++s) {
                g[s] = mean[s] - (config.start[s] * sd[s]);
            }
        }
        if (free_pd) {
            g[nstages - 1] = std::max(g[nstages - 1], floor);
            if (signal.pd(g, signal.size()) < target) {
                pin(g);
            }
        } else {
            pin(g);
        }
    }

    if (adaptive && flat_or_interior_start) {
        levels.insert(levels.begin(),
                      {SizeType{1} << 12U, 0.8F, 0.4F, 1, kAll});
    }
    const auto& passes       = adaptive ? levels : config.passes;
    const double repeat_drop = (free_pd && flat_or_interior_start)
                                   ? 0.05
                                   : (chose_analytical ? 0.10 : kRepeatDrop);

    std::vector<SizeType> scales;
    if (free_pd && nstages > 1) {
        scales.push_back(nstages);
    }
    for (SizeType size = std::bit_ceil(std::max<SizeType>(nstages, 2)) / 2;
         size >= 1; size /= 2) {
        scales.push_back(size);
    }

    SizeType nmoves = 0;
    bool repeat     = false;
    std::vector<double> dc_up, dc_dn, dp_up, dp_dn;
    std::vector<float> g_ref(nstages);
    std::vector<float> candidate(nstages);
    SizeType ipass = 0;

    for (SizeType ilevel = 0; ilevel < 2 * passes.size(); ++ilevel) {
        const auto& pass = passes[ilevel / 2];
        if (ilevel % 2 == 1 && !repeat) {
            continue;
        }
        const float d = pass.step;
        std::vector<float> down(nstages, d);
        for (SizeType s = 0; s < nstages; ++s) {
            g_ref[s] = g[s] - pass.margin;
        }
        NoiseBank bank(
            engine.simulate_h0_genealogy(
                g_ref, pass.ntrials,
                rng::derive_seed(seed, kNoiseDescent + ipass)),
            branching, w_term);
        signal.prepare_pass(g_ref);
        double cost   = bank.evaluate(g, d);
        double pd_cur = free_pd ? signal.pd_active(g) : target;
        bank.accept(g);
        const double rank_begin =
            free_pd ? (cost / std::max(pd_cur, 1e-9)) : cost;

        for (const SizeType size : scales) {
            const bool is_global_shift = free_pd && size == nstages;
            if (!is_global_shift &&
                (size > pass.max_block || size < pass.min_block)) {
                continue;
            }
            const auto blocks = make_blocks(
                nstages, size,
                (ipass % 2 == 1 && size > 1 && !is_global_shift) ? size / 2
                                                                 : 0);
            if (has_floor) {
                down[nstages - 1] = std::clamp(g[nstages - 1] - floor, 0.0F, d);
            }
            bank.block_deltas(blocks, d, down, dc_up, dc_dn, nthreads);
            signal.block_deltas(g, blocks, d, down, dp_up, dp_dn, nthreads);

            std::vector<uint8_t> room(blocks.size());
            double saved = 0.0;
            double lost  = 0.0;
            for (SizeType k = 0; k < blocks.size(); ++k) {
                bool ok = true;
                for (SizeType s = blocks[k].a; s < blocks[k].b && ok; ++s) {
                    ok = g[s] - down[s] > g_ref[s] + kMarginGuard;
                }
                room[k] = ok ? 1 : 0;
                saved -= dc_up[k];
                lost -= dp_up[k];
            }
            std::vector<int> step(blocks.size(), 0);
            bool binds = !free_pd;
            if (!free_pd) {
                double lo  = 0.0;
                double hi  = -1.0;
                double lam = std::max(saved / std::max(lost, 1e-12), 1e-9);
                for (int i = 0; i < 60; ++i) {
                    const double dp = choose_moves(dc_up, dp_up, dc_dn, dp_dn,
                                                   room, lam, step);
                    if (dp < 0.0) {
                        lo  = lam;
                        lam = hi < 0.0 ? lam * 2.0 : 0.5 * (lo + hi);
                    } else {
                        hi  = lam;
                        lam = 0.5 * (lo + hi);
                    }
                }
                choose_moves(dc_up, dp_up, dc_dn, dp_dn, room,
                             hi < 0.0 ? lam : hi, step);
            } else {
                const double lam_lo  = cost / std::max(pd_cur, 1e-9);
                const double dp_free = choose_moves(dc_up, dp_up, dc_dn, dp_dn,
                                                    room, lam_lo, step);
                binds                = (pd_cur + dp_free) < target;
                if (binds) {
                    const double need = target - pd_cur;
                    double lo         = lam_lo;
                    double hi         = -1.0;
                    double lam =
                        std::max({lam_lo * 2.0, saved / std::max(lost, 1e-12),
                                  lo + 1e-9});
                    for (int i = 0; i < 60; ++i) {
                        const double dp = choose_moves(dc_up, dp_up, dc_dn,
                                                       dp_dn, room, lam, step);
                        if (dp < need) {
                            lo  = lam;
                            lam = hi < 0.0 ? lam * 2.0 : 0.5 * (lo + hi);
                        } else {
                            hi  = lam;
                            lam = 0.5 * (lo + hi);
                        }
                    }
                    choose_moves(dc_up, dp_up, dc_dn, dp_dn, room,
                                 hi < 0.0 ? lam : hi, step);
                }
            }
            if (std::ranges::all_of(step, [](int s) { return s == 0; })) {
                continue;
            }
            candidate = g;
            for (SizeType k = 0; k < blocks.size(); ++k) {
                for (SizeType s = blocks[k].a; s < blocks[k].b; ++s) {
                    candidate[s] +=
                        step[k] > 0 ? d : (step[k] < 0 ? -down[s] : 0.0F);
                }
            }
            candidate[nstages - 1] = std::max(candidate[nstages - 1], floor);
            double pd_cand         = target;
            if (!free_pd || binds) {
                pin(candidate);
            } else {
                bool above_pre = true;
                for (SizeType s = 0; s < nstages && above_pre; ++s) {
                    above_pre = candidate[s] > g_ref[s];
                }
                if (!above_pre) {
                    continue;
                }
                pd_cand = signal.pd_active(candidate);
                if (pd_cand < target) {
                    pin(candidate);
                    binds = true;
                }
            }
            bool above = true;
            for (SizeType s = 0; s < nstages && above; ++s) {
                above = candidate[s] > g_ref[s];
            }
            if (!above) {
                continue;
            }
            if (free_pd && binds) {
                pd_cand = signal.pd_active(candidate);
            }
            const double cost_candidate = bank.evaluate(candidate, d);
            const double rank_candidate =
                free_pd ? (cost_candidate / std::max(pd_cand, 1e-9))
                        : cost_candidate;
            const double rank_cur =
                free_pd ? (cost / std::max(pd_cur, 1e-9)) : cost;
            if (rank_candidate < kAccept * rank_cur) {
                bank.accept(candidate);
                g      = candidate;
                cost   = cost_candidate;
                pd_cur = pd_cand;
                ++nmoves;
            } else {
                bank.reject();
            }
        }
        ++ipass;
        const double rank_end =
            free_pd ? (cost / std::max(pd_cur, 1e-9)) : cost;
        repeat = adaptive && ilevel % 2 == 0 &&
                 rank_end < (1.0 - repeat_drop) * rank_begin;
    }

    out.search_thresholds = g;
    const double search_pd = signal.pd(g, signal.size());

    // Fresh pin + optional 2-bit union paired audit
    const SizeType n        = nbank;
    const bool interior     = free_pd && (search_pd > target + interior_margin);
    const uint64_t pin_seed = rng::derive_seed(seed, kBankPin);
    std::unique_ptr<SignalBank> pin_bank;
    const auto get_pin_bank = [&]() -> const SignalBank& {
        if (!pin_bank) {
            pin_bank = engine.make_signal_bank(n, pin_seed);
        }
        return *pin_bank;
    };
    const auto pin_on_bank = [&](std::vector<float>& sched,
                                 bool is_interior) -> std::pair<float, double> {
        constexpr float kPinCut = -0.5F;
        float applied_shift     = 0.0F;
        double pd_bank          = target;
        const auto count_above  = [&](const std::vector<float>& margins,
                                      float sh) {
            SizeType cnt = 0;
            for (const float m : margins) {
                cnt += m > sh ? 1 : 0;
            }
            return static_cast<double>(cnt) / static_cast<double>(n);
        };
        if (!has_floor) {
            auto margins = engine.h1_margins_above(sched, kPinCut, n, pin_seed);
            const SizeType required =
                std::clamp<SizeType>(static_cast<SizeType>(std::ceil(
                                         target * static_cast<double>(n))),
                                     1, n);
            const auto rank =
                margins.begin() + static_cast<std::ptrdiff_t>(n - required);
            std::ranges::nth_element(margins, rank);
            if (*rank > kPinCut) {
                applied_shift =
                    std::nextafter(*rank, std::numeric_limits<float>::lowest());
                if (is_interior) {
                    applied_shift = std::min(0.0F, applied_shift);
                }
                pd_bank = count_above(margins, applied_shift);
            } else {
                auto full     = get_pin_bank().margins(sched);
                applied_shift = SignalSample::shift_of(full, target);
                if (is_interior) {
                    applied_shift = std::min(0.0F, applied_shift);
                }
                pd_bank = count_above(full, applied_shift);
            }
            for (SizeType s = 0; s < nstages; ++s) {
                sched[s] += applied_shift;
            }
            return {applied_shift, pd_bank};
        }
        const auto& bank     = get_pin_bank();
        const bool lock_last = sched[nstages - 1] <= floor;
        std::vector<float> full_margins;
        if (!lock_last) {
            full_margins  = bank.margins(sched);
            applied_shift = SignalSample::shift_of(full_margins, target);
            if (is_interior) {
                applied_shift = std::min(0.0F, applied_shift);
            }
        }
        if (!lock_last && sched[nstages - 1] + applied_shift >= floor) {
            pd_bank = count_above(full_margins, applied_shift);
            for (SizeType s = 0; s < nstages; ++s) {
                sched[s] += applied_shift;
            }
            return {applied_shift, pd_bank};
        }
        sched[nstages - 1] = floor;
        applied_shift      = 0.0F;
        if (nstages > 1) {
            std::vector<float> probe = sched;
            probe[nstages - 1]       = std::numeric_limits<float>::lowest();
            auto margins             = bank.margins(probe);
            std::vector<float> last(nstages,
                                    std::numeric_limits<float>::lowest());
            last[nstages - 1] = floor;
            const auto above  = bank.margins(last);
            for (SizeType t = 0; t < n; ++t) {
                if (above[t] <= 0.0F) {
                    margins[t] = std::numeric_limits<float>::lowest();
                }
            }
            float shift = SignalSample::shift_of(margins, target);
            if (is_interior) {
                shift = std::min(0.0F, shift);
            }
            if (utils::is_finite(shift) &&
                shift > std::numeric_limits<float>::lowest() / 2.0F) {
                applied_shift = shift;
                for (SizeType s = 0; s + 1 < nstages; ++s) {
                    sched[s] += applied_shift;
                }
            }
            pd_bank = count_above(margins, applied_shift);
        } else {
            pd_bank = count_above(bank.margins(sched), 0.0F);
        }
        return {applied_shift, pd_bank};
    };

    auto [pin_shift, pd_base_pin] = pin_on_bank(g, interior);

    bool audit_ran      = false;
    bool audit_accepted = false;
    double audit_delta  = 0.0;
    double audit_se     = 0.0;
    double audit_eff_r  = 0.0;
    if (config.start.empty() && !g_analytical.empty() && nstages >= 2 &&
        nnoise >= 2) {
        std::vector<float> ana_ref;
        if (interior) {
            ana_ref = analytical_start(signal, mean, sd, branching, search_pd,
                                       w_term);
            if (!ana_ref.empty()) {
                pin_to(ana_ref, search_pd);
            }
        } else {
            ana_ref = g_analytical;
        }
        if (!ana_ref.empty()) {
            const auto& g_desc_search = out.search_thresholds;
            const uint64_t prop_seed  = rng::derive_seed(seed, kNoiseProp);
            const auto prop_rank      = [&](const std::vector<float>& sched,
                                            double pd_s) {
                const double c = total_cost(
                    engine.evaluate_schedule(sched, kStartTrials, prop_seed, true)
                        .back(),
                    w_term);
                return free_pd ? (c / std::max(pd_s, 1e-9)) : c;
            };
            const double desc_prop_rk = prop_rank(g_desc_search, search_pd);
            std::vector<float> best_cand;
            double best_prop_rk = std::numeric_limits<double>::max();
            for (const float t_step : {0.25F, 0.5F, 1.0F}) {
                std::vector<float> cand(nstages);
                if (t_step >= 1.0F) {
                    cand = ana_ref;
                } else {
                    for (SizeType s = 0; s < nstages; ++s) {
                        cand[s] = g_desc_search[s] +
                                  (t_step * (ana_ref[s] - g_desc_search[s]));
                    }
                    const double p_pin = interior ? search_pd : target;
                    signal.pin_sd(cand, p_pin);
                    pin_to(cand, p_pin);
                }
                const double pd_c =
                    free_pd ? signal.pd(cand, signal.size()) : target;
                const double rk = prop_rank(cand, pd_c);
                if (rk < best_prop_rk) {
                    best_prop_rk = rk;
                    best_cand    = std::move(cand);
                }
            }
            float max_diff = 0.0F;
            for (SizeType s = 0; s < nstages; ++s) {
                max_diff = std::max(max_diff,
                                    std::abs(best_cand[s] - g_desc_search[s]));
            }
            if (max_diff >= 1e-3F && best_prop_rk < desc_prop_rk) {
                std::vector<float> g_cand      = best_cand;
                auto [cand_shift, pd_cand_pin] = pin_on_bank(g_cand, interior);
                const double r_ratio =
                    (!free_pd || !interior)
                        ? 1.0
                        : (pd_cand_pin / std::max(pd_base_pin, 1e-9));
                const auto audit = engine.paired_union_audit(
                    g, g_cand, r_ratio, w_term, nnoise,
                    rng::derive_seed(seed, kNoiseAudit));
                audit_ran   = true;
                audit_delta = audit.delta;
                audit_se =
                    std::sqrt(std::max({0.0, audit.v_hat, audit.v_root}));
                audit_eff_r = audit.eff_roots;
                audit_accepted =
                    (audit.delta + (kAuditKappa * audit_se) < 0.0) &&
                    (audit.eff_roots >= kAuditMinEffRoots) &&
                    (audit.max_root_share <= kAuditMaxRootShare);
                if (audit_accepted) {
                    g                     = std::move(g_cand);
                    pin_shift             = cand_shift;
                    out.search_thresholds = std::move(best_cand);
                }
            }
        }
    }

    const SizeType cnt = engine.count_h1_survivors(
        g, n, rng::derive_seed(seed, kBankReport));
    out.claimed_pd = static_cast<double>(cnt) / static_cast<double>(n);
    out.pd_se =
        std::sqrt(out.claimed_pd * (1.0 - out.claimed_pd) /
                  static_cast<double>(n));
    out.pd_trials = n;
    out.eval_states = engine.evaluate_schedule(
        g, nnoise, rng::derive_seed(seed, kNoiseReport), /*h0_only=*/true);
    out.claimed_c = total_cost(out.eval_states.back(), w_term);
    out.claimed_cost =
        out.claimed_pd > 0.0
            ? (out.claimed_c / out.claimed_pd)
            : std::numeric_limits<double>::max();

    double peak = 0.0;
    for (const auto& st : out.eval_states) {
        if (!st.is_empty) {
            peak = std::max(peak, static_cast<double>(st.complexity));
        }
    }
    out.peak_n = peak;

    out.zscores.resize(nstages);
    for (SizeType s = 0; s < nstages; ++s) {
        out.zscores[s] = (mean[s] - g[s]) / sd[s];
    }
    if (!utils::all_finite(out.zscores)) {
        out.zscores.clear();
    }
    out.thresholds = std::move(g);
    out.diagnostics.emplace_back("descent_passes", static_cast<double>(ipass));
    out.diagnostics.emplace_back("descent_moves", static_cast<double>(nmoves));
    out.diagnostics.emplace_back("pin_shift", static_cast<double>(pin_shift));
    out.diagnostics.emplace_back("audit_ran", audit_ran ? 1.0 : 0.0);
    out.diagnostics.emplace_back("audit_accepted", audit_accepted ? 1.0 : 0.0);
    if (audit_ran) {
        out.diagnostics.emplace_back("audit_delta", audit_delta);
        out.diagnostics.emplace_back("audit_se", audit_se);
        out.diagnostics.emplace_back("audit_eff_roots", audit_eff_r);
    }
    out.delivery = (out.claimed_pd >= p)
                       ? Delivery::kMet
                       : (out.claimed_pd >= 0.9 * p ? Delivery::kWithinTolerance
                                                    : Delivery::kShort);

    const auto t_end = std::chrono::steady_clock::now();
    out.telemetry    = engine.telemetry();
    out.telemetry.solve_ms =
        std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return out;
}

} // namespace dts
