#include "cuda/scorers_cuda.cuh"

namespace dts::cuda {

template struct ScorerLaunch<RegScorer<32, 16>>;
template struct ScorerLaunch<RegScorer<64, 16>>;
template struct ScorerLaunch<RegScorer<64, 32>>;
template struct ScorerLaunch<RegScorer<128, 16>>;
template struct ScorerLaunch<RegScorer<128, 32>>;
template struct ScorerLaunch<RegScorer<128, 64>>;

template struct ScorerLaunch<ScalarScorer<false>>;
template struct ScorerLaunch<ScalarScorer<true>>;

} // namespace dts::cuda
