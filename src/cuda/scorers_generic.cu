#include "cuda/scorers_cuda.cuh"

namespace dts::cuda {

template struct ScorerLaunch<GenericScorer<32>>;
template struct ScorerLaunch<GenericScorer<64>>;
template struct ScorerLaunch<GenericScorer<128>>;
template struct ScorerLaunch<GenericScorer<256>>;
template struct ScorerLaunch<GenericScorer<512>>;
template struct ScorerLaunch<GenericScorer<1024>>;

template struct ScorerLaunch<GenericScorer<32, true, false>>;
template struct ScorerLaunch<GenericScorer<64, true, false>>;
template struct ScorerLaunch<GenericScorer<128, true, false>>;
template struct ScorerLaunch<GenericScorer<256, true, false>>;
template struct ScorerLaunch<GenericScorer<512, true, false>>;
template struct ScorerLaunch<GenericScorer<1024, true, false>>;

template struct ScorerLaunch<GenericScorer<32, true, true>>;
template struct ScorerLaunch<GenericScorer<64, true, true>>;
template struct ScorerLaunch<GenericScorer<128, true, true>>;
template struct ScorerLaunch<GenericScorer<256, true, true>>;
template struct ScorerLaunch<GenericScorer<512, true, true>>;
template struct ScorerLaunch<GenericScorer<1024, true, true>>;

} // namespace dts::cuda
