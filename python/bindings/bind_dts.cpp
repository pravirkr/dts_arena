#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "dts/bank.hpp"
#include "dts/evaluator.hpp"
#include "dts/keyed_rng.hpp"
#include "dts/problem.hpp"
#include "dts/scorer.hpp"
#include "dts/solver.hpp"
#include "dts/types.hpp"

namespace py = pybind11;

namespace {

std::vector<float> to_f32_vec(const py::array_t<float, py::array::c_style | py::array::forcecast>& arr) {
    const auto buf = arr.request();
    const auto* p  = static_cast<const float*>(buf.ptr);
    return std::vector<float>(p, p + buf.size);
}

py::array_t<float> vec_to_np_f32(const std::vector<float>& v) {
    py::array_t<float> out(static_cast<py::ssize_t>(v.size()));
    if (!v.empty()) {
        std::copy(v.begin(), v.end(), out.mutable_data());
    }
    return out;
}

py::array_t<double> vec_to_np_f64(const std::vector<double>& v) {
    py::array_t<double> out(static_cast<py::ssize_t>(v.size()));
    if (!v.empty()) {
        std::copy(v.begin(), v.end(), out.mutable_data());
    }
    return out;
}

py::dict telemetry_to_dict(const dts::Telemetry& t) {
    py::dict d;
    d["solve_ms"]        = t.solve_ms;
    d["host_gpu_syncs"]  = t.host_gpu_syncs;
    d["peak_ram_bytes"]  = t.peak_ram_bytes;
    d["peak_vram_bytes"] = t.peak_vram_bytes;
    return d;
}

py::dict solver_result_to_dict(const dts::SolverResult& r) {
    py::dict d;
    d["solver_name"]       = r.solver_name;
    d["thresholds"]        = vec_to_np_f32(r.thresholds);
    d["zscores"]           = vec_to_np_f32(r.zscores);
    d["search_thresholds"] = vec_to_np_f32(r.search_thresholds);
    d["claimed_c"]         = r.claimed_c;
    d["claimed_pd"]        = r.claimed_pd;
    d["claimed_cost"]      = r.claimed_cost;
    d["pd_se"]             = r.pd_se;
    d["pd_trials"]         = r.pd_trials;
    d["peak_n"]            = r.peak_n;
    d["delivery"]          = dts::delivery_to_string(r.delivery);
    d["telemetry"]         = telemetry_to_dict(r.telemetry);
    py::dict diag;
    for (const auto& [k, v] : r.diagnostics) {
        diag[py::str(k)] = v;
    }
    d["diagnostics"] = diag;
    return d;
}

py::dict eval_report_to_dict(const dts::EvalReport& r) {
    py::dict d;
    d["real_c"]       = r.real_c;
    d["real_pd"]      = r.real_pd;
    d["real_pd_se"]   = r.real_pd_se;
    d["real_cost"]    = r.real_cost;
    d["peak_n"]       = r.peak_n;
    d["peak_stage"]   = r.peak_stage;
    d["claimed_c"]    = r.claimed_c;
    d["claimed_pd"]   = r.claimed_pd;
    d["wc_c_error"]   = r.wc_c_error;
    d["wc_pd_error"]  = r.wc_pd_error;
    d["stage_n"]      = vec_to_np_f64(r.stage_n);
    d["stage_scored"] = vec_to_np_f64(r.stage_scored);
    d["telemetry"]    = telemetry_to_dict(r.telemetry);
    return d;
}

py::dict multi_shape_to_dict(const dts::MultiShapeReport& r) {
    py::dict d;
    d["real_c"]        = r.real_c;
    d["peak_n"]        = r.peak_n;
    d["shape_names"]   = r.shape_names;
    d["shape_pds"]     = vec_to_np_f64(r.shape_pds);
    d["shape_pd_ses"]  = vec_to_np_f64(r.shape_pd_ses);
    d["shape_l"]       = vec_to_np_f64(r.shape_l);
    d["max_l"]         = r.max_l;
    d["worst_l_shape"] = r.worst_l_shape;
    d["stage_scored"]  = vec_to_np_f64(r.stage_scored);
    d["telemetry"]     = telemetry_to_dict(r.telemetry);
    return d;
}

} // namespace

PYBIND11_MODULE(_dts, m) {
    m.doc() = "dts_arena: Standalone CPU + CUDA Dynamic Threshold Scheme core";

    m.def("cuda_available", &dts::cuda_available,
          "Return True if this build has CUDA support enabled.");

    // Helper functions exposed for parity verification
    m.def("generate_box_widths", &dts::generate_box_widths, py::arg("nbins"),
          py::arg("ducy_max"), py::arg("wtsp"));

    m.def(
        "fill_erf_profile",
        [](dts::SizeType nbins, float ducy, float center) {
            std::vector<float> p(nbins, 0.0F);
            dts::fill_erf_profile(p, nbins, ducy, center);
            return vec_to_np_f32(p);
        },
        py::arg("nbins"), py::arg("ducy"), py::arg("center") = 0.5F);

    m.def(
        "fill_double_profile",
        [](dts::SizeType nbins, float ducy1, float ducy2, float sep,
           float amp_ratio, float center1) {
            std::vector<float> p(nbins, 0.0F);
            dts::fill_double_profile(p, nbins, ducy1, ducy2, sep, amp_ratio,
                                     center1);
            return vec_to_np_f32(p);
        },
        py::arg("nbins"), py::arg("ducy1"), py::arg("ducy2"), py::arg("sep"),
        py::arg("amp_ratio"), py::arg("center1") = 0.25F);

    m.def(
        "compute_profile_s0",
        [](py::array_t<float, py::array::c_style | py::array::forcecast> prof,
           const std::vector<dts::SizeType>& widths) {
            const auto v = to_f32_vec(prof);
            return dts::compute_profile_s0(v, widths);
        },
        py::arg("profile"), py::arg("widths"));

    m.def("wlse_stage_tau", &dts::wlse_stage_tau, py::arg("snr_ref"),
          py::arg("stage"), py::arg("nstages"), py::arg("tau_scale") = 1.0);

    m.def(
        "compute_wlse_priors",
        [](dts::SizeType nbins, const std::vector<dts::SizeType>& widths,
           const std::string& mode, const std::vector<float>& custom_priors) {
            const auto res = dts::compute_wlse_priors(
                nbins, widths, dts::score_mode_from_string(mode),
                custom_priors);
            return vec_to_np_f32(res);
        },
        py::arg("nbins"), py::arg("widths"), py::arg("mode"),
        py::arg("custom_priors") = std::vector<float>{});

    m.def("calibrate_red_noise_q", &dts::calibrate_red_noise_q,
          py::arg("nbins"), py::arg("max_width"), py::arg("alpha"),
          py::arg("target_sd"));

    m.def(
        "score_profiles",
        [](py::array_t<float, py::array::c_style | py::array::forcecast> folds,
           const std::vector<dts::SizeType>& widths, const std::string& mode,
           float stdnoise, float wlse_tau,
           const std::vector<float>& wlse_priors, const std::string& exec,
           bool wlse_sfu_exp, int nthreads, int device_id) {
            const auto buf = folds.request();
            if (buf.ndim != 2) {
                throw std::invalid_argument("folds must be 2D (nprofiles, nbins)");
            }
            const auto nprofiles = static_cast<dts::SizeType>(buf.shape[0]);
            const auto nbins     = static_cast<dts::SizeType>(buf.shape[1]);
            const std::span<const float> sp(
                static_cast<const float*>(buf.ptr), nprofiles * nbins);
            const auto sm = dts::score_mode_from_string(mode);
            std::vector<float> res;
            if (dts::exec_from_string(exec) == dts::Exec::kCuda) {
                res = dts::score_profiles_cuda(sp, nprofiles, nbins, widths, sm,
                                               stdnoise, wlse_tau, wlse_priors,
                                               wlse_sfu_exp, device_id);
            } else {
                res = dts::score_profiles_cpu(sp, nprofiles, nbins, widths, sm,
                                              stdnoise, wlse_tau, wlse_priors,
                                              nthreads);
            }
            return vec_to_np_f32(res);
        },
        py::arg("folds"), py::arg("widths"), py::arg("mode") = "boxcar_glrt",
        py::arg("stdnoise") = 1.0F, py::arg("wlse_tau") = 1.0F,
        py::arg("wlse_priors") = std::vector<float>{}, py::arg("exec") = "cpu",
        py::arg("wlse_sfu_exp") = false, py::arg("nthreads") = 1,
        py::arg("device_id") = 0);

    m.def(
        "lookup_double_c2",
        [](dts::SizeType nbins, const std::vector<dts::SizeType>& widths) {
            return dts::lookup_double_c2(nbins, widths);
        },
        py::arg("nbins"), py::arg("widths"),
        "Penalty of the double-boxcar score against the single one.");

    m.def("normal_lut", []() {
        const auto lut = dts::rng::NormalSampler::lut();
        return vec_to_np_f32(std::vector<float>(lut.begin(), lut.end()));
    });

    m.def("fap_threshold", &dts::fap_threshold, py::arg("fap"),
          py::arg("ntemplates"));

    m.def(
        "resample_zscores",
        [](py::array_t<float, py::array::c_style | py::array::forcecast> z,
           dts::SizeType nstages) {
            return vec_to_np_f32(dts::resample_zscores(to_f32_vec(z), nstages));
        },
        py::arg("zscores"), py::arg("nstages"));

    py::class_<dts::DoubleProfileSpec>(m, "DoubleProfileSpec")
        .def(py::init([](float sep, float amp_ratio, float ducy1, float ducy2) {
                 dts::DoubleProfileSpec spec{.sep       = sep,
                                             .amp_ratio = amp_ratio,
                                             .ducy1     = ducy1,
                                             .ducy2     = ducy2};
                 spec.validate();
                 return spec;
             }),
             py::arg("sep") = dts::DoubleProfileSpec{}.sep,
             py::arg("amp_ratio") = dts::DoubleProfileSpec{}.amp_ratio,
             py::arg("ducy1") = dts::DoubleProfileSpec{}.ducy1,
             py::arg("ducy2") = dts::DoubleProfileSpec{}.ducy2)
        .def_readwrite("sep", &dts::DoubleProfileSpec::sep)
        .def_readwrite("amp_ratio", &dts::DoubleProfileSpec::amp_ratio)
        .def_readwrite("ducy1", &dts::DoubleProfileSpec::ducy1)
        .def_readwrite("ducy2", &dts::DoubleProfileSpec::ducy2);

    py::class_<dts::ThresholdProblem>(m, "ThresholdProblem")
        .def(py::init<>())
        .def_property(
            "branching_pattern",
            [](const dts::ThresholdProblem& p) {
                return vec_to_np_f32(p.branching_pattern);
            },
            [](dts::ThresholdProblem& p,
               py::array_t<float, py::array::c_style | py::array::forcecast> a) {
                p.branching_pattern = to_f32_vec(a);
            })
        .def_readwrite("snr_final", &dts::ThresholdProblem::snr_final)
        .def_readwrite("min_pd", &dts::ThresholdProblem::min_pd)
        .def_readwrite("w_terminal", &dts::ThresholdProblem::w_terminal)
        .def_property(
            "pd_policy",
            [](const dts::ThresholdProblem& p) {
                return dts::pd_policy_to_string(p.pd_policy);
            },
            [](dts::ThresholdProblem& p, const std::string& s) {
                p.pd_policy = dts::pd_policy_from_string(s);
            })
        .def_readwrite("nbins", &dts::ThresholdProblem::nbins)
        .def_readwrite("ref_ducy", &dts::ThresholdProblem::ref_ducy)
        .def_readwrite("ducy_max", &dts::ThresholdProblem::ducy_max)
        .def_readwrite("wtsp", &dts::ThresholdProblem::wtsp)
        .def_property(
            "custom_profile",
            [](const dts::ThresholdProblem& p) {
                return vec_to_np_f32(p.custom_profile);
            },
            [](dts::ThresholdProblem& p,
               py::array_t<float, py::array::c_style | py::array::forcecast> a) {
                p.custom_profile = to_f32_vec(a);
            })
        .def_readwrite("double_profile", &dts::ThresholdProblem::double_profile)
        .def_property(
            "score_mode",
            [](const dts::ThresholdProblem& p) {
                return dts::score_mode_to_string(p.score_mode);
            },
            [](dts::ThresholdProblem& p, const std::string& s) {
                p.score_mode = dts::score_mode_from_string(s);
            })
        .def_readwrite("wlse_tau_scale", &dts::ThresholdProblem::wlse_tau_scale)
        .def_readwrite("wlse_priors", &dts::ThresholdProblem::wlse_priors)
        .def_readwrite("wlse_sfu_exp", &dts::ThresholdProblem::wlse_sfu_exp)
        .def_readwrite("red_noise_alpha", &dts::ThresholdProblem::red_noise_alpha)
        .def_readwrite("red_noise_q", &dts::ThresholdProblem::red_noise_q)
        .def_readwrite("seed", &dts::ThresholdProblem::seed)
        .def("nstages", &dts::ThresholdProblem::nstages);

    py::class_<dts::BankConfig>(m, "BankConfig")
        .def(py::init<>())
        .def_property(
            "exec",
            [](const dts::BankConfig& c) { return dts::exec_to_string(c.exec); },
            [](dts::BankConfig& c, const std::string& s) {
                c.exec = dts::exec_from_string(s);
            })
        .def_readwrite("nthreads", &dts::BankConfig::nthreads)
        .def_readwrite("device_id", &dts::BankConfig::device_id)
        .def_property(
            "cuda_rng",
            [](const dts::BankConfig& c) {
                return c.cuda_rng == dts::CudaRngMode::kPhilox ? "philox"
                                                               : "keyed_lut";
            },
            [](dts::BankConfig& c, const std::string& s) {
                c.cuda_rng = dts::cuda_rng_from_string(s);
            });

    py::class_<dts::DescentPass>(m, "DescentPass")
        .def(py::init<>())
        .def_readwrite("ntrials", &dts::DescentPass::ntrials)
        .def_readwrite("margin", &dts::DescentPass::margin)
        .def_readwrite("step", &dts::DescentPass::step)
        .def_readwrite("min_block", &dts::DescentPass::min_block)
        .def_readwrite("max_block", &dts::DescentPass::max_block);

    py::class_<dts::DescentConfig>(m, "DescentConfig")
        .def(py::init<>())
        .def_readwrite("fap", &dts::DescentConfig::fap)
        .def_readwrite("final_threshold", &dts::DescentConfig::final_threshold)
        .def_readwrite("nsignal", &dts::DescentConfig::nsignal)
        .def_readwrite("passes", &dts::DescentConfig::passes)
        .def_readwrite("start", &dts::DescentConfig::start)
        .def_readwrite("start_zscores", &dts::DescentConfig::start_zscores)
        .def_readwrite("nbank", &dts::DescentConfig::nbank)
        .def_readwrite("nnoise", &dts::DescentConfig::nnoise)
        .def_readwrite("nthreads", &dts::DescentConfig::nthreads)
        .def_readwrite("disable_pin_guard",
                       &dts::DescentConfig::disable_pin_guard)
        .def_readwrite("audit", &dts::DescentConfig::audit)
        .def_readwrite("report", &dts::DescentConfig::report);

    py::class_<dts::GridConfig>(m, "GridConfig")
        .def(py::init<>())
        .def_readwrite("ntrials", &dts::GridConfig::ntrials)
        .def_readwrite("nprobs", &dts::GridConfig::nprobs)
        .def_readwrite("prob_min", &dts::GridConfig::prob_min)
        .def_readwrite("nthresholds", &dts::GridConfig::nthresholds)
        .def_readwrite("beam_width", &dts::GridConfig::beam_width)
        .def_readwrite("thres_neigh", &dts::GridConfig::thres_neigh)
        .def_readwrite("trials_start", &dts::GridConfig::trials_start)
        .def_readwrite("guess", &dts::GridConfig::guess)
        .def_readwrite("beam_sigma", &dts::GridConfig::beam_sigma)
        .def_readwrite("reach_sigma", &dts::GridConfig::reach_sigma)
        .def_readwrite("solve_nbank", &dts::GridConfig::solve_nbank)
        .def_readwrite("solve_nnoise", &dts::GridConfig::solve_nnoise)
        .def_readwrite("run_solve", &dts::GridConfig::run_solve)
        .def_readwrite("nthreads", &dts::GridConfig::nthreads);

    py::class_<dts::Dp1DConfig>(m, "Dp1DConfig")
        .def(py::init<>())
        .def_readwrite("grid_l", &dts::Dp1DConfig::grid_l)
        .def_readwrite("quad_q", &dts::Dp1DConfig::quad_q)
        .def_readwrite("log_span", &dts::Dp1DConfig::log_span)
        .def_readwrite("transfer_to_max", &dts::Dp1DConfig::transfer_to_max)
        .def_readwrite("nsignal", &dts::Dp1DConfig::nsignal);

    py::class_<dts::CalibrationConfig>(m, "CalibrationConfig")
        .def(py::init<>())
        .def_readwrite("top_k", &dts::CalibrationConfig::top_k)
        .def_readwrite("ntrials", &dts::CalibrationConfig::ntrials);

    py::class_<dts::MorphologySpec>(m, "MorphologySpec")
        .def(py::init<>())
        .def_readwrite("name", &dts::MorphologySpec::name)
        .def_property(
            "profile",
            [](const dts::MorphologySpec& s) {
                return vec_to_np_f32(s.profile);
            },
            [](dts::MorphologySpec& s,
               py::array_t<float, py::array::c_style | py::array::forcecast> a) {
                s.profile = to_f32_vec(a);
            })
        .def_readwrite("target_snr", &dts::MorphologySpec::target_snr);

    m.def("standard_7_morphologies", &dts::standard_7_morphologies,
          py::arg("nbins"), py::arg("target_snr"));

    py::class_<dts::BankEngine, std::unique_ptr<dts::BankEngine>>(m,
                                                                  "BankEngine")
        .def(py::init([](const dts::ThresholdProblem& p,
                         const dts::BankConfig& c) {
                 return dts::make_bank_engine(p, c);
             }),
             py::arg("problem"), py::arg("config") = dts::BankConfig{})
        .def("exec", [](const dts::BankEngine& e) {
            return dts::exec_to_string(e.exec());
        })
        .def_property_readonly(
            "problem", [](const dts::BankEngine& e) { return e.problem(); })
        .def("nstages", &dts::BankEngine::nstages)
        .def("nbins", &dts::BankEngine::nbins)
        .def("bias_snr", &dts::BankEngine::bias_snr)
        .def("profile_s0", &dts::BankEngine::profile_s0)
        .def("profile",
             [](const dts::BankEngine& e) {
                 const auto sp = e.profile();
                 return vec_to_np_f32(
                     std::vector<float>(sp.begin(), sp.end()));
             })
        .def("widths",
             [](const dts::BankEngine& e) {
                 const auto sp = e.widths();
                 return std::vector<dts::SizeType>(sp.begin(), sp.end());
             })
        .def("wlse_priors",
             [](const dts::BankEngine& e) {
                 const auto sp = e.wlse_priors();
                 return vec_to_np_f32(
                     std::vector<float>(sp.begin(), sp.end()));
             })
        .def(
            "simulate_h1_scores",
            [](const dts::BankEngine& e, dts::SizeType ntrials, uint64_t seed) {
                std::vector<float> scores;
                {
                    py::gil_scoped_release rel;
                    scores = e.simulate_h1_scores(ntrials, seed);
                }
                py::array_t<float> out(
                    {static_cast<py::ssize_t>(e.nstages()),
                     static_cast<py::ssize_t>(ntrials)});
                std::copy(scores.begin(), scores.end(), out.mutable_data());
                return out;
            },
            py::arg("ntrials"), py::arg("seed"))
        .def(
            "simulate_h1_scores_for_profile",
            [](const dts::BankEngine& e,
               py::array_t<float, py::array::c_style | py::array::forcecast>
                   profile,
               float target_snr, dts::SizeType ntrials, uint64_t seed) {
                const auto prof = to_f32_vec(profile);
                std::vector<float> scores;
                {
                    py::gil_scoped_release rel;
                    scores = e.simulate_h1_scores_for_profile(prof, target_snr,
                                                              ntrials, seed);
                }
                py::array_t<float> out(
                    {static_cast<py::ssize_t>(e.nstages()),
                     static_cast<py::ssize_t>(ntrials)});
                std::copy(scores.begin(), scores.end(), out.mutable_data());
                return out;
            },
            py::arg("profile"), py::arg("target_snr"), py::arg("ntrials"),
            py::arg("seed"))
        .def(
            "simulate_h0_genealogy",
            [](const dts::BankEngine& e,
               py::array_t<float, py::array::c_style | py::array::forcecast>
                   thresholds,
               dts::SizeType ntrials, uint64_t seed) {
                const auto thr = to_f32_vec(thresholds);
                dts::NoiseGenealogy g;
                {
                    py::gil_scoped_release rel;
                    g = e.simulate_h0_genealogy(thr, ntrials, seed);
                }
                const auto m = static_cast<py::ssize_t>(e.nstages());
                const auto n = static_cast<py::ssize_t>(ntrials);
                py::array_t<float> scores({m, n});
                std::copy(g.scores.begin(), g.scores.end(),
                          scores.mutable_data());
                // parent[s] holds the stage-s trials that stage s + 1 extends.
                py::array_t<uint32_t> parent({m - 1, n});
                std::copy_n(g.parent.begin(), (m - 1) * n,
                            parent.mutable_data());
                py::dict d;
                d["scores"]    = scores;
                d["parent"]    = parent;
                d["pass_rate"] = vec_to_np_f64(g.pass_rate);
                return d;
            },
            py::arg("thresholds"), py::arg("ntrials"), py::arg("seed"),
            "Noise scores of every stage under a schedule and, per stage, the "
            "surviving trial that each trial of the next stage extends.")
        .def(
            "evaluate",
            [](const dts::BankEngine& e,
               py::array_t<float, py::array::c_style | py::array::forcecast>
                   thresholds,
               dts::SizeType n_h0, dts::SizeType n_h1, uint64_t seed,
               double claimed_c, double claimed_pd) {
                const auto thr = to_f32_vec(thresholds);
                dts::FreshBankEvaluator::Config cfg;
                cfg.n_h0 = n_h0;
                cfg.n_h1 = n_h1;
                cfg.seed = seed;
                dts::EvalReport rep;
                {
                    py::gil_scoped_release rel;
                    dts::FreshBankEvaluator ev(e, cfg);
                    rep = ev.evaluate(thr, claimed_c, claimed_pd, seed);
                }
                return eval_report_to_dict(rep);
            },
            py::arg("thresholds"), py::arg("n_h0") = (dts::SizeType{1} << 19U),
            py::arg("n_h1") = (dts::SizeType{1} << 18U),
            py::arg("seed") = 0xE7A100001ULL, py::arg("claimed_c") = 0.0,
            py::arg("claimed_pd") = 0.0)
        .def(
            "evaluate_morphologies",
            [](const dts::BankEngine& e,
               py::array_t<float, py::array::c_style | py::array::forcecast>
                   thresholds,
               const std::vector<dts::MorphologySpec>& shapes,
               dts::SizeType n_h0, dts::SizeType n_h1, uint64_t seed) {
                const auto thr = to_f32_vec(thresholds);
                dts::FreshBankEvaluator::Config cfg;
                cfg.n_h0 = n_h0;
                cfg.n_h1 = n_h1;
                cfg.seed = seed;
                dts::MultiShapeReport rep;
                {
                    py::gil_scoped_release rel;
                    dts::FreshBankEvaluator ev(e, cfg);
                    rep = ev.evaluate_morphologies(thr, shapes, seed);
                }
                return multi_shape_to_dict(rep);
            },
            py::arg("thresholds"), py::arg("morphologies"),
            py::arg("n_h0") = (dts::SizeType{1} << 19U),
            py::arg("n_h1") = (dts::SizeType{1} << 18U),
            py::arg("seed") = 0xE7A100001ULL)
        .def(
            "pin_to_target",
            [](const dts::BankEngine& e,
               py::array_t<float, py::array::c_style | py::array::forcecast>
                   thresholds,
               double target_pd, dts::SizeType cal_trials, uint64_t seed) {
                const auto thr = to_f32_vec(thresholds);
                std::vector<float> out;
                {
                    py::gil_scoped_release rel;
                    dts::FreshBankEvaluator ev(e);
                    out = ev.pin_to_target(thr, target_pd, cal_trials, seed);
                }
                return vec_to_np_f32(out);
            },
            py::arg("thresholds"), py::arg("target_pd"),
            py::arg("cal_trials") = (dts::SizeType{1} << 17U),
            py::arg("seed") = 0xE7A100001ULL);

    // Solver entry points
    m.def(
        "solve_descent",
        [](const dts::BankEngine& e, const dts::DescentConfig& cfg) {
            dts::SolverResult r;
            {
                py::gil_scoped_release rel;
                r = dts::solve_descent(e, cfg);
            }
            return solver_result_to_dict(r);
        },
        py::arg("engine"), py::arg("config") = dts::DescentConfig{});

    m.def(
        "solve_shared",
        [](const dts::BankEngine& e, const dts::GridConfig& cfg) {
            dts::SolverResult r;
            {
                py::gil_scoped_release rel;
                r = dts::solve_shared(e, cfg);
            }
            return solver_result_to_dict(r);
        },
        py::arg("engine"), py::arg("config") = dts::GridConfig{});

    m.def(
        "solve_robust",
        [](const dts::BankEngine& e, const dts::GridConfig& cfg) {
            dts::SolverResult r;
            {
                py::gil_scoped_release rel;
                r = dts::solve_robust(e, cfg);
            }
            return solver_result_to_dict(r);
        },
        py::arg("engine"), py::arg("config") = dts::GridConfig{});

    m.def(
        "solve_improved",
        [](const dts::BankEngine& e, const dts::GridConfig& cfg, bool calibrate,
           const dts::CalibrationConfig& cal_cfg) {
            dts::SolverResult r;
            {
                py::gil_scoped_release rel;
                r = dts::solve_improved(e, cfg, calibrate, cal_cfg);
            }
            return solver_result_to_dict(r);
        },
        py::arg("engine"), py::arg("config") = dts::GridConfig{},
        py::arg("calibrate") = false,
        py::arg("cal_config") = dts::CalibrationConfig{});

    m.def(
        "trace_improved",
        [](const dts::BankEngine& e, const dts::GridConfig& cfg,
           float min_prob) {
            dts::GridTrace tr;
            {
                py::gil_scoped_release rel;
                tr = dts::trace_improved(e, cfg, min_prob);
            }
            py::list paths;
            for (const auto& p : tr.paths) {
                py::dict pd;
                pd["thresholds"] = vec_to_np_f32(p.thresholds);
                pd["stage_n"]    = vec_to_np_f64(p.stage_n);
                pd["stage_pd"]   = vec_to_np_f64(p.stage_pd);
                pd["final_c"]    = p.final_c;
                pd["final_pd"]   = p.final_pd;
                pd["final_cost"] = p.final_cost;
                pd["prob_bin"]   = p.prob_bin;
                paths.append(pd);
            }
            py::dict out;
            out["thresholds_grid"] = vec_to_np_f32(tr.thresholds_grid);
            out["probs_grid"]      = vec_to_np_f32(tr.probs_grid);
            out["guess_path"]      = vec_to_np_f32(tr.guess_path);
            out["beam_lo"]         = vec_to_np_f32(tr.beam_lo);
            out["beam_hi"]         = vec_to_np_f32(tr.beam_hi);
            out["paths"]           = paths;
            py::list fi;
            for (const auto idx : tr.frontier_indices) {
                fi.append(idx);
            }
            out["frontier_indices"] = fi;
            out["solve_ms"]         = tr.solve_ms;
            return out;
        },
        py::arg("engine"), py::arg("config") = dts::GridConfig{},
        py::arg("min_prob") = 0.001F);

    m.def(
        "solve_legacy",
        [](const dts::BankEngine& e, const dts::GridConfig& cfg) {
            dts::SolverResult r;
            {
                py::gil_scoped_release rel;
                r = dts::solve_legacy(e, cfg);
            }
            return solver_result_to_dict(r);
        },
        py::arg("engine"), py::arg("config") = dts::GridConfig{});

    m.def(
        "solve_determine",
        [](const dts::BankEngine& e,
           py::array_t<float, py::array::c_style | py::array::forcecast>
               survive_probs,
           dts::SizeType ntrials) {
            const auto sp = to_f32_vec(survive_probs);
            dts::SolverResult r;
            {
                py::gil_scoped_release rel;
                r = dts::solve_determine(e, sp, ntrials);
            }
            return solver_result_to_dict(r);
        },
        py::arg("engine"), py::arg("survive_probs"), py::arg("ntrials") = 4096);

    m.def(
        "solve_dp1d",
        [](const dts::BankEngine& e, const dts::Dp1DConfig& cfg) {
            dts::SolverResult r;
            {
                py::gil_scoped_release rel;
                r = dts::solve_dp1d(e, cfg);
            }
            return solver_result_to_dict(r);
        },
        py::arg("engine"), py::arg("config") = dts::Dp1DConfig{});

    m.def(
        "solve_dp_fstat",
        [](const dts::BankEngine& e) {
            dts::SolverResult r;
            {
                py::gil_scoped_release rel;
                r = dts::solve_dp_fstat(e);
            }
            return solver_result_to_dict(r);
        },
        py::arg("engine"));

    m.def("gaussian_lower_bound", &dts::gaussian_lower_bound,
          py::arg("problem"), py::arg("per_segment_drift"));
}
