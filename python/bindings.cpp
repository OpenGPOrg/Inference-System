#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "ggml.h"
#include "perception/perception_pipeline.h"
#include "reasoner/backend_selector.h"
#include "reasoner/model_config.h"
#include "reasoner/reasoner_engine.h"
#include "reasoner/system_probe.h"
#include "responder/lm_head.h"
#include "responder/responder_engine.h"
#include "responder/sampler.h"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

using opengp::perception::PerceptionOutput;
using opengp::perception::PerceptionPipeline;
using opengp::reasoner::ActivationPacket;
using opengp::reasoner::DevicePreference;
using opengp::reasoner::GpuBackendKind;
using opengp::reasoner::HardwareProfile;
using opengp::reasoner::KVPrecision;
using opengp::reasoner::LayerRange;
using opengp::reasoner::ModelConfig;
using opengp::reasoner::ModelInspection;
using opengp::reasoner::ReasoningEngine;
using opengp::reasoner::ReasoningOptions;
using opengp::reasoner::ReasoningOutput;
using opengp::reasoner::RopeTypeOverride;
using opengp::reasoner::inspect_model;
using opengp::reasoner::probe_hardware;
using opengp::responder::LmHeadDevice;
using opengp::responder::RespondingEngine;
using opengp::responder::RespondingOptions;
using opengp::responder::SamplerConfig;

namespace {

py::str decode_utf8_replace(const std::string & s) {
    PyObject * obj = PyUnicode_DecodeUTF8(s.data(), static_cast<Py_ssize_t>(s.size()), "replace");
    if (!obj) {
        throw py::error_already_set();
    }
    return py::reinterpret_steal<py::str>(obj);
}

void extract_bytes_span(const py::bytes & data, const char *& out_ptr, size_t & out_len) {
    char * raw_ptr = nullptr;
    Py_ssize_t raw_len = 0;
    if (PyBytes_AsStringAndSize(data.ptr(), &raw_ptr, &raw_len) != 0 || raw_len < 0) {
        throw py::error_already_set();
    }
    out_ptr = raw_ptr;
    out_len = static_cast<size_t>(raw_len);
}

py::bytes floats_to_bytes(const float * data, size_t count) {
    return py::bytes(reinterpret_cast<const char *>(data), count * sizeof(float));
}

} // namespace

PYBIND11_MODULE(opengp_native, m) {
    m.doc() = "Native C++17 GGML/OpenGP inference bindings";

    py::enum_<GpuBackendKind>(m, "GpuBackendKind")
        .value("NONE", GpuBackendKind::NONE)
        .value("CUDA", GpuBackendKind::CUDA)
        .value("METAL", GpuBackendKind::METAL)
        .value("VULKAN", GpuBackendKind::VULKAN);

    py::enum_<DevicePreference>(m, "DevicePreference")
        .value("AUTO", DevicePreference::AUTO)
        .value("GPU", DevicePreference::GPU)
        .value("CPU", DevicePreference::CPU);

    py::enum_<KVPrecision>(m, "KVPrecision")
        .value("F16", KVPrecision::F16)
        .value("F32", KVPrecision::F32);

    py::enum_<RopeTypeOverride>(m, "RopeTypeOverride")
        .value("AUTO", RopeTypeOverride::AUTO)
        .value("NORM", RopeTypeOverride::NORM)
        .value("NEOX", RopeTypeOverride::NEOX);

    py::enum_<LmHeadDevice>(m, "LmHeadDevice")
        .value("AUTO", LmHeadDevice::AUTO)
        .value("GPU", LmHeadDevice::GPU)
        .value("CPU", LmHeadDevice::CPU);

    py::class_<HardwareProfile>(m, "HardwareProfile")
        .def(py::init<>())
        .def_readwrite("backend_kind", &HardwareProfile::backend_kind)
        .def_readwrite("backend_name", &HardwareProfile::backend_name)
        .def_readwrite("device_name", &HardwareProfile::device_name)
        .def_readwrite("is_gpu", &HardwareProfile::is_gpu)
        .def_readwrite("is_igpu", &HardwareProfile::is_igpu)
        .def_readwrite("free_vram_bytes", &HardwareProfile::free_vram_bytes)
        .def_readwrite("total_vram_bytes", &HardwareProfile::total_vram_bytes)
        .def_readwrite("free_ram_bytes", &HardwareProfile::free_ram_bytes)
        .def_readwrite("total_ram_bytes", &HardwareProfile::total_ram_bytes)
        .def_readwrite("cpu_threads", &HardwareProfile::cpu_threads)
        .def_readwrite("gpu_fail_reason", &HardwareProfile::gpu_fail_reason);

    py::class_<ModelInspection>(m, "ModelInspection")
        .def(py::init<>())
        .def_readwrite("ok", &ModelInspection::ok)
        .def_readwrite("error", &ModelInspection::error)
        .def_readwrite("filepath", &ModelInspection::filepath)
        .def_readwrite("model_name", &ModelInspection::model_name)
        .def_readwrite("arch", &ModelInspection::arch)
        .def_readwrite("n_layers", &ModelInspection::n_layers)
        .def_readwrite("d_model", &ModelInspection::d_model)
        .def_readwrite("d_ff", &ModelInspection::d_ff)
        .def_readwrite("n_heads", &ModelInspection::n_heads)
        .def_readwrite("n_kv_heads", &ModelInspection::n_kv_heads)
        .def_readwrite("d_head_k", &ModelInspection::d_head_k)
        .def_readwrite("d_head_v", &ModelInspection::d_head_v)
        .def_readwrite("vocab_size", &ModelInspection::vocab_size)
        .def_readwrite("context_length", &ModelInspection::context_length)
        .def_readwrite("is_hybrid_ssm", &ModelInspection::is_hybrid_ssm)
        .def_readwrite("has_chat_template", &ModelInspection::has_chat_template)
        .def_readwrite("tied_embeddings", &ModelInspection::tied_embeddings)
        .def_readwrite("file_size_bytes", &ModelInspection::file_size_bytes)
        .def_readwrite("embed_bytes", &ModelInspection::embed_bytes)
        .def_readwrite("lm_head_bytes", &ModelInspection::lm_head_bytes)
        .def_readwrite("output_norm_bytes", &ModelInspection::output_norm_bytes)
        .def_readwrite("total_layer_weight_bytes", &ModelInspection::total_layer_weight_bytes)
        .def_readwrite("kv_bytes_per_token_per_attn_layer_f16", &ModelInspection::kv_bytes_per_token_per_attn_layer_f16)
        .def_readwrite("kv_bytes_per_token_per_attn_layer_f32", &ModelInspection::kv_bytes_per_token_per_attn_layer_f32)
        .def_readwrite("layer_weight_bytes", &ModelInspection::layer_weight_bytes)
        .def_readwrite("layer_is_ssm", &ModelInspection::layer_is_ssm);

    py::class_<LayerRange>(m, "LayerRange")
        .def(py::init<>())
        .def_readwrite("start", &LayerRange::start)
        .def_readwrite("end", &LayerRange::end)
        .def_readwrite("apply_final_norm", &LayerRange::apply_final_norm)
        .def("count", &LayerRange::count)
        .def("should_apply_final_norm", &LayerRange::should_apply_final_norm, py::arg("total_layers"));

    py::class_<ReasoningOptions>(m, "ReasoningOptions")
        .def(py::init<>())
        .def_readwrite("device", &ReasoningOptions::device)
        .def_readwrite("gpu_device_id", &ReasoningOptions::gpu_device_id)
        .def_readwrite("n_threads", &ReasoningOptions::n_threads)
        .def_readwrite("kv_precision", &ReasoningOptions::kv_precision)
        .def_readwrite("ctx_size", &ReasoningOptions::ctx_size)
        .def_readwrite("vram_utilization", &ReasoningOptions::vram_utilization)
        .def_readwrite("rope_type", &ReasoningOptions::rope_type)
        .def_readwrite("layers", &ReasoningOptions::layers)
        .def_readwrite("verbose", &ReasoningOptions::verbose);

    py::class_<ModelConfig>(m, "ModelConfig")
        .def(py::init<>())
        .def_readonly("arch", &ModelConfig::arch)
        .def_readonly("n_layers", &ModelConfig::n_layers)
        .def_readonly("d_model", &ModelConfig::d_model)
        .def_readonly("d_ff", &ModelConfig::d_ff)
        .def_readonly("n_heads", &ModelConfig::n_heads)
        .def_readonly("n_kv_heads", &ModelConfig::n_kv_heads)
        .def_readonly("d_head_k", &ModelConfig::d_head_k)
        .def_readonly("d_head_v", &ModelConfig::d_head_v)
        .def_readonly("context_length", &ModelConfig::context_length)
        .def_readonly("rms_norm_eps", &ModelConfig::rms_norm_eps)
        .def_readonly("rope_dim", &ModelConfig::rope_dim)
        .def_readonly("rope_freq_base", &ModelConfig::rope_freq_base)
        .def_readonly("rope_mode", &ModelConfig::rope_mode)
        .def_readonly("ssm_conv_kernel", &ModelConfig::ssm_conv_kernel)
        .def_readonly("ssm_state_size", &ModelConfig::ssm_state_size)
        .def_readonly("ssm_group_count", &ModelConfig::ssm_group_count)
        .def_readonly("ssm_time_step_rank", &ModelConfig::ssm_time_step_rank)
        .def_readonly("ssm_inner_size", &ModelConfig::ssm_inner_size)
        .def_readonly("full_attention_interval", &ModelConfig::full_attention_interval)
        .def_readonly("nextn_predict_layers", &ModelConfig::nextn_predict_layers)
        .def("is_hybrid_ssm", &ModelConfig::is_hybrid_ssm);

    py::class_<SamplerConfig>(m, "SamplerConfig")
        .def(py::init<>())
        .def_readwrite("temperature", &SamplerConfig::temperature)
        .def_readwrite("top_k", &SamplerConfig::top_k)
        .def_readwrite("top_p", &SamplerConfig::top_p)
        .def_readwrite("min_p", &SamplerConfig::min_p)
        .def_readwrite("repeat_penalty", &SamplerConfig::repeat_penalty)
        .def_readwrite("repeat_last_n", &SamplerConfig::repeat_last_n)
        .def_readwrite("seed", &SamplerConfig::seed);

    py::class_<RespondingOptions>(m, "RespondingOptions")
        .def(py::init<>())
        .def_readwrite("lm_head_device", &RespondingOptions::lm_head_device)
        .def_readwrite("gpu_device_id", &RespondingOptions::gpu_device_id)
        .def_readwrite("n_threads", &RespondingOptions::n_threads)
        .def_readwrite("sampler", &RespondingOptions::sampler);

    py::class_<ActivationPacket>(m, "ActivationPacket")
        .def(py::init<>())
        .def_readwrite("n_tokens", &ActivationPacket::n_tokens)
        .def_readwrite("d_model", &ActivationPacket::d_model)
        .def_readwrite("next_layer", &ActivationPacket::next_layer)
        .def_readwrite("final_norm_applied", &ActivationPacket::final_norm_applied)
        .def_readwrite("pos_ids", &ActivationPacket::pos_ids)
        .def_property(
            "hidden_states_bytes",
            [](const ActivationPacket & pkt) {
                return floats_to_bytes(pkt.hidden_states.data(), pkt.hidden_states.size());
            },
            [](ActivationPacket & pkt, const py::bytes & data) {
                const char * ptr = nullptr;
                size_t len       = 0;
                extract_bytes_span(data, ptr, len);
                if (len % sizeof(float) != 0) {
                    throw std::invalid_argument("hidden_states_bytes length must be a multiple of 4 (FP32)");
                }
                pkt.hidden_states.resize(len / sizeof(float));
                if (len > 0) {
                    std::memcpy(pkt.hidden_states.data(), ptr, len);
                }
            })
        .def("hidden_states_f16_bytes", [](const ActivationPacket & pkt) {
            std::vector<ggml_fp16_t> buf(pkt.hidden_states.size());
            if (!pkt.hidden_states.empty()) {
                py::gil_scoped_release release;
                ggml_fp32_to_fp16_row(pkt.hidden_states.data(), buf.data(),
                                      static_cast<int64_t>(pkt.hidden_states.size()));
            }
            return py::bytes(reinterpret_cast<const char *>(buf.data()), buf.size() * sizeof(ggml_fp16_t));
        })
        .def("last_token_bytes", [](const ActivationPacket & pkt) {
            if (pkt.n_tokens == 0 || pkt.d_model == 0 ||
                pkt.hidden_states.size() < pkt.n_tokens * pkt.d_model) {
                throw std::runtime_error("ActivationPacket has invalid dimensions for last_token_bytes()");
            }
            const float * last = pkt.hidden_states.data() + (pkt.n_tokens - 1) * pkt.d_model;
            return floats_to_bytes(last, pkt.d_model);
        })
        .def_static(
            "from_bytes",
            [](const py::bytes & data,
               std::vector<int32_t> pos_ids,
               size_t               n_tokens,
               size_t               d_model,
               int                  next_layer,
               bool                 final_norm_applied,
               bool                 is_f16) {
                if (pos_ids.size() != n_tokens) {
                    throw std::invalid_argument("pos_ids length must match n_tokens");
                }
                if (n_tokens > 0 && d_model > std::numeric_limits<size_t>::max() / n_tokens) {
                    throw std::invalid_argument("n_tokens * d_model overflow");
                }
                const size_t n_elems   = n_tokens * d_model;
                const size_t elem_size = is_f16 ? sizeof(ggml_fp16_t) : sizeof(float);
                if (n_elems > std::numeric_limits<size_t>::max() / elem_size) {
                    throw std::invalid_argument("activation byte size overflow");
                }
                const size_t expected_bytes = n_elems * elem_size;

                const char * ptr = nullptr;
                size_t len       = 0;
                extract_bytes_span(data, ptr, len);
                if (len != expected_bytes) {
                    throw std::invalid_argument("activation byte length mismatch");
                }

                ActivationPacket pkt;
                pkt.n_tokens           = n_tokens;
                pkt.d_model            = d_model;
                pkt.next_layer         = next_layer;
                pkt.final_norm_applied = final_norm_applied;
                pkt.pos_ids            = std::move(pos_ids);
                pkt.hidden_states.resize(n_elems);

                if (n_elems > 0) {
                    if (is_f16) {
                        std::vector<ggml_fp16_t> tmp(n_elems);
                        std::memcpy(tmp.data(), ptr, expected_bytes);
                        py::gil_scoped_release release;
                        ggml_fp16_to_fp32_row(tmp.data(), pkt.hidden_states.data(),
                                              static_cast<int64_t>(n_elems));
                    } else {
                        std::memcpy(pkt.hidden_states.data(), ptr, expected_bytes);
                    }
                }
                return pkt;
            },
            py::arg("data"),
            py::arg("pos_ids"),
            py::arg("n_tokens"),
            py::arg("d_model"),
            py::arg("next_layer") = 0,
            py::arg("final_norm_applied") = false,
            py::arg("is_f16") = false);

    py::class_<PerceptionOutput>(m, "PerceptionOutput")
        .def_readonly("token_ids", &PerceptionOutput::token_ids)
        .def_readonly("pos_ids", &PerceptionOutput::pos_ids)
        .def_readonly("chunks", &PerceptionOutput::chunks)
        .def_readonly("n_tokens", &PerceptionOutput::n_tokens)
        .def_readonly("d_model", &PerceptionOutput::d_model)
        .def("h0_bytes", [](const PerceptionOutput & out) {
            return floats_to_bytes(out.H_0.data(), out.H_0.size());
        })
        .def("to_activation_packet", [](const PerceptionOutput & out) {
            ActivationPacket pkt;
            pkt.hidden_states      = out.H_0;
            pkt.pos_ids            = out.pos_ids;
            pkt.n_tokens           = out.n_tokens;
            pkt.d_model            = out.d_model;
            pkt.next_layer         = 0;
            pkt.final_norm_applied = false;
            return pkt;
        });

    py::class_<PerceptionPipeline>(m, "PerceptionPipeline")
        .def(py::init<>())
        .def("initialize", &PerceptionPipeline::initialize, py::arg("gguf_filepath"),
             py::call_guard<py::gil_scoped_release>())
        .def(
            "process",
            [](PerceptionPipeline & p, const std::string & user_prompt, const std::string & system_prompt) {
                PerceptionOutput out;
                bool ok = false;
                {
                    py::gil_scoped_release release;
                    ok = p.process(user_prompt, out, system_prompt);
                }
                if (!ok) {
                    throw std::runtime_error("PerceptionPipeline::process failed");
                }
                return out;
            },
            py::arg("user_prompt"),
            py::arg("system_prompt") = "")
        .def(
            "embed_token_bytes",
            [](const PerceptionPipeline & p, int32_t token_id) {
                const size_t d_model = p.get_embed_table().get_d_model();
                if (d_model == 0) {
                    throw std::runtime_error("PerceptionPipeline is not initialized");
                }
                std::vector<float> buf(d_model);
                bool ok = false;
                {
                    py::gil_scoped_release release;
                    ok = p.embed_token(token_id, buf.data());
                }
                if (!ok) {
                    throw std::runtime_error("PerceptionPipeline::embed_token failed");
                }
                return floats_to_bytes(buf.data(), buf.size());
            },
            py::arg("token_id"))
        .def(
            "embed_token_packet",
            [](const PerceptionPipeline & p, int32_t token_id, int32_t pos_id) {
                const size_t d_model = p.get_embed_table().get_d_model();
                if (d_model == 0) {
                    throw std::runtime_error("PerceptionPipeline is not initialized");
                }
                ActivationPacket pkt;
                pkt.n_tokens           = 1;
                pkt.d_model            = d_model;
                pkt.next_layer         = 0;
                pkt.final_norm_applied = false;
                pkt.pos_ids            = { pos_id };
                pkt.hidden_states.resize(d_model);
                bool ok = false;
                {
                    py::gil_scoped_release release;
                    ok = p.embed_token(token_id, pkt.hidden_states.data());
                }
                if (!ok) {
                    throw std::runtime_error("PerceptionPipeline::embed_token failed");
                }
                return pkt;
            },
            py::arg("token_id"),
            py::arg("pos_id"))
        .def_property_readonly("d_model", [](const PerceptionPipeline & p) {
            return p.get_embed_table().get_d_model();
        })
        .def_property_readonly("vocab_size", [](const PerceptionPipeline & p) {
            return p.get_embed_table().get_vocab_size();
        })
        .def_property_readonly("has_chat_template", [](const PerceptionPipeline & p) {
            return !p.get_config().chat_template.empty();
        })
        .def_property_readonly("eot_token_ids", [](const PerceptionPipeline & p) {
            return p.get_config().eot_token_ids;
        });

    py::class_<ReasoningEngine>(m, "ReasoningEngine")
        .def(py::init<>())
        .def("initialize", &ReasoningEngine::initialize,
             py::arg("gguf_filepath"),
             py::arg("options") = ReasoningOptions{},
             py::call_guard<py::gil_scoped_release>())
        .def(
            "forward_packet",
            [](ReasoningEngine & engine, const ActivationPacket & in_pkt) {
                ActivationPacket out_pkt;
                ReasoningOutput  telemetry;
                bool ok = false;
                {
                    py::gil_scoped_release release;
                    ok = engine.forward_packet(in_pkt, out_pkt, &telemetry);
                }
                if (!ok) {
                    throw std::runtime_error("ReasoningEngine::forward_packet failed");
                }
                return std::make_pair(std::move(out_pkt), telemetry.elapsed_ms);
            },
            py::arg("in_pkt"))
        .def("reset_kv_cache", &ReasoningEngine::reset_kv_cache,
             py::call_guard<py::gil_scoped_release>())
        .def("get_ctx_size", &ReasoningEngine::get_ctx_size)
        .def("get_kv_n_past", [](const ReasoningEngine & e) { return e.get_kv_cache().get_n_past(); })
        .def("get_kv_capacity", [](const ReasoningEngine & e) { return e.get_kv_cache().get_capacity(); })
        .def("get_kv_total_bytes", [](const ReasoningEngine & e) { return e.get_kv_cache().total_bytes(); })
        .def("get_n_resident_layers", [](const ReasoningEngine & e) { return e.get_weight_store().get_n_resident_layers(); })
        .def("get_n_streamed_layers", [](const ReasoningEngine & e) { return e.get_weight_store().get_n_streamed_layers(); })
        .def("get_total_weight_bytes", [](const ReasoningEngine & e) { return e.get_weight_store().get_total_weight_bytes(); })
        .def("get_vram_used_bytes", [](const ReasoningEngine & e) { return e.get_weight_store().get_vram_used_bytes(); })
        .def("is_gpu_active", &ReasoningEngine::is_gpu_active)
        .def("is_igpu_active", &ReasoningEngine::is_igpu_active)
        .def("is_fused_graph_active", &ReasoningEngine::is_fused_graph_active)
        .def("get_backend_name", &ReasoningEngine::get_backend_name)
        .def("get_backend_kind", &ReasoningEngine::get_backend_kind)
        .def("get_active_threads", &ReasoningEngine::get_active_threads)
        .def("get_layer_range", &ReasoningEngine::get_layer_range, py::return_value_policy::copy)
        .def("get_config", &ReasoningEngine::get_config, py::return_value_policy::copy);

    py::class_<RespondingEngine>(m, "RespondingEngine")
        .def(py::init<>())
        .def("initialize", &RespondingEngine::initialize,
             py::arg("gguf_filepath"),
             py::arg("perception"),
             py::arg("options") = RespondingOptions{},
             py::keep_alive<1, 3>(),
             py::call_guard<py::gil_scoped_release>())
        .def("configure_sampler", &RespondingEngine::configure_sampler, py::arg("config"))
        .def(
            "sample_next_bytes",
            [](RespondingEngine &           engine,
               const py::bytes &            hidden_vec_bytes,
               const std::vector<int32_t> & recent_tokens) {
                const size_t d_model = engine.get_lm_head().get_d_model();
                if (d_model == 0) {
                    throw std::runtime_error("RespondingEngine is not initialized");
                }
                const char * ptr = nullptr;
                size_t len       = 0;
                extract_bytes_span(hidden_vec_bytes, ptr, len);
                if (len != d_model * sizeof(float)) {
                    throw std::invalid_argument("hidden_vec_bytes length must equal d_model * 4");
                }
                std::vector<float> vec(d_model);
                std::memcpy(vec.data(), ptr, len);

                int32_t tok = -1;
                {
                    py::gil_scoped_release release;
                    tok = engine.sample_next(vec.data(), recent_tokens);
                }
                if (tok < 0) {
                    throw std::runtime_error("RespondingEngine::sample_next failed");
                }
                return tok;
            },
            py::arg("hidden_vec_bytes"),
            py::arg("recent_tokens"))
        .def("is_stop_token", &RespondingEngine::is_stop_token, py::arg("token_id"))
        .def("decode_token", [](RespondingEngine & engine, int32_t token_id) {
            return decode_utf8_replace(engine.decode_token(token_id));
        }, py::arg("token_id"))
        .def("flush", [](RespondingEngine & engine) {
            return decode_utf8_replace(engine.flush());
        })
        .def("reset", &RespondingEngine::reset)
        .def_property_readonly("d_model", [](const RespondingEngine & e) { return e.get_lm_head().get_d_model(); })
        .def_property_readonly("vocab_size", [](const RespondingEngine & e) { return e.get_lm_head().get_vocab_size(); })
        .def_property_readonly("is_gpu", [](const RespondingEngine & e) { return e.get_lm_head().is_gpu(); })
        .def_property_readonly("is_tied", [](const RespondingEngine & e) { return e.get_lm_head().is_tied(); })
        .def_property_readonly("backend_name", [](const RespondingEngine & e) { return e.get_lm_head().get_backend_name(); });

    m.def("probe_hardware", &probe_hardware,
          py::arg("gpu_device_id") = -1,
          py::arg("cpu_threads") = 0,
          py::arg("allow_slow_igpu") = false,
          py::call_guard<py::gil_scoped_release>());

    m.def("inspect_model", &inspect_model,
          py::arg("gguf_filepath"),
          py::call_guard<py::gil_scoped_release>());
}
