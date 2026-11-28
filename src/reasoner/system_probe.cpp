#include "reasoner/system_probe.h"
#include "reasoner/model_config.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <thread>

#if defined(__linux__)
#include <sys/sysinfo.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

namespace opengp {
namespace reasoner {

namespace {

const char * backend_kind_to_name(GpuBackendKind kind) {
    switch (kind) {
        case GpuBackendKind::CUDA:   return "CUDA";
        case GpuBackendKind::METAL:  return "METAL";
        case GpuBackendKind::VULKAN: return "VULKAN";
        case GpuBackendKind::NONE:   return "CPU";
    }
    return "CPU";
}

void query_host_ram(uint64_t & free_ram_bytes, uint64_t & total_ram_bytes) {
    free_ram_bytes  = 0;
    total_ram_bytes = 0;

#if defined(__linux__)
    std::ifstream meminfo("/proc/meminfo");
    if (meminfo.is_open()) {
        std::string line;
        uint64_t mem_total_kb     = 0;
        uint64_t mem_available_kb = 0;
        uint64_t mem_free_kb      = 0;
        bool     has_available    = false;

        while (std::getline(meminfo, line)) {
            std::istringstream iss(line);
            std::string key;
            uint64_t val_kb = 0;
            if (!(iss >> key >> val_kb)) continue;
            if (key == "MemTotal:") {
                mem_total_kb = val_kb;
            } else if (key == "MemAvailable:") {
                mem_available_kb = val_kb;
                has_available    = true;
            } else if (key == "MemFree:") {
                mem_free_kb = val_kb;
            }
        }

        total_ram_bytes = mem_total_kb * 1024ULL;
        free_ram_bytes  = (has_available ? mem_available_kb : mem_free_kb) * 1024ULL;
        if (total_ram_bytes > 0) {
            return;
        }
    }

    struct sysinfo info {};
    if (sysinfo(&info) == 0) {
        const uint64_t unit = static_cast<uint64_t>(info.mem_unit > 0 ? info.mem_unit : 1);
        total_ram_bytes = static_cast<uint64_t>(info.totalram) * unit;
        free_ram_bytes  = static_cast<uint64_t>(info.freeram) * unit;
    }
#elif defined(__APPLE__)
    uint64_t mem_size = 0;
    size_t   len      = sizeof(mem_size);
    if (sysctlbyname("hw.memsize", &mem_size, &len, nullptr, 0) == 0) {
        total_ram_bytes = mem_size;
    }

    vm_size_t              page_size = 0;
    mach_port_t            host_port = mach_host_self();
    vm_statistics64_data_t vm_stat {};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_page_size(host_port, &page_size) == KERN_SUCCESS &&
        host_statistics64(host_port, HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
        free_ram_bytes = (static_cast<uint64_t>(vm_stat.free_count) +
                          static_cast<uint64_t>(vm_stat.inactive_count)) *
                         static_cast<uint64_t>(page_size);
    }
#endif
}

std::string basename_from_path(const std::string & path) {
    size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? path : path.substr(pos + 1);
}

bool parse_blk_layer_name(const char * name, int32_t & out_layer, const char *& out_suffix) {
    if (!name || std::strncmp(name, "blk.", 4) != 0) return false;
    const char * p = name + 4;
    if (!std::isdigit(static_cast<unsigned char>(*p))) return false;

    char * endptr = nullptr;
    long idx = std::strtol(p, &endptr, 10);
    if (!endptr || *endptr != '.' || idx < 0) return false;

    out_layer  = static_cast<int32_t>(idx);
    out_suffix = endptr + 1;
    return true;
}

} // namespace

HardwareProfile probe_hardware(int gpu_device_id, int cpu_threads, bool allow_slow_igpu) {
    HardwareProfile profile;

    const int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
    profile.cpu_threads  = (cpu_threads > 0) ? cpu_threads : std::max(1, hw_threads);

    query_host_ram(profile.free_ram_bytes, profile.total_ram_bytes);

    GpuBackendSelection sel = select_gpu_backend(gpu_device_id, profile.cpu_threads, allow_slow_igpu);
    if (sel.backend) {
        size_t free_v  = 0;
        size_t total_v = 0;
        ggml_backend_dev_t dev = ggml_backend_get_device(sel.backend);
        if (dev) {
            ggml_backend_dev_memory(dev, &free_v, &total_v);
        }

        profile.backend_kind     = sel.kind;
        profile.backend_name     = backend_kind_to_name(sel.kind);
        profile.device_name      = sel.label;
        profile.is_gpu           = true;
        profile.is_igpu          = sel.is_igpu;
        profile.free_vram_bytes  = static_cast<uint64_t>(free_v);
        profile.total_vram_bytes = static_cast<uint64_t>(total_v);

        ggml_backend_free(sel.backend);
    } else {
        profile.backend_kind    = GpuBackendKind::NONE;
        profile.backend_name    = "CPU";
        profile.device_name     = "CPU (" + std::to_string(profile.cpu_threads) + " threads)";
        profile.is_gpu          = false;
        profile.is_igpu         = false;
        profile.gpu_fail_reason = sel.fail_reason;
    }

    return profile;
}

ModelInspection inspect_model(const std::string & gguf_filepath) {
    ModelInspection out;
    out.filepath = gguf_filepath;

    struct stat sb {};
    if (stat(gguf_filepath.c_str(), &sb) == 0 && sb.st_size > 0) {
        out.file_size_bytes = static_cast<uint64_t>(sb.st_size);
    }

    struct gguf_init_params gparams = { /*no_alloc=*/true, /*ctx=*/nullptr };
    struct gguf_context *   gctx    = gguf_init_from_file(gguf_filepath.c_str(), gparams);
    if (!gctx) {
        out.error = "Failed to open GGUF file: " + gguf_filepath;
        return out;
    }

    ModelConfig cfg;
    if (!cfg.load_from_gguf(gctx, ReasoningOptions{})) {
        gguf_free(gctx);
        out.error = "Failed to parse model hyperparameters from GGUF: " + gguf_filepath;
        return out;
    }

    int64_t name_key = gguf_find_key(gctx, "general.name");
    if (name_key >= 0 && gguf_get_kv_type(gctx, name_key) == GGUF_TYPE_STRING) {
        const char * val = gguf_get_val_str(gctx, name_key);
        if (val && val[0] != '\0') {
            out.model_name = val;
        }
    }
    if (out.model_name.empty()) {
        out.model_name = basename_from_path(gguf_filepath);
    }

    int64_t tmpl_key = gguf_find_key(gctx, "tokenizer.chat_template");
    if (tmpl_key >= 0 && gguf_get_kv_type(gctx, tmpl_key) == GGUF_TYPE_STRING) {
        const char * val = gguf_get_val_str(gctx, tmpl_key);
        out.has_chat_template = (val != nullptr && val[0] != '\0');
    }

    int64_t tok_key = gguf_find_key(gctx, "tokenizer.ggml.tokens");
    if (tok_key >= 0) {
        out.vocab_size = static_cast<int32_t>(gguf_get_arr_n(gctx, tok_key));
    }

    out.arch           = cfg.arch;
    out.n_layers       = cfg.n_layers;
    out.d_model        = cfg.d_model;
    out.d_ff           = cfg.d_ff;
    out.n_heads        = cfg.n_heads;
    out.n_kv_heads     = cfg.n_kv_heads;
    out.d_head_k       = cfg.d_head_k;
    out.d_head_v       = cfg.d_head_v;
    out.context_length = cfg.context_length;
    out.is_hybrid_ssm  = cfg.is_hybrid_ssm();

    out.layer_weight_bytes.assign(static_cast<size_t>(cfg.n_layers), 0);
    out.layer_is_ssm.assign(static_cast<size_t>(cfg.n_layers), false);

    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char *   cname = gguf_get_tensor_name(gctx, i);
        const uint64_t sz    = static_cast<uint64_t>(gguf_get_tensor_size(gctx, i));
        if (!cname) continue;

        int32_t      layer_idx = -1;
        const char * suffix    = nullptr;
        if (parse_blk_layer_name(cname, layer_idx, suffix)) {
            if (layer_idx >= 0 && layer_idx < cfg.n_layers) {
                const size_t idx = static_cast<size_t>(layer_idx);
                out.layer_weight_bytes[idx] += sz;
                out.total_layer_weight_bytes += sz;
                if (std::strcmp(suffix, "ssm_out.weight") == 0) {
                    out.layer_is_ssm[idx] = true;
                }
            }
        } else if (std::strcmp(cname, "token_embd.weight") == 0) {
            out.embed_bytes = sz;
            if (out.vocab_size == 0) {
                const int64_t * ne = gguf_get_tensor_ne(gctx, i);
                if (ne) {
                    out.vocab_size = static_cast<int32_t>(ne[1]);
                }
            }
        } else if (std::strcmp(cname, "output.weight") == 0) {
            out.lm_head_bytes = sz;
        } else if (std::strcmp(cname, "output_norm.weight") == 0) {
            out.output_norm_bytes = sz;
        }
    }

    if (out.lm_head_bytes == 0 && out.embed_bytes > 0) {
        out.tied_embeddings = true;
        out.lm_head_bytes   = out.embed_bytes;
    }

    const int64_t k_elems = static_cast<int64_t>(cfg.d_head_k) * cfg.n_kv_heads;
    const int64_t v_elems = static_cast<int64_t>(cfg.d_head_v) * cfg.n_kv_heads;
    out.kv_bytes_per_token_per_attn_layer_f16 =
        static_cast<uint64_t>(ggml_row_size(GGML_TYPE_F16, k_elems) +
                              ggml_row_size(GGML_TYPE_F16, v_elems));
    out.kv_bytes_per_token_per_attn_layer_f32 =
        static_cast<uint64_t>(ggml_row_size(GGML_TYPE_F32, k_elems) +
                              ggml_row_size(GGML_TYPE_F32, v_elems));

    gguf_free(gctx);
    out.ok = true;
    return out;
}

} // namespace reasoner
} // namespace opengp
