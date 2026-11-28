#pragma once

#include "reasoner/backend_selector.h"

#include <cstdint>
#include <string>
#include <vector>

namespace opengp {
namespace reasoner {

struct HardwareProfile {
    GpuBackendKind backend_kind     = GpuBackendKind::NONE;
    std::string    backend_name     = "CPU"; // "CUDA", "METAL", "VULKAN", or "CPU"
    std::string    device_name;
    bool           is_gpu           = false;
    bool           is_igpu          = false;
    uint64_t       free_vram_bytes  = 0;
    uint64_t       total_vram_bytes = 0;
    uint64_t       free_ram_bytes   = 0;
    uint64_t       total_ram_bytes  = 0;
    int32_t        cpu_threads      = 1;
    std::string    gpu_fail_reason;
};

struct ModelInspection {
    bool                  ok                        = false;
    std::string           error;
    std::string           filepath;
    std::string           model_name;
    std::string           arch;
    int32_t               n_layers                  = 0;
    int32_t               d_model                   = 0;
    int32_t               d_ff                      = 0;
    int32_t               n_heads                   = 0;
    int32_t               n_kv_heads                = 0;
    int32_t               d_head_k                  = 0;
    int32_t               d_head_v                  = 0;
    int32_t               vocab_size                = 0;
    int32_t               context_length            = 0;
    bool                  is_hybrid_ssm             = false;
    bool                  has_chat_template         = false;
    bool                  tied_embeddings           = false;
    uint64_t              file_size_bytes           = 0;
    uint64_t              embed_bytes               = 0;
    uint64_t              lm_head_bytes             = 0;
    uint64_t              output_norm_bytes         = 0;
    uint64_t              total_layer_weight_bytes  = 0;
    uint64_t              kv_bytes_per_token_per_attn_layer_f16 = 0;
    uint64_t              kv_bytes_per_token_per_attn_layer_f32 = 0;
    std::vector<uint64_t> layer_weight_bytes;
    std::vector<bool>     layer_is_ssm;
};

// Probe compute device capabilities (GPU via select_gpu_backend + host RAM + CPU threads).
// Releases any temporary GPU backend handle immediately so no VRAM stays reserved.
HardwareProfile probe_hardware(int  gpu_device_id   = -1,
                               int  cpu_threads     = 0,
                               bool allow_slow_igpu = false);

// Inspect GGUF metadata and tensor descriptors without allocating or mapping model weights.
ModelInspection inspect_model(const std::string & gguf_filepath);

} // namespace reasoner
} // namespace opengp
