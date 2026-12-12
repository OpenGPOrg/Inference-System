#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

struct gguf_context;

namespace opengp {
namespace reasoner {

enum class DevicePreference {
    AUTO, // Prefer GPU (CUDA -> Metal -> Vulkan) if present at runtime, fall back to multi-threaded CPU
    GPU,  // Require a GPU backend (CUDA, Metal, or Vulkan)
    CPU   // Force multi-threaded CPU execution
};

enum class KVPrecision {
    F16,
    F32,
    Q8_0,
    Q4_0
};

enum class RopeTypeOverride {
    AUTO, // Infer from GGUF general.architecture (NEOX vs NORM)
    NORM, // Interleaved complex pairs (GGML_ROPE_TYPE_NORM = 0)
    NEOX  // Split-half pairs (GGML_ROPE_TYPE_NEOX = 2)
};

// Optional single-node monolithic LM Head fusion placement
enum class SingleNodeLmHeadMode {
    DISABLED, // Standalone Phase-2-only mode (opengp_reasoner / distributed ActivationPacket nodes)
    AUTO,     // Fuse LM Head into single-node graph when all layers are resident & VRAM headroom permits
    GPU,      // Prefer GPU LM Head fusion when GPU backend is active and all layers are resident
    CPU       // Keep LM Head on zero-copy Host mmap (fuses on CPU backend; uses CPU LmHead when GPU active)
};

// Contiguous slice of Transformer blocks owned by this engine instance [start, end)
struct LayerRange {
    int start            = 0;  // Inclusive global layer index
    int end              = -1; // Exclusive global layer index (-1 resolves to n_layers)
    int apply_final_norm = -1; // -1 = auto (true iff end == n_layers), 0 = false, 1 = true

    int count() const { return (end > start) ? (end - start) : 0; }

    bool should_apply_final_norm(int total_layers) const {
        if (apply_final_norm == 0) return false;
        if (apply_final_norm == 1) return true;
        return end == total_layers;
    }
};

// Runtime-configurable options for the Reasoning Engine (zero hardcoded model limits)
struct ReasoningOptions {
    DevicePreference     device              = DevicePreference::AUTO;
    int                  gpu_device_id       = -1;    // -1 = auto (CUDA: 0; Vulkan: first dGPU else first iGPU)
    int                  n_threads           = 0;     // 0 = auto-detect hardware concurrency
    KVPrecision          kv_precision        = KVPrecision::F16;
    size_t               ctx_size            = 512;   // Fixed upfront context size (halved at init if memory insufficient)
    float                vram_utilization    = 0.80f; // Fraction of free VRAM usable for resident weights + KV
    RopeTypeOverride     rope_type           = RopeTypeOverride::AUTO;
    LayerRange           layers;                      // Subset of layers to load & execute (for modular/distributed nodes)
    SingleNodeLmHeadMode single_node_lm_head = SingleNodeLmHeadMode::DISABLED;
    bool                 verbose             = true;
};

// Model hyperparameters extracted dynamically from GGUF <arch>.* metadata
struct ModelConfig {
    std::string arch;

    int32_t n_layers       = 0;
    int32_t d_model        = 0;
    int32_t d_ff           = 0;
    int32_t n_heads        = 0;
    int32_t n_kv_heads     = 0;
    int32_t d_head_k       = 0;
    int32_t d_head_v       = 0;
    int32_t context_length = 0; // Informational metadata from GGUF (not an engine cap)

    float   rms_norm_eps   = 1e-5f;
    int32_t rope_dim       = 0;
    float   rope_freq_base = 10000.0f;
    int32_t rope_mode      = 0; // GGML_ROPE_TYPE_NORM (0) or GGML_ROPE_TYPE_NEOX (2)

    // Hybrid SSM / Gated DeltaNet parameters (0 if pure Attention model)
    int32_t ssm_conv_kernel         = 0;
    int32_t ssm_state_size          = 0;
    int32_t ssm_group_count         = 0;
    int32_t ssm_time_step_rank      = 0;
    int32_t ssm_inner_size          = 0;
    int32_t full_attention_interval = 0;
    int32_t nextn_predict_layers    = 0;

    bool is_hybrid_ssm() const { return ssm_state_size > 0 && ssm_inner_size > 0; }
    float embd_scale() const {
        return (arch.find("gemma") != std::string::npos) ? std::sqrt(static_cast<float>(d_model)) : 1.0f;
    }

    bool load_from_gguf(const struct gguf_context * gctx, const ReasoningOptions & opts);
    void print_summary() const;
};

} // namespace reasoner
} // namespace opengp
