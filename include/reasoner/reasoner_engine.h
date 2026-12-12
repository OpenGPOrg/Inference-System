#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "reasoner/layer_graph.h"
#include "reasoner/backend_selector.h"
#include "reasoner/model_config.h"
#include "reasoner/weight_store.h"
#include "reasoner/kv_cache.h"
#include "reasoner/recurrent_cache.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct gguf_context;

namespace opengp {
namespace reasoner {

struct ReasoningOutput {
    std::vector<float> H_L;             // Contiguous FP32 hidden states after owned layer range [n_tokens * d_model]
    size_t             n_tokens   = 0;
    size_t             d_model    = 0;
    double             elapsed_ms = 0.0;
    std::vector<float> layer_l2_norms;  // L2 norm of last token vector after each owned layer
};

// Portable activation payload passed between distributed volunteer pipeline stages
struct ActivationPacket {
    std::vector<float>   hidden_states;      // [n_tokens * d_model]
    std::vector<int32_t> pos_ids;            // [n_tokens]
    size_t               n_tokens           = 0;
    size_t               d_model            = 0;
    int                  next_layer         = 0; // Global layer index expected by the next stage
    bool                 final_norm_applied = false;
};

class ReasoningEngine {
public:
    ReasoningEngine();
    ~ReasoningEngine();

    ReasoningEngine(const ReasoningEngine &) = delete;
    ReasoningEngine & operator=(const ReasoningEngine &) = delete;

    // Initialize model config, owned layer slice, backend, mmap WeightStore, KVCache, and gallocr
    bool initialize(const std::string &      gguf_filepath,
                    const ReasoningOptions & options = ReasoningOptions{});

    // Execute a single owned Transformer layer (local_layer_idx in [0 .. layer_range.count()-1])
    bool forward_layer(int             local_layer_idx,
                       const float *   H_in,
                       const int32_t * pos_ids,
                       const float *   kq_mask,
                       size_t          n_tokens,
                       size_t          n_past,
                       float *         H_out);

    // Execute owned layer slice [layer_range.start .. layer_range.end) (+ final RMSNorm if tail stage)
    bool forward(const float *     H_0,
                 const int32_t *   pos_ids,
                 size_t            n_tokens,
                 ReasoningOutput & output);

    // Modular pipeline-stage handoff: validates incoming packet layer boundary and emits outgoing packet
    bool forward_packet(const ActivationPacket & in,
                        ActivationPacket &       out,
                        ReasoningOutput *        telemetry = nullptr);

    // Optional diagnostic helper: project a single hidden state vector [d_model] against lm_head
    bool compute_logits_for_vector(const float *        hidden_vec,
                                   std::vector<float> & out_logits) const;

    // Single-node monolithic execution (fuses optional get_rows(token_embd) + all layers +
    // last-token output_norm + LM Head + optional on-device argmax into a single graph).
    bool forward_single_node(const int32_t *      token_ids,
                             const float *        H_0,
                             const int32_t *      pos_ids,
                             size_t               n_tokens,
                             bool                 want_argmax,
                             int32_t &            out_argmax_id,
                             std::vector<float> * out_logits,
                             double *             out_elapsed_ms = nullptr);

    // Async GPU 1-token greedy decode pipeline (overlaps GPU step t+1 with host detokenize + stdout I/O of token t)
    bool enqueue_decode_single_node_argmax(int32_t token_id, const float * H_0_single, int32_t pos_id);
    bool wait_decode_single_node_argmax(int32_t & out_argmax_id);
    bool is_async_decode_in_flight() const { return async_decode_in_flight_; }
    void sync_pending_async();

    void reset_kv_cache();
    void truncate_kv_cache(size_t new_n_past) {
        sync_pending_async();
        if (config_.is_hybrid_ssm()) {
            reset_kv_cache();
        } else {
            kv_cache_.truncate(new_n_past);
        }
    }

    const ModelConfig &      get_config() const { return config_; }
    const ReasoningOptions & get_options() const { return options_; }
    const LayerRange &          get_layer_range() const { return layer_range_; }
    const WeightStore &         get_weight_store() const { return weights_; }
    const KVCache &             get_kv_cache() const { return kv_cache_; }
    const RecurrentStateCache & get_recurrent_cache() const { return recurrent_cache_; }

    bool               is_gpu_active() const { return is_gpu_; }
    bool               is_igpu_active() const { return is_igpu_; }
    bool               is_fused_graph_active() const {
        return is_gpu_ ? (weights_.get_n_resident_layers() > 0) : (layer_range_.count() > 0);
    }
    bool               is_flash_attn_active() const { return gpu_use_flash_attn_; }
    bool               is_swiglu_fused_active() const { return gpu_use_swiglu_; }
    bool               is_set_rows_active() const { return gpu_use_set_rows_; }
    bool               is_lm_head_fused() const { return use_fused_lm_head_; }
    bool               is_token_embd_fused() const { return use_fused_lm_head_ && use_fused_token_embd_; }
    bool               is_argmax_fused() const { return use_fused_lm_head_ && use_fused_argmax_; }
    ggml_backend_t     get_gpu_backend() const { return is_gpu_ ? backend_ : nullptr; }
    GpuBackendKind     get_backend_kind() const { return backend_kind_; }
    const std::string & get_backend_name() const { return backend_name_; }
    int                get_active_threads() const { return active_threads_; }
    size_t             get_ctx_size() const { return active_ctx_size_; }
    size_t             get_scratch_bytes() const { return peak_scratch_bytes_; }

private:
    void cleanup();
    void invalidate_decode_cache();
    void reserve_fused_scratch();
    int  active_pad_kv_stride() const;

    bool initialize_impl(const std::string &      gguf_filepath,
                         const ReasoningOptions & options,
                         bool                     allow_vulkan_fallback);
    bool init_backend();
    void probe_gpu_fused_ops();
    bool preflight_vulkan_ops(std::string & unsupported_desc);
    void warmup_gpu_backend();
    bool execute_single_node_chunk(const int32_t *      token_ids,
                                   const float *        H_in,
                                   const int32_t *      pos_ids,
                                   size_t               n_tokens,
                                   size_t               n_past,
                                   bool                 with_tail,
                                   bool                 want_argmax,
                                   bool                 sync_now,
                                   int32_t *            out_argmax_id,
                                   std::vector<float> * out_logits);
    bool forward_gpu_fused_prefix(int             n_fused,
                                  bool            apply_final_norm,
                                  const float *   H_in,
                                  const int32_t * pos_ids,
                                  const float *   kq_mask_f32,
                                  size_t          n_tokens,
                                  size_t          n_past,
                                  float *         H_out);
    bool forward_batch(const float *     H_0,
                       const int32_t *   pos_ids,
                       size_t            n_tokens,
                       ReasoningOutput & output);

    ReasoningOptions options_;
    ModelConfig      config_;
    LayerRange       layer_range_;

    struct gguf_context * gctx_ = nullptr;

    ggml_backend_t           backend_        = nullptr;
    struct ggml_threadpool * cpu_threadpool_ = nullptr;
    ggml_gallocr_t           gallocr_        = nullptr;
    GpuBackendKind backend_kind_          = GpuBackendKind::NONE;
    bool           is_gpu_                = false;
    bool           is_igpu_               = false;
    bool           all_standard_attn_     = true;
    bool           gpu_use_flash_attn_    = false;
    bool           gpu_use_swiglu_        = false;
    bool           gpu_use_set_rows_      = false;
    bool           use_fused_lm_head_     = false;
    bool           use_fused_token_embd_  = false;
    bool           use_fused_argmax_      = false;
    int            active_threads_        = 1;
    std::string    backend_name_;

    // Cached 1-token decode graph (reused across 256-token CUDA / 64-token Vulkan KV buckets)
    struct CachedDecodeGraph {
        struct ggml_context * gctx             = nullptr;
        LayerGraphIO          io;
        int                   n_fused          = 0;
        bool                  apply_final_norm = false;
        bool                  use_token_embd   = false;
        bool                  last_token_only  = false;
        bool                  fuse_lm_head     = false;
        bool                  compute_argmax   = false;
        int                   n_kv_read        = 0;
        bool                  allocated        = false;
    } decode_cache_;

    // Reusable host staging buffers for async input/output transfers (alive until backend sync)
    std::vector<int64_t>     kv_row_idx_buf_;
    std::vector<ggml_fp16_t> mask_f16_buf_;
    std::vector<float>       mask_f32_buf_;
    std::vector<float>       pending_h_in_;
    int32_t                  pending_token_id_       = 0;
    int32_t                  pending_pos_id_         = 0;
    int32_t                  pending_argmax_id_      = -1;
    bool                     async_decode_in_flight_ = false;

    WeightStore         weights_;
    KVCache             kv_cache_;
    RecurrentStateCache recurrent_cache_;
    size_t              active_ctx_size_    = 0;
    size_t      peak_scratch_bytes_ = 0;
    bool        is_initialized_     = false;
};

} // namespace reasoner
} // namespace opengp
