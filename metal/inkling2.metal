/* Native controller and router kernels for the Inkling 2 logical-loop model. */

struct ds4_metal_args_inkling2 {
    uint32_t count;
    uint32_t n;
    uint32_t rows;
    uint32_t n_experts;
    uint32_t n_used;
    float scalar;
};

struct ds4_metal_args_inkling2_iq4_nl {
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t blocks_per_row;
    uint32_t pad;
};

struct ds4_metal_args_inkling2_expert_gemv {
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t n_experts;
    uint32_t n_used;
    uint32_t weight_type;
    uint32_t blocks_per_row;
    uint32_t input_per_expert;
    uint32_t n_tokens;
    uint32_t simd_width;
    uint32_t pad1;
    ulong expert_bytes;
};

/* Expert-bucketed route and matrix arguments have matching C structures in
 * ds4_metal.m. The map stride is n_tokens*n_used (max 256). */
struct ds4_metal_args_inkling2_route_map {
    uint32_t n_tokens;
    uint32_t n_experts;
    uint32_t n_used;
    uint32_t route_stride;
};

struct ds4_metal_args_inkling2_expert_gemm {
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t n_experts;
    uint32_t n_used;
    uint32_t n_tokens;
    uint32_t blocks_per_row;
    uint32_t input_per_expert;
    uint32_t route_stride;
    ulong expert_bytes;
};

struct ds4_metal_args_inkling2_situ {
    uint32_t n_used;
    uint32_t expert_dim;
    uint32_t n_tokens;
    uint32_t pad;
    float beta;
    float linear_beta;
};

struct ds4_metal_args_inkling2_mix {
    uint32_t hidden_dim;
    uint32_t state_count;
    uint32_t query_count;
    float epsilon;
};

struct ds4_metal_args_inkling2_mix_prefill {
    uint32_t hidden_dim;
    uint32_t state_count;
    uint32_t state_stride;
    uint32_t query_count;
    uint32_t n_tokens;
    uint32_t query_index;
    uint32_t append_current;
    uint32_t reverse_states;
    float epsilon;
};

struct ds4_metal_args_inkling2_strided_copy {
    uint32_t width;
    uint32_t n_tokens;
    uint32_t source_stride;
    uint32_t source_slot;
    uint32_t destination_stride;
    uint32_t destination_slot;
};

struct ds4_metal_args_inkling2_control_norm {
    uint32_t hidden_dim;
    float epsilon;
    uint32_t pad0;
    uint32_t pad1;
};

struct ds4_metal_args_inkling2_control_update {
    uint32_t hidden_dim;
    uint32_t n_tokens;
};

struct ds4_metal_args_inkling2_qk {
    uint32_t rows;
    uint32_t width;
    float threshold;
    float log_scale_alpha;
    float log_scale_floor;
    uint32_t apply_log_scale;
    uint32_t scalar_position_enabled;
    uint32_t pad0;
    ulong scalar_position;
};

struct ds4_metal_args_inkling2_relative_bias {
    uint32_t rows;
    uint32_t heads;
    uint32_t relative_dim;
    uint32_t relative_extent;
    uint32_t keys;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct ds4_metal_args_inkling2_attention {
    uint32_t query_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t capacity;
    uint32_t count;
    uint32_t sliding_window;
    uint32_t relative_extent;
    uint32_t has_sink;
    ulong oldest_position;
    ulong query_position;
};

struct ds4_metal_args_inkling2_attention_prefill {
    uint32_t query_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t capacity;
    uint32_t old_count;
    uint32_t n_tokens;
    uint32_t sliding_window;
    uint32_t relative_extent;
    uint32_t has_sink;
    ulong oldest_position;
    ulong first_position;
};

struct ds4_metal_args_inkling2_kv_append {
    uint32_t n_tokens;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t capacity;
    uint32_t first_token;
    uint32_t pad0;
    ulong first_position;
};

struct ds4_metal_args_inkling2_shortconv {
    uint32_t n_tokens;
    uint32_t n_channels;
    uint32_t n_heads;
    uint32_t kernel_size;
    uint32_t history_count;
    uint32_t has_dynamic_taps;
    uint32_t pad0;
    uint32_t pad1;
};

/* Canonical GGML IQ4_NL codebook from ggml-common.h (`kvalues_iq4nl`). */
constant short ds4_inkling2_iq4_nl_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

kernel void kernel_inkling2_gate_update(
        constant ds4_metal_args_inkling2 &args [[buffer(0)]],
        device const float *current [[buffer(1)]],
        device const float *message [[buffer(2)]],
        device const float *gain [[buffer(3)]],
        device const float *forget [[buffer(4)]],
        device float *out [[buffer(5)]],
        uint index [[thread_position_in_grid]]) {
    if (index >= args.count) return;
    const float keep = 1.0f - forget[index];
    out[index] = keep * current[index] + gain[index] * message[index];
}

kernel void kernel_inkling2_clip_l2_rows(
        constant ds4_metal_args_inkling2 &args [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device float *out [[buffer(2)]],
        threadgroup float *partial [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]],
        uint lanes [[threads_per_threadgroup]]) {
    if (row >= args.rows) return;
    device const float *row_x = x + (uint64_t)row * args.n;
    device float *row_out = out + (uint64_t)row * args.n;

    float sum = 0.0f;
    for (uint i = lane; i < args.n; i += lanes) {
        const float v = row_x[i];
        sum += v * v;
    }
    partial[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = lanes >> 1; stride > 0; stride >>= 1) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float norm = sqrt(partial[0]);
    const float scale = norm > args.scalar ? args.scalar / norm : 1.0f;
    for (uint i = lane; i < args.n; i += lanes) {
        row_out[i] = row_x[i] * scale;
    }
}

kernel void kernel_inkling2_logit_softcap(
        constant ds4_metal_args_inkling2 &args [[buffer(0)]],
        device const float *logits [[buffer(1)]],
        device float *out [[buffer(2)]],
        uint index [[thread_position_in_grid]]) {
    if (index >= args.count) return;
    const float value = logits[index];
    if (isinf(value)) {
        out[index] = value > 0.0f ? args.scalar : -args.scalar;
    } else {
        out[index] = args.scalar * tanh(value / args.scalar);
    }
}

static inline float inkling2_sigmoid(float x) {
    if (isnan(x)) return 0.0f;
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(x);
    return e / (1.0f + e);
}

static inline float inkling2_iq4_nl_weight(
        device const char *row_weights, uint feature) {
    const uint block_index = feature >> 5u;
    const uint within = feature & 31u;
    device const char *block = row_weights + (ulong)block_index * 18u;
    const float scale = float(*(device const half *)block);
    device const uchar *packed = (device const uchar *)(block + 2);
    const uchar byte = packed[within & 15u];
    const uint code = within < 16u ? (uint)(byte & 0x0fu) : (uint)(byte >> 4u);
    return scale * float(ds4_inkling2_iq4_nl_values[code]);
}

/* One lane owns one token. The fixed 128-way scan is small, deterministic,
 * and keeps tie handling and normalization identical across GPU families. */
kernel void kernel_inkling2_router_topk(
        constant ds4_metal_args_inkling2 &args [[buffer(0)]],
        device const float *logits [[buffer(1)]],
        device const float *correction_bias [[buffer(2)]],
        device int32_t *selected [[buffer(3)]],
        device float *weights [[buffer(4)]],
        uint token [[thread_position_in_grid]]) {
    if (token >= args.count) return;
    const uint n_experts = args.n_experts;
    device const float *token_logits = logits + (uint64_t)token * n_experts;
    uint chosen[4] = { 0u, 0u, 0u, 0u };
    float raw_scores[8];
    float total = 0.0f;

    for (uint rank = 0; rank < args.n_used; rank++) {
        int best_id = -1;
        float best_score = -INFINITY;
        for (uint expert = 0; expert < n_experts; expert++) {
            if (chosen[expert >> 5] & (1u << (expert & 31u))) continue;
            float score = inkling2_sigmoid(token_logits[expert]);
            float adjusted = score + correction_bias[expert];
            if (isnan(adjusted)) adjusted = -INFINITY;
            if (best_id < 0 || adjusted > best_score ||
                (adjusted == best_score && expert < (uint)best_id)) {
                best_id = (int)expert;
                best_score = adjusted;
            }
        }

        chosen[(uint)best_id >> 5] |= 1u << ((uint)best_id & 31u);
        selected[(uint64_t)token * args.n_used + rank] = best_id;
        const float score = inkling2_sigmoid(token_logits[(uint)best_id]);
        raw_scores[rank] = score;
        total += score;
    }

    const float denominator = total + 1e-20f;
    for (uint rank = 0; rank < args.n_used; rank++) {
        weights[(uint64_t)token * args.n_used + rank] =
            args.scalar * raw_scores[rank] / denominator;
    }
}

/* IQ4_NL stores 32 values in 18 bytes: an fp16 block scale followed by 16
 * bytes whose low nibbles encode values 0..15 and high nibbles encode 16..31.
 * Each threadgroup owns one output row and decodes weights in place. */
kernel void kernel_inkling2_gemv_iq4_nl(
        constant ds4_metal_args_inkling2_iq4_nl &args [[buffer(0)]],
        device const char *weights [[buffer(1)]],
        device const float *x [[buffer(2)]],
        device float *out [[buffer(3)]],
        threadgroup float *partial [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]],
        uint lanes [[threads_per_threadgroup]]) {
    if (row >= args.out_dim) return;
    const uint64_t row_bytes = (uint64_t)args.blocks_per_row * 18u;
    device const char *row_weights = weights + (uint64_t)row * row_bytes;
    float sum = 0.0f;
    for (uint i = lane; i < args.in_dim; i += lanes) {
        sum += inkling2_iq4_nl_weight(row_weights, i) * x[i];
    }
    partial[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = lanes >> 1u; stride > 0u; stride >>= 1u) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) out[row] = partial[0];
}

/* Selected-expert GEMV keeps routing IDs on device and gathers rows from the
 * shared physical expert tensor. Q8_0 and IQ4_NL use their native block bytes. */
kernel void kernel_inkling2_expert_gemv(
        constant ds4_metal_args_inkling2_expert_gemv &args [[buffer(0)]],
        device const char *weights [[buffer(1)]],
        device const int32_t *expert_ids [[buffer(2)]],
        device const float *x [[buffer(3)]],
        device float *out [[buffer(4)]],
#if defined(DS4_INKLING2_IQ4_TRACE)
        device uint *trace [[buffer(5)]],
#endif
        threadgroup float *partial [[threadgroup(0)]],
        uint group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]],
        uint lanes [[threads_per_threadgroup]]) {
    const uint groups_per_token = args.out_dim * args.n_used;
    const uint token = group / groups_per_token;
    const uint token_group = group - token * groups_per_token;
    const uint slot = token_group / args.out_dim;
    const uint row = token_group - slot * args.out_dim;
    if (token >= args.n_tokens || slot >= args.n_used || row >= args.out_dim) return;
    const uint route = token * args.n_used + slot;
    const int32_t expert = expert_ids[route];
    if (expert < 0 || (uint32_t)expert >= args.n_experts) {
        if (lane == 0u) out[(ulong)route * args.out_dim + row] = NAN;
        return;
    }
    const uint block_bytes = args.weight_type == 20u ? 18u : 34u;
    const ulong row_bytes = (ulong)args.blocks_per_row * block_bytes;
    device const char *row_weights = weights + (ulong)(uint32_t)expert * args.expert_bytes +
        (ulong)row * row_bytes;
#if defined(DS4_INKLING2_IQ4_TRACE)
    const uint trace_groups = (lanes + args.simd_width - 1u) / args.simd_width;
    const ulong trace_stride = (ulong)args.in_dim + lanes + trace_groups;
    const ulong trace_base = ((ulong)route * args.out_dim + row) * trace_stride;
#endif
    float sum = 0.0f;
    for (uint i = lane; i < args.in_dim; i += lanes) {
        const uint block_index = i >> 5u;
        const uint within = i & 31u;
        device const char *block = row_weights + (ulong)block_index * block_bytes;
        const float scale = float(*(device const half *)block);
        if (args.weight_type == 20u) {
            const ulong x_offset = args.input_per_expert != 0u ?
                (ulong)route * args.in_dim : (ulong)token * args.in_dim;
            sum += inkling2_iq4_nl_weight(row_weights, i) * x[x_offset + i];
        } else {
            const int8_t quant = *(device const int8_t *)(block + 2 + within);
            const ulong x_offset = args.input_per_expert != 0u ?
                (ulong)route * args.in_dim : (ulong)token * args.in_dim;
            sum += scale * float(quant) * x[x_offset + i];
        }
#if defined(DS4_INKLING2_IQ4_TRACE)
        trace[trace_base + i] = as_type<uint>(sum);
#endif
    }
#if defined(DS4_INKLING2_IQ4_TRACE)
    trace[trace_base + args.in_dim + lane] = as_type<uint>(sum);
#endif
    const float simd_total = simd_sum(sum);
    const uint simd_group = lane / args.simd_width;
#if defined(DS4_INKLING2_IQ4_TRACE)
    if (lane % args.simd_width == 0u)
        trace[trace_base + args.in_dim + lanes + simd_group] = as_type<uint>(simd_total);
#endif
    if (lane % args.simd_width == 0u) partial[simd_group] = simd_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < args.simd_width) {
        const uint simd_groups = (lanes + args.simd_width - 1u) / args.simd_width;
        const float total = simd_sum(lane < simd_groups ? partial[lane] : 0.0f);
        if (lane == 0u) out[(ulong)route * args.out_dim + row] = total;
    }
}

/* One workgroup per expert. Lane zero makes a stable scan of the small
 * token-major route list; no host sorting or readback is performed. The
 * dense stride covers repeated IDs even in adversarial unit fixtures. */
kernel void kernel_inkling2_expert_route_map(
        constant ds4_metal_args_inkling2_route_map &args [[buffer(0)]],
        device const int32_t *ids [[buffer(1)]],
        device uint *route_map [[buffer(2)]],
        device uint *route_counts [[buffer(3)]],
        uint expert [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]]) {
    if (expert >= args.n_experts || lane != 0u) return;
    const uint routes = args.n_tokens * args.n_used;
    uint count = 0;
    for (uint route = 0; route < routes; route++) {
        if (ids[route] == (int32_t)expert)
            route_map[(ulong)expert * args.route_stride + count++] = route;
    }
    route_counts[expert] = count;
}

/* Group all routes of one expert into a single output-row matrix operation.
 * The dequantized IQ4 row is staged ONCE per group in threadgroup memory;
 * each route is then multiplied against the shared row and scattered back
 * to its original route-major position. No dequantized expert bank exists. */
kernel void kernel_inkling2_expert_gemm_id_iq4_nl_scalar(
        constant ds4_metal_args_inkling2_expert_gemm &args [[buffer(0)]],
        device const char *weights [[buffer(1)]],
        device const uint *route_map [[buffer(2)]],
        device const uint *route_counts [[buffer(3)]],
        device const float *x [[buffer(4)]],
        device float *out [[buffer(5)]],
#if defined(DS4_INKLING2_IQ4_TRACE)
        device uint *trace [[buffer(6)]],
#endif
        threadgroup float *weight_row [[threadgroup(0)]],
        threadgroup float *partial [[threadgroup(1)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint2 thread_position [[thread_position_in_threadgroup]],
        uint2 threads_per_threadgroup [[threads_per_threadgroup]]) {
    const uint lane = thread_position.x +
        thread_position.y * threads_per_threadgroup.x;
    const uint lanes = threads_per_threadgroup.x *
        threads_per_threadgroup.y;
    const uint row = group.x;
    const uint expert = group.y;
    if (row >= args.out_dim || expert >= args.n_experts) return;
    const uint count = route_counts[expert];
    if (count == 0u) return;
    const ulong row_bytes = (ulong)args.blocks_per_row * 18u;
    device const char *row_weights = weights +
        (ulong)expert * args.expert_bytes + (ulong)row * row_bytes;
#if !defined(DS4_INKLING2_IQ4_DIAG_INLINE)
    for (uint i = lane; i < args.in_dim; i += lanes)
        weight_row[i] = inkling2_iq4_nl_weight(row_weights, i);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

    const uint simd_width = 32u;
    const uint simd_groups = (lanes + simd_width - 1u) / simd_width;
    for (uint rank = 0; rank < count; rank++) {
        const uint route = route_map[(ulong)expert * args.route_stride + rank];
        const ulong input_row = args.input_per_expert != 0u ?
            (ulong)route : (ulong)(route / args.n_used);
#if defined(DS4_INKLING2_IQ4_TRACE)
        const ulong trace_stride = (ulong)args.in_dim + lanes + simd_groups;
        const ulong trace_base = ((ulong)route * args.out_dim + row) * trace_stride;
#endif
        float sum = 0.0f;
#if defined(DS4_INKLING2_IQ4_CONTRACT_OFF)
        {
#pragma clang fp contract(off)
#endif
        for (uint i = lane; i < args.in_dim; i += lanes)
        {
#if defined(DS4_INKLING2_IQ4_DIAG_INLINE)
#if defined(DS4_INKLING2_IQ4_SEPARATE_PRODUCT)
            const volatile float product = inkling2_iq4_nl_weight(row_weights, i) *
                x[input_row * args.in_dim + i];
            sum += product;
#else
            sum += inkling2_iq4_nl_weight(row_weights, i) *
                x[input_row * args.in_dim + i];
#endif
#else
#if defined(DS4_INKLING2_IQ4_SEPARATE_PRODUCT)
            const volatile float product = weight_row[i] * x[input_row * args.in_dim + i];
            sum += product;
#else
            sum += weight_row[i] * x[input_row * args.in_dim + i];
#endif
#endif
#if defined(DS4_INKLING2_IQ4_TRACE)
            trace[trace_base + i] = as_type<uint>(sum);
#endif
        }
#if defined(DS4_INKLING2_IQ4_CONTRACT_OFF)
        }
#endif
#if defined(DS4_INKLING2_IQ4_TRACE)
        trace[trace_base + args.in_dim + lane] = as_type<uint>(sum);
#endif
        const float group_sum = simd_sum(sum);
#if defined(DS4_INKLING2_IQ4_TRACE)
        if (lane % simd_width == 0u)
            trace[trace_base + args.in_dim + lanes + lane / simd_width] =
                as_type<uint>(group_sum);
#endif
        if ((lane % simd_width) == 0u) partial[lane / simd_width] = group_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if defined(DS4_INKLING2_IQ4_DIAG_SIMD) || defined(DS4_INKLING2_IQ4_TWO_SIMD_FINAL)
        if (lane < simd_width) {
            const float value = simd_sum(lane < simd_groups ? partial[lane] : 0.0f);
            if (lane == 0u) out[(ulong)route * args.out_dim + row] = value;
        }
#else
        if (lane == 0u) {
            float value = 0.0f;
            for (uint simd = 0u; simd < simd_groups; simd++) value += partial[simd];
            out[(ulong)route * args.out_dim + row] = value;
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Tiled routed IQ4_NL GEMM. One SIMD-group computes up to a 32-route by
 * 8-output tile using four 8x8 FP32 accumulators. It decodes each IQ4_NL
 * weight tile once and reuses it across the active route matrices. */
kernel void kernel_inkling2_expert_gemm_id_iq4_nl(
        constant ds4_metal_args_inkling2_expert_gemm &args [[buffer(0)]],
        device const char *weights [[buffer(1)]],
        device const uint *route_map [[buffer(2)]],
        device const uint *route_counts [[buffer(3)]],
        device const float *x [[buffer(4)]],
        device float *out [[buffer(5)]],
        threadgroup float *activation_tile [[threadgroup(0)]],
        threadgroup float *weight_tile [[threadgroup(1)]],
        threadgroup float *output_tile [[threadgroup(2)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint2 thread_position [[thread_position_in_threadgroup]]) {
    const uint lane = thread_position.x;
    const uint output_base = group.x * 8u;
    const uint expert = group.y;
    if (output_base >= args.out_dim || expert >= args.n_experts) return;

    const uint count = route_counts[expert];
    if (count == 0u) return;

    const ulong row_bytes = (ulong)args.blocks_per_row * 18u;
    device const char *expert_weights =
        weights + (ulong)expert * args.expert_bytes;

    for (uint route_base = 0u; route_base < count; route_base += 32u) {
        const uint routes_remaining = count - route_base;
        const uint matrices = min(4u, (routes_remaining + 7u) / 8u);
        simdgroup_float8x8 accumulator[4];
        for (uint m = 0u; m < 4u; m++) {
            accumulator[m] =
                make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint k_base = 0u; k_base < args.in_dim; k_base += 8u) {
            for (uint i = lane; i < matrices * 64u; i += 32u) {
                const uint matrix = i / 64u;
                const uint element = i % 64u;
                const uint route_rank = route_base + matrix * 8u + element / 8u;
                const uint activation_k = k_base + element % 8u;
                if (route_rank < count) {
                    const uint route =
                        route_map[(ulong)expert * args.route_stride + route_rank];
                    const ulong input_row = args.input_per_expert != 0u ?
                        (ulong)route : (ulong)(route / args.n_used);
                    activation_tile[i] =
                        x[input_row * args.in_dim + activation_k];
                } else {
                    activation_tile[i] = 0.0f;
                }
            }

            for (uint i = lane; i < 64u; i += 32u) {
                const uint output_row = output_base + i % 8u;
                if (output_row < args.out_dim) {
                    device const char *row_weights = expert_weights +
                        (ulong)output_row * row_bytes;
                    const uint weight_k = k_base + i / 8u;
                    weight_tile[i] = inkling2_iq4_nl_weight(row_weights, weight_k);
                } else {
                    weight_tile[i] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 b;
            simdgroup_load(b, weight_tile, 8u, 0, false);
            for (uint m = 0u; m < matrices; m++) {
                simdgroup_float8x8 a;
                simdgroup_load(a, activation_tile + m * 64u, 8u, 0, false);
                simdgroup_multiply_accumulate(
                    accumulator[m], a, b, accumulator[m]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint m = 0u; m < matrices; m++)
            simdgroup_store(accumulator[m], output_tile + m * 64u,
                            8u, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < matrices * 64u; i += 32u) {
            const uint matrix = i / 64u;
            const uint element = i % 64u;
            const uint route_rank = route_base + matrix * 8u + element / 8u;
            const uint output_row = output_base + element % 8u;
            if (route_rank >= count || output_row >= args.out_dim) continue;
            const uint route =
                route_map[(ulong)expert * args.route_stride + route_rank];
            out[(ulong)route * args.out_dim + output_row] = output_tile[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline float inkling2_tanh_saturating(float value) {
    if (isinf(value)) return value >= 0.0f ? 1.0f : -1.0f;
    if (value >= 10.0f) return 1.0f;
    if (value <= -10.0f) return -1.0f;
    return tanh(value);
}

/* RMS-normalize the residual bank, score each state against one learned query,
 * then return its softmax-weighted normalized state. One group handles a query. */
kernel void kernel_inkling2_mix(
        constant ds4_metal_args_inkling2_mix &args [[buffer(0)]],
        device const float *states [[buffer(1)]],
        device const float *queries [[buffer(2)]],
        device float *out [[buffer(3)]],
        threadgroup float *partial [[threadgroup(0)]],
        threadgroup float *inverse_norm [[threadgroup(1)]],
        threadgroup float *scores [[threadgroup(2)]],
        threadgroup float *mix_weights [[threadgroup(3)]],
        uint query [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]],
        uint lanes [[threads_per_threadgroup]]) {
    if (query >= args.query_count) return;
    const ulong query_offset = (ulong)query * args.hidden_dim;
    const float score_scale = rsqrt(float(args.hidden_dim));
    for (uint state = 0; state < args.state_count; state++) {
        const ulong state_offset = (ulong)state * args.hidden_dim;
        float sum_sq = 0.0f;
        for (uint col = lane; col < args.hidden_dim; col += lanes) {
            const float value = states[state_offset + col];
            sum_sq += value * value;
        }
        partial[lane] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = lanes >> 1u; stride > 0u; stride >>= 1u) {
            if (lane < stride) partial[lane] += partial[lane + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            inverse_norm[state] = rsqrt(partial[0] / float(args.hidden_dim) + args.epsilon);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot = 0.0f;
        for (uint col = lane; col < args.hidden_dim; col += lanes) {
            dot += states[state_offset + col] * inverse_norm[state] *
                   queries[query_offset + col];
        }
        partial[lane] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = lanes >> 1u; stride > 0u; stride >>= 1u) {
            if (lane < stride) partial[lane] += partial[lane + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) scores[state] = partial[0] * score_scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        float max_score = -INFINITY;
        for (uint state = 0; state < args.state_count; state++)
            max_score = max(max_score, scores[state]);
        float denominator = 0.0f;
        for (uint state = 0; state < args.state_count; state++) {
            mix_weights[state] = exp(scores[state] - max_score);
            denominator += mix_weights[state];
        }
        const float inverse_denominator = 1.0f / denominator;
        for (uint state = 0; state < args.state_count; state++)
            mix_weights[state] *= inverse_denominator;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint col = lane; col < args.hidden_dim; col += lanes) {
        float value = 0.0f;
        for (uint state = 0; state < args.state_count; state++) {
            value += mix_weights[state] * inverse_norm[state] *
                     states[(ulong)state * args.hidden_dim + col];
        }
        out[query_offset + col] = value;
    }
}

/* Mix one selected query across token-major residual states. The optional
 * current row is appended after reversing the saved residual blocks. */
kernel void kernel_inkling2_mix_prefill(
        constant ds4_metal_args_inkling2_mix_prefill &args [[buffer(0)]],
        device const float *states [[buffer(1)]],
        device const float *current [[buffer(2)]],
        device const float *queries [[buffer(3)]],
        device float *out [[buffer(4)]],
        threadgroup float *partial [[threadgroup(0)]],
        threadgroup float *inverse_norm [[threadgroup(1)]],
        threadgroup float *scores [[threadgroup(2)]],
        threadgroup float *mix_weights [[threadgroup(3)]],
        uint token [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]],
        uint lanes [[threads_per_threadgroup]]) {
    if (token >= args.n_tokens) return;
    const uint source_state_count = args.state_count - args.append_current;
    const ulong state_row_offset =
        (ulong)token * args.state_stride * args.hidden_dim;
    const ulong current_offset = (ulong)token * args.hidden_dim;
    const ulong query_offset = (ulong)args.query_index * args.hidden_dim;
    const float score_scale = rsqrt(float(args.hidden_dim));

    for (uint state = 0; state < args.state_count; state++) {
        const bool appended = args.append_current != 0u &&
                              state + 1u == args.state_count;
        const uint source_state = appended ? 0u :
            (args.reverse_states != 0u
                ? source_state_count - 1u - state : state);
        const ulong state_offset = state_row_offset +
            (ulong)source_state * args.hidden_dim;
        float sum_sq = 0.0f;
        for (uint col = lane; col < args.hidden_dim; col += lanes) {
            const float value = appended ? current[current_offset + col] :
                                           states[state_offset + col];
            sum_sq += value * value;
        }
        partial[lane] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = lanes >> 1u; stride > 0u; stride >>= 1u) {
            if (lane < stride) partial[lane] += partial[lane + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u)
            inverse_norm[state] = rsqrt(partial[0] / float(args.hidden_dim) +
                                        args.epsilon);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot = 0.0f;
        for (uint col = lane; col < args.hidden_dim; col += lanes) {
            const float value = appended ? current[current_offset + col] :
                                           states[state_offset + col];
            dot += value * inverse_norm[state] * queries[query_offset + col];
        }
        partial[lane] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = lanes >> 1u; stride > 0u; stride >>= 1u) {
            if (lane < stride) partial[lane] += partial[lane + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) scores[state] = partial[0] * score_scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        float max_score = -INFINITY;
        for (uint state = 0; state < args.state_count; state++)
            max_score = max(max_score, scores[state]);
        float denominator = 0.0f;
        for (uint state = 0; state < args.state_count; state++) {
            mix_weights[state] = exp(scores[state] - max_score);
            denominator += mix_weights[state];
        }
        const float inverse_denominator = 1.0f / denominator;
        for (uint state = 0; state < args.state_count; state++)
            mix_weights[state] *= inverse_denominator;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint col = lane; col < args.hidden_dim; col += lanes) {
        float value = 0.0f;
        for (uint state = 0; state < args.state_count; state++) {
            const bool appended = args.append_current != 0u &&
                                  state + 1u == args.state_count;
            const uint source_state = appended ? 0u :
                (args.reverse_states != 0u
                    ? source_state_count - 1u - state : state);
            const ulong state_offset = state_row_offset +
                (ulong)source_state * args.hidden_dim;
            const float state_value = appended ? current[current_offset + col] :
                                                 states[state_offset + col];
            value += mix_weights[state] * inverse_norm[state] * state_value;
        }
        out[(ulong)token * args.hidden_dim + col] = value;
    }
}

/* Scatter contiguous token rows into a selected residual-bank slot. */
kernel void kernel_inkling2_strided_copy(
        constant ds4_metal_args_inkling2_strided_copy &args [[buffer(0)]],
        device const float *source [[buffer(1)]],
        device float *destination [[buffer(2)]],
        uint index [[thread_position_in_grid]]) {
    const uint element_count = args.width * args.n_tokens;
    if (index >= element_count) return;
    const uint token = index / args.width;
    const uint element = index % args.width;
    const ulong source_offset =
        ((ulong)token * args.source_stride + args.source_slot) * args.width +
        element;
    const ulong destination_offset =
        ((ulong)token * args.destination_stride + args.destination_slot) *
        args.width + element;
    destination[destination_offset] = source[source_offset];
}

/* Normalize current and message independently into consecutive rows. */
kernel void kernel_inkling2_control_prepare(
        constant ds4_metal_args_inkling2_control_norm &args [[buffer(0)]],
        device const float *current [[buffer(1)]],
        device const float *message [[buffer(2)]],
        device float *out [[buffer(3)]],
        threadgroup float *partial [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]],
        uint lanes [[threads_per_threadgroup]]) {
    const uint n_tokens = args.pad0 == 0u ? 1u : args.pad0;
    if (row >= 2u * n_tokens) return;
    const uint token = row / 2u;
    const uint input_kind = row % 2u;
    device const float *input = (input_kind == 0u ? current : message) +
        (ulong)token * args.hidden_dim;
    float sum_sq = 0.0f;
    for (uint col = lane; col < args.hidden_dim; col += lanes) {
        const float value = input[col];
        sum_sq += value * value;
    }
    partial[lane] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = lanes >> 1u; stride > 0u; stride >>= 1u) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inverse_norm = rsqrt(partial[0] / float(args.hidden_dim) + args.epsilon);
    const ulong offset = (ulong)token * 2u * args.hidden_dim +
                         (ulong)input_kind * args.hidden_dim;
    for (uint col = lane; col < args.hidden_dim; col += lanes)
        out[offset + col] = input[col] * inverse_norm;
}

/* Inkling loop update uses tanh-projected gain and forget values. */
kernel void kernel_inkling2_control_update(
        constant ds4_metal_args_inkling2_control_update &args [[buffer(0)]],
        device const float *current [[buffer(1)]],
        device const float *message [[buffer(2)]],
        device const float *gain [[buffer(3)]],
        device const float *forget [[buffer(4)]],
        device float *out [[buffer(5)]],
        uint index [[thread_position_in_grid]]) {
    const uint n_tokens = args.n_tokens == 0u ? 1u : args.n_tokens;
    if ((ulong)index >= (ulong)args.hidden_dim * n_tokens) return;
    const float gain_gate = inkling2_tanh_saturating(gain[index]);
    const float forget_gate = inkling2_tanh_saturating(forget[index]);
    out[index] = current[index] - forget_gate * current[index] +
                 gain_gate * message[index];
}

kernel void kernel_inkling2_situ(
        constant ds4_metal_args_inkling2_situ &args [[buffer(0)]],
        device const float *gate_up [[buffer(1)]],
        device float *out [[buffer(2)]],
        uint index [[thread_position_in_grid]]) {
    const uint count = args.n_tokens * args.n_used * args.expert_dim;
    if (index >= count) return;
    const uint route = index / args.expert_dim;
    const uint row = index - route * args.expert_dim;
    const ulong base = (ulong)route * 2u * args.expert_dim;
    const float gate = gate_up[base + row];
    const float up = gate_up[base + args.expert_dim + row];
    const float gate_act = args.beta * inkling2_tanh_saturating(gate / args.beta) *
        inkling2_sigmoid(gate);
    const float up_act = args.linear_beta *
        inkling2_tanh_saturating(up / args.linear_beta);
    out[index] = gate_act * up_act;
}

/* Accumulate already-computed, selected expert vectors without expanding the
 * quantized expert matrices into a dense temporary. */
kernel void kernel_inkling2_expert_accumulate(
        constant ds4_metal_args_inkling2 &args [[buffer(0)]],
        device const float *expert_outputs [[buffer(1)]],
        device const float *weights [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint row [[thread_position_in_grid]]) {
    if (row >= args.count) return;
    const uint token = row / args.n;
    const uint column = row - token * args.n;
    float sum = 0.0f;
    for (uint expert = 0; expert < args.n_used; expert++) {
        const uint route = token * args.n_used + expert;
        sum += weights[route] * expert_outputs[(ulong)route * args.n + column];
    }
    out[row] = sum;
}

/* Per-head scaled L2 clipping for Q/K/R states. Full-attention Q and relative
 * states apply log scaling only after the learned scale and clipping stages. */
kernel void kernel_inkling2_qk_prepare(
        constant ds4_metal_args_inkling2_qk &args [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device const float *learned_scale [[buffer(2)]],
        device const ulong *positions [[buffer(3)]],
        device float *out [[buffer(4)]],
        threadgroup float *partial [[threadgroup(0)]],
        uint row [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]],
        uint lanes [[threads_per_threadgroup]]) {
    if (row >= args.rows) return;
    const uint64_t offset = (uint64_t)row * args.width;
    const uint scale_row = args.pad0 == 0u ? row : row % args.pad0;
    const uint64_t scale_offset = (uint64_t)scale_row * args.width;
    float sum = 0.0f;
    for (uint col = lane; col < args.width; col += lanes) {
        const float value = x[offset + col] * learned_scale[scale_offset + col];
        sum += value * value;
    }
    partial[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = lanes >> 1u; stride > 0u; stride >>= 1u) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float norm = sqrt(partial[0]);
    const float clip = min(args.threshold / (norm + 1e-6f), 1.0f);
    float log_scale = 1.0f;
    if (args.apply_log_scale != 0u) {
        const ulong position = args.scalar_position_enabled != 0u
            ? args.scalar_position +
                (args.pad0 == 0u ? 0u : row / args.pad0)
            : positions[row];
        const float ratio = max((float(position) + 1.0f) /
                                args.log_scale_floor, 1.0f);
        log_scale += args.log_scale_alpha * log(ratio);
    }
    for (uint col = lane; col < args.width; col += lanes) {
        out[offset + col] = x[offset + col] * learned_scale[scale_offset + col] *
                            clip * log_scale;
    }
}

/* Project the per-query relative state against each learned distance profile.
 * Distances outside the learned extent contribute zero, as in the reference. */
kernel void kernel_inkling2_relative_bias(
        constant ds4_metal_args_inkling2_relative_bias &args [[buffer(0)]],
        device const float *relative_states [[buffer(1)]],
        device const float *projection [[buffer(2)]],
        device const long *relative_distances [[buffer(3)]],
        device float *out [[buffer(4)]],
        uint index [[thread_position_in_grid]]) {
    const uint64_t count = (uint64_t)args.rows * args.heads * args.keys;
    if (index >= count) return;
    const uint key = index % args.keys;
    const uint head = (index / args.keys) % args.heads;
    const uint row = index / ((uint64_t)args.keys * args.heads);
    const uint64_t distance_index = args.pad0 == 0u
        ? key : (uint64_t)row * args.pad0 + key;
    const long distance = relative_distances[distance_index];
    float sum = 0.0f;
    if (distance >= 0 && (ulong)distance < args.relative_extent) {
        const uint64_t state_offset =
            ((uint64_t)row * args.heads + head) * args.relative_dim;
        for (uint dim = 0; dim < args.relative_dim; dim++) {
            sum += relative_states[state_offset + dim] *
                   projection[(uint64_t)(uint)distance * args.relative_dim + dim];
        }
    }
    out[index] = sum;
}

/* One threadgroup owns each query head. Lanes cooperate over head dimensions;
 * the online softmax avoids materializing an 8192-entry score row while it
 * includes the learned zero-value sink in its denominator. */
kernel void kernel_inkling2_attention_decode(
        constant ds4_metal_args_inkling2_attention &args [[buffer(0)]],
        device const float *query [[buffer(1)]],
        device const half *key_cache [[buffer(2)]],
        device const half *value_cache [[buffer(3)]],
        device const float *relative_bias [[buffer(4)]],
        device const float *sink_logits [[buffer(5)]],
        device float *out [[buffer(6)]],
        uint head [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]],
        uint lanes [[threads_per_threadgroup]]) {
    if (head >= args.query_heads) return;
    threadgroup float partial[128];
    threadgroup float accumulated_value[128];
    threadgroup float current_logit;
    threadgroup float maximum;
    threadgroup float denominator;
    threadgroup float old_scale;
    threadgroup float new_scale;

    const uint heads_per_kv = args.query_heads / args.kv_heads;
    const uint kv_head = head / heads_per_kv;
    ulong key_start = args.oldest_position;
    ulong key_end = min(args.oldest_position + args.count,
                        args.query_position + 1ul);
    if (args.sliding_window != 0u) {
        const ulong window_start = args.query_position + 1ul > args.sliding_window
            ? args.query_position + 1ul - args.sliding_window : 0ul;
        key_start = max(key_start, window_start);
    }
    key_start = min(key_start, key_end);
    const float scale = rsqrt((float)args.head_dim);
    const float sink = args.has_sink != 0u ? sink_logits[head] : -FLT_MAX;
    const device float *q = query + (uint64_t)head * args.head_dim;
    accumulated_value[lane] = 0.0f;
    if (lane == 0u) {
        maximum = sink;
        denominator = args.has_sink != 0u ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ulong position = key_start; position < key_end; position++) {
        const uint ring = (uint)(position % args.capacity);
        const uint64_t row = ((uint64_t)ring * args.kv_heads + kv_head) * args.head_dim;
        float dot = 0.0f;
        for (uint dim = lane; dim < args.head_dim; dim += lanes) {
            dot += q[dim] * float(key_cache[row + dim]);
        }
        partial[lane] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = lanes >> 1u; stride > 0u; stride >>= 1u) {
            if (lane < stride) partial[lane] += partial[lane + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const ulong distance = args.query_position - position;
        const float bias = distance < args.relative_extent
            ? relative_bias[(uint64_t)head * args.relative_extent + distance] : 0.0f;
        if (lane == 0u) {
            current_logit = partial[0] * scale + bias;
            const float next_maximum = max(maximum, current_logit);
            old_scale = denominator == 0.0f ? 0.0f : exp(maximum - next_maximum);
            new_scale = exp(current_logit - next_maximum);
            denominator = denominator * old_scale + new_scale;
            maximum = next_maximum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float value = lane < args.head_dim
            ? float(value_cache[row + lane]) : 0.0f;
        accumulated_value[lane] = accumulated_value[lane] * old_scale +
                                  new_scale * value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane < args.head_dim) {
        out[(uint64_t)head * args.head_dim + lane] = denominator > 0.0f
            ? accumulated_value[lane] / denominator : 0.0f;
    }
}


/* Split-K global attention. Each 256-key tile stores an unnormalized
 * online-softmax (max, denominator, weighted value sum); the merge includes
 * the learned attention sink exactly once. */
kernel void kernel_inkling2_attention_split_partial(
        constant ds4_metal_args_inkling2_attention &args [[buffer(0)]],
        device const float *query [[buffer(1)]],
        device const half *key_cache [[buffer(2)]],
        device const half *value_cache [[buffer(3)]],
        device const float *relative_bias [[buffer(4)]],
        device float *scratch [[buffer(5)]],
        constant uint &tile_count [[buffer(6)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]],
        uint2 group_size [[threads_per_threadgroup]]) {
    const uint tile = group.x;
    const uint head = group.y;
    if (tile >= tile_count || head >= args.query_heads) return;
    const uint lanes = group_size.x;
    threadgroup float dot_parts[128];
    threadgroup float value_parts[128];
    threadgroup float maximum;
    threadgroup float denominator;
    threadgroup float old_scale;
    threadgroup float new_scale;

    const uint kv_head = head / (args.query_heads / args.kv_heads);
    const device float *q = query + (ulong)head * args.head_dim;
    const ulong tile_offset = (ulong)tile * 256ul;
    const ulong tile_end_offset = min(tile_offset + 256ul,
                                      (ulong)args.count);
    const ulong start = args.oldest_position + tile_offset;
    const ulong end = min(args.oldest_position + tile_end_offset,
                          args.query_position + 1ul);
    const float qk_scale = rsqrt((float)args.head_dim);
    value_parts[lane] = 0.0f;
    if (lane == 0u) {
        maximum = -INFINITY;
        denominator = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ulong position = start; position < end; ++position) {
        const uint ring = (uint)(position % args.capacity);
        const ulong kv_row = ((ulong)ring * args.kv_heads + kv_head) *
                             args.head_dim;
        float dot = 0.0f;
        for (uint d = lane; d < args.head_dim; d += lanes)
            dot += q[d] * float(key_cache[kv_row + d]);
        dot_parts[lane] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = lanes >> 1u; stride > 0u; stride >>= 1u) {
            if (lane < stride) dot_parts[lane] += dot_parts[lane + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const ulong distance = args.query_position - position;
        const float bias = distance < args.relative_extent
            ? relative_bias[(ulong)head * args.relative_extent + distance]
            : 0.0f;
        if (lane == 0u) {
            const float score = dot_parts[0] * qk_scale + bias;
            const float next_max = max(maximum, score);
            old_scale = denominator == 0.0f ? 0.0f : exp(maximum - next_max);
            new_scale = exp(score - next_max);
            denominator = denominator * old_scale + new_scale;
            maximum = next_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float v = lane < args.head_dim
            ? float(value_cache[kv_row + lane]) : 0.0f;
        value_parts[lane] = value_parts[lane] * old_scale + new_scale * v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong offset = ((ulong)head * tile_count + tile) *
                         (args.head_dim + 2u);
    if (lane == 0u) {
        scratch[offset] = maximum;
        scratch[offset + 1u] = denominator;
    }
    if (lane < args.head_dim)
        scratch[offset + 2u + lane] = value_parts[lane];
}

kernel void kernel_inkling2_attention_split_merge(
        constant ds4_metal_args_inkling2_attention &args [[buffer(0)]],
        device const float *scratch [[buffer(1)]],
        device const float *sink_logits [[buffer(2)]],
        device float *out [[buffer(3)]],
        constant uint &tile_count [[buffer(4)]],
        uint head [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]]) {
    if (head >= args.query_heads) return;
    threadgroup float group_max;
    threadgroup float group_denom;
    if (lane == 0u) {
        const float sink = args.has_sink ? sink_logits[head] : -INFINITY;
        float peak = sink;
        for (uint t = 0; t < tile_count; ++t) {
            const ulong offset = ((ulong)head * tile_count + t) *
                                 (args.head_dim + 2u);
            peak = max(peak, scratch[offset]);
        }
        float denom = args.has_sink ? exp(sink - peak) : 0.0f;
        for (uint t = 0; t < tile_count; ++t) {
            const ulong offset = ((ulong)head * tile_count + t) *
                                 (args.head_dim + 2u);
            denom += exp(scratch[offset] - peak) * scratch[offset + 1u];
        }
        group_max = peak;
        group_denom = denom;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < args.head_dim) {
        float numerator = 0.0f;
        for (uint t = 0; t < tile_count; ++t) {
            const ulong offset = ((ulong)head * tile_count + t) *
                                 (args.head_dim + 2u);
            numerator += exp(scratch[offset] - group_max) *
                         scratch[offset + 2u + lane];
        }
        out[(ulong)head * args.head_dim + lane] =
            group_denom > 0.0f ? numerator / group_denom : 0.0f;
    }
}

/* Causal prefill attention reads the previous context from the ring and the
 * current chunk from contiguous FP32 K/V rows. This keeps early queries from
 * observing cache slots overwritten by later tokens in the same chunk. */
kernel void kernel_inkling2_attention_prefill(
        constant ds4_metal_args_inkling2_attention_prefill &args [[buffer(0)]],
        device const float *query [[buffer(1)]],
        device const half *key_cache [[buffer(2)]],
        device const half *value_cache [[buffer(3)]],
        device const float *new_key [[buffer(4)]],
        device const float *new_value [[buffer(5)]],
        device const float *relative_bias [[buffer(6)]],
        device const float *sink_logits [[buffer(7)]],
        device float *out [[buffer(8)]],
        uint simd_width [[threads_per_simdgroup]],
        uint2 group [[threadgroup_position_in_grid]],
        uint2 thread_position [[thread_position_in_threadgroup]],
        uint2 threads_per_threadgroup [[threads_per_threadgroup]]) {
    const uint lane = thread_position.x;
    const uint lanes = threads_per_threadgroup.x;
    const uint head = group.x;
    const uint token = group.y;
    if (head >= args.query_heads || token >= args.n_tokens) return;

    threadgroup float partial[128];
    threadgroup float accumulated_value[128];
    threadgroup float current_logit;
    threadgroup float maximum;
    threadgroup float denominator;
    threadgroup float old_scale;
    threadgroup float new_scale;

    const uint heads_per_kv = args.query_heads / args.kv_heads;
    const uint kv_head = head / heads_per_kv;
    const ulong query_position = args.first_position + token;
    const ulong batch_end = args.first_position + args.n_tokens;
    ulong key_start = args.oldest_position;
    const ulong key_end = min(batch_end, query_position + 1ul);
    if (args.sliding_window != 0u) {
        const ulong window_start = query_position + 1ul > args.sliding_window
            ? query_position + 1ul - args.sliding_window : 0ul;
        key_start = max(key_start, window_start);
    }
    key_start = min(key_start, key_end);
    const float scale = rsqrt((float)args.head_dim);
    const ulong query_row = (ulong)token * args.query_heads + head;
    const float sink = args.has_sink != 0u
        ? sink_logits[query_row] : -FLT_MAX;
    const device float *q = query + query_row * args.head_dim;
    accumulated_value[lane] = 0.0f;
    if (lane == 0u) {
        maximum = sink;
        denominator = args.has_sink != 0u ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ulong position = key_start; position < key_end; position++) {
        const bool from_batch = position >= args.first_position;
        const uint ring = (uint)(position % args.capacity);
        const ulong old_row =
            ((ulong)ring * args.kv_heads + kv_head) * args.head_dim;
        const ulong batch_row =
            ((position - args.first_position) * args.kv_heads + kv_head) *
            args.head_dim;
        float dot_value = 0.0f;
        for (uint dim = lane; dim < args.head_dim; dim += lanes) {
            const float key_value = from_batch
                ? float(half(new_key[batch_row + dim]))
                : float(key_cache[old_row + dim]);
            dot_value += q[dim] * key_value;
        }
        partial[lane] = dot_value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = lanes >> 1u; stride >= simd_width; stride >>= 1u) {
            if (lane < stride) partial[lane] += partial[lane + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // The remaining butterfly fits within one SIMD group. Lane zero
        // observes the same descending-stride sum as the shared-memory tree.
        float dot = partial[lane];
        for (uint stride = simd_width >> 1u; stride > 0u; stride >>= 1u) {
            dot += simd_shuffle_down(dot, ushort(stride));
        }

        const ulong distance = query_position - position;
        const float bias = args.relative_extent != 0u &&
                           distance < args.relative_extent
            ? relative_bias[query_row * args.relative_extent + distance] : 0.0f;
        if (lane == 0u) {
            current_logit = dot * scale + bias;
            const float next_maximum = max(maximum, current_logit);
            old_scale = denominator == 0.0f
                ? 0.0f : exp(maximum - next_maximum);
            new_scale = exp(current_logit - next_maximum);
            denominator = denominator * old_scale + new_scale;
            maximum = next_maximum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float value = lane < args.head_dim
            ? (from_batch
                ? float(half(new_value[batch_row + lane]))
                : float(value_cache[old_row + lane]))
            : 0.0f;
        accumulated_value[lane] = accumulated_value[lane] * old_scale +
                                  new_scale * value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane < args.head_dim) {
        out[query_row * args.head_dim + lane] = denominator > 0.0f
            ? accumulated_value[lane] / denominator : 0.0f;
    }
}

/* Four query rows for one head share a 16-key FP16 K/V tile. Each SIMD
 * group owns one query and four dimensions per lane. The tile is loaded
 * cooperatively; inactive tail rows still participate in both barriers.
 * Use offsets from oldest_position for causal/window bounds so the last
 * legal absolute position does not overflow when rounding a tile. */
kernel void kernel_inkling2_attention_prefill_tiled(
        constant ds4_metal_args_inkling2_attention_prefill &args [[buffer(0)]],
        device const float *query [[buffer(1)]],
        device const half *key_cache [[buffer(2)]],
        device const half *value_cache [[buffer(3)]],
        device const float *new_key [[buffer(4)]],
        device const float *new_value [[buffer(5)]],
        device const float *relative_bias [[buffer(6)]],
        device const float *sink_logits [[buffer(7)]],
        device float *out [[buffer(8)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr uint TILE = 16u;
    constexpr uint DIM = 128u;
    const uint head = group.x;
    const uint token_base = group.y * 4u;
    const uint token = token_base + simd_group;
    const bool active = token < args.n_tokens;
    const uint kv_head = head / (args.query_heads / args.kv_heads);
    const ulong first_visible = (ulong)args.old_count + token_base + 1ul;
    const ulong visible = (ulong)args.old_count + token + 1ul;
    const ulong last_visible = (ulong)args.old_count +
        min(token_base + 4u, args.n_tokens);
    const ulong first_key = args.sliding_window != 0u &&
                            first_visible > args.sliding_window
        ? first_visible - args.sliding_window : 0ul;
    const ulong query_start = args.sliding_window != 0u &&
                              visible > args.sliding_window
        ? visible - args.sliding_window : 0ul;
    const ulong query_row = (ulong)token * args.query_heads + head;
    const float scale = rsqrt((float)args.head_dim);

    threadgroup half tile_k[TILE * DIM];
    threadgroup half tile_v[TILE * DIM];
    float4 q = float4(0.0f);
    float4 acc = float4(0.0f);
    float maximum = -FLT_MAX;
    float denominator = 0.0f;
    if (active) {
        for (uint d = 0u; d < 4u; ++d)
            q[d] = query[query_row * DIM + lane + d * 32u];
        if (lane == 0u && args.has_sink) {
            maximum = sink_logits[query_row];
            denominator = 1.0f;
        }
    }

    for (ulong base = first_key; base < last_visible; base += TILE) {
        const uint count = (uint)min((ulong)TILE, last_visible - base);
        // All 128 threads load one dimension from each valid key/value row.
        for (uint k = 0u; k < count; ++k) {
            const ulong offset = base + k;
            const ulong position = args.oldest_position + offset;
            const uint index = k * DIM + tid;
            if (offset >= args.old_count) {
                const ulong row = ((offset - args.old_count) * args.kv_heads +
                                   kv_head) * DIM;
                tile_k[index] = half(new_key[row + tid]);
                tile_v[index] = half(new_value[row + tid]);
            } else {
                const ulong row = ((position % args.capacity) * args.kv_heads +
                                   kv_head) * DIM;
                tile_k[index] = key_cache[row + tid];
                tile_v[index] = value_cache[row + tid];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint k = 0u; k < count; ++k) {
                const ulong offset = base + k;
                if (offset < query_start || offset >= visible) continue;
                // Match the baseline 128-lane descending-stride tree:
                // fold strides 64 and 32 locally, then 16, 8, 4, 2, 1
                // inside the SIMD group. A serial four-term sum followed
                // by simd_sum changes rounding in the recurrent model.
                const uint index = k * DIM + lane;
                float dot;
                {
#pragma clang fp contract(off)
                    // Baseline materializes each product before the first
                    // shared-memory barrier. Do not fuse a product into
                    // either of the two local reduction steps.
                    const float p0 = q[0] * float(tile_k[index]);
                    const float p1 = q[1] * float(tile_k[index + 32u]);
                    const float p2 = q[2] * float(tile_k[index + 64u]);
                    const float p3 = q[3] * float(tile_k[index + 96u]);
                    dot = (p0 + p2) + (p1 + p3);
                }
                for (uint stride = 16u; stride > 0u; stride >>= 1u)
                    dot += simd_shuffle_down(dot, ushort(stride));

                // As in the baseline, one lane owns the online softmax
                // state and broadcasts the scales to the value lanes.
                float old_scale = 0.0f;
                float new_scale = 0.0f;
                if (lane == 0u) {
                    const ulong distance = visible - 1ul - offset;
                    const float bias = args.relative_extent != 0u &&
                                       distance < args.relative_extent
                        ? relative_bias[query_row * args.relative_extent + distance] : 0.0f;
                    const float logit = dot * scale + bias;
                    const float next_maximum = max(maximum, logit);
                    old_scale = denominator == 0.0f
                        ? 0.0f : exp(maximum - next_maximum);
                    new_scale = exp(logit - next_maximum);
                    denominator = denominator * old_scale + new_scale;
                    maximum = next_maximum;
                }
                old_scale = simd_shuffle(old_scale, ushort(0));
                new_scale = simd_shuffle(new_scale, ushort(0));
                for (uint d = 0u; d < 4u; ++d) {
                    const float value = float(tile_v[index + d * 32u]);
                    acc[d] = acc[d] * old_scale + new_scale * value;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        denominator = simd_shuffle(denominator, ushort(0));
        for (uint d = 0u; d < 4u; ++d)
            out[query_row * DIM + lane + d * 32u] =
                denominator > 0.0f ? acc[d] / denominator : 0.0f;
    }
}

/* Experimental split-K prefill: separate old FP16 and new FP32 rows,
 * with the same FP16 rounding as the original prefill kernel. */
kernel void kernel_inkling2_attention_prefill_split_partial(
        constant ds4_metal_args_inkling2_attention_prefill &args [[buffer(0)]],
        device const float *query [[buffer(1)]],
        device const half *key_cache [[buffer(2)]],
        device const half *value_cache [[buffer(3)]],
        device const float *new_key [[buffer(4)]],
        device const float *new_value [[buffer(5)]],
        device const float *relative_bias [[buffer(6)]],
        device float *scratch [[buffer(7)]],
        constant uint &token_base [[buffer(8)]],
        constant uint &tile_count [[buffer(9)]],
        uint simd_width [[threads_per_simdgroup]],
        uint3 group [[threadgroup_position_in_grid]],
        uint3 thread_position [[thread_position_in_threadgroup]],
        uint3 threads_per_threadgroup [[threads_per_threadgroup]]) {
    const uint lane = thread_position.x;
    const uint lanes = threads_per_threadgroup.x;
    const uint tile = group.x;
    const uint head = group.y;
    const uint local_token = group.z;
    const uint token = token_base + local_token;
    if (head >= args.query_heads || token >= args.n_tokens || tile >= tile_count) return;
    const ulong visible = (ulong)args.old_count + token + 1ul;
    const ulong tile_offset = (ulong)tile * 256ul;
    /* Merge visits only tiles with at least one causal key. */
    if (tile_offset >= visible) return;

    threadgroup float partial[128];
    threadgroup float accumulated_value[128];
    threadgroup float current_logit;
    threadgroup float maximum;
    threadgroup float denominator;
    threadgroup float old_scale;
    threadgroup float new_scale;

    const uint heads_per_kv = args.query_heads / args.kv_heads;
    const uint kv_head = head / heads_per_kv;
    const ulong query_position = args.first_position + token;
    const ulong key_start = args.oldest_position + tile_offset;
    const ulong key_end = args.oldest_position + min(tile_offset + 256ul, visible);
    const float scale = rsqrt((float)args.head_dim);
    const ulong query_row = (ulong)token * args.query_heads + head;
    const device float *q = query + query_row * args.head_dim;
    accumulated_value[lane] = 0.0f;
    if (lane == 0u) {
        maximum = -INFINITY;
        denominator = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ulong position = key_start; position < key_end; position++) {
        const bool from_batch = position >= args.first_position;
        const uint ring = (uint)(position % args.capacity);
        const ulong old_row =
            ((ulong)ring * args.kv_heads + kv_head) * args.head_dim;
        const ulong batch_row =
            ((position - args.first_position) * args.kv_heads + kv_head) *
            args.head_dim;
        float dot_value = 0.0f;
        for (uint dim = lane; dim < args.head_dim; dim += lanes) {
            const float key_value = from_batch
                ? float(half(new_key[batch_row + dim]))
                : float(key_cache[old_row + dim]);
            dot_value += q[dim] * key_value;
        }
        partial[lane] = dot_value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = lanes >> 1u; stride >= simd_width; stride >>= 1u) {
            if (lane < stride) partial[lane] += partial[lane + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // The remaining butterfly fits within one SIMD group. Lane zero
        // observes the same descending-stride sum as the shared-memory tree.
        float dot = partial[lane];
        for (uint stride = simd_width >> 1u; stride > 0u; stride >>= 1u) {
            dot += simd_shuffle_down(dot, ushort(stride));
        }

        const ulong distance = query_position - position;
        const float bias = args.relative_extent != 0u &&
                           distance < args.relative_extent
            ? relative_bias[query_row * args.relative_extent + distance] : 0.0f;
        if (lane == 0u) {
            current_logit = dot * scale + bias;
            const float next_maximum = max(maximum, current_logit);
            old_scale = denominator == 0.0f
                ? 0.0f : exp(maximum - next_maximum);
            new_scale = exp(current_logit - next_maximum);
            denominator = denominator * old_scale + new_scale;
            maximum = next_maximum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float value = lane < args.head_dim
            ? (from_batch
                ? float(half(new_value[batch_row + lane]))
                : float(value_cache[old_row + lane]))
            : 0.0f;
        accumulated_value[lane] = accumulated_value[lane] * old_scale +
                                  new_scale * value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong offset = (((ulong)local_token * args.query_heads + head) *
                          tile_count + tile) * (args.head_dim + 2u);
    if (lane == 0u) {
        scratch[offset] = maximum;
        scratch[offset + 1u] = denominator;
    }
    if (lane < args.head_dim)
        scratch[offset + 2u + lane] = accumulated_value[lane];
}

/* Per-query reduction: partials exclude the sink, which enters only here.
 * Earlier queries never read scratch for future or empty tiles. */
kernel void kernel_inkling2_attention_prefill_split_merge(
        constant ds4_metal_args_inkling2_attention_prefill &args [[buffer(0)]],
        device const float *scratch [[buffer(1)]],
        device const float *sink_logits [[buffer(2)]],
        device float *out [[buffer(3)]],
        constant uint &token_base [[buffer(4)]],
        constant uint &tile_count [[buffer(5)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]]) {
    const uint head = group.x;
    const uint local_token = group.y;
    const uint token = token_base + local_token;
    if (head >= args.query_heads || token >= args.n_tokens) return;
    const ulong query_row = (ulong)token * args.query_heads + head;
    const uint valid_tiles = (uint)(((ulong)args.old_count + token + 256ul) / 256ul);
    const ulong row = ((ulong)local_token * args.query_heads + head) *
                      tile_count * (args.head_dim + 2u);
    threadgroup float peak;
    threadgroup float denom;
    if (lane == 0u) {
        const float sink = args.has_sink ? sink_logits[query_row] : -INFINITY;
        float m = sink;
        for (uint t = 0u; t < valid_tiles; ++t)
            m = max(m, scratch[row + (ulong)t * (args.head_dim + 2u)]);
        float z = args.has_sink ? exp(sink - m) : 0.0f;
        for (uint t = 0u; t < valid_tiles; ++t) {
            const ulong offset = row + (ulong)t * (args.head_dim + 2u);
            z += exp(scratch[offset] - m) * scratch[offset + 1u];
        }
        peak = m;
        denom = z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < args.head_dim) {
        float sum = 0.0f;
        for (uint t = 0u; t < valid_tiles; ++t) {
            const ulong offset = row + (ulong)t * (args.head_dim + 2u);
            sum += exp(scratch[offset] - peak) * scratch[offset + 2u + lane];
        }
        out[query_row * args.head_dim + lane] = denom > 0.0f ? sum / denom : 0.0f;
    }
}

/* Convert and append a batch into the FP16 ring after all causal queries have
 * consumed the old cache. For batches longer than the ring, each ring slot is
 * written exactly once by retaining only the newest rows. */
kernel void kernel_inkling2_kv_append_rows(
        constant ds4_metal_args_inkling2_kv_append &args [[buffer(0)]],
        device const float *new_key [[buffer(1)]],
        device const float *new_value [[buffer(2)]],
        device half *key_cache [[buffer(3)]],
        device half *value_cache [[buffer(4)]],
        uint index [[thread_position_in_grid]]) {
    const uint kv_width = args.kv_heads * args.head_dim;
    const uint append_tokens = args.n_tokens - args.first_token;
    const uint append_elements = append_tokens * kv_width;
    if (index >= append_elements) return;

    const uint token = index / kv_width;
    const uint element = index % kv_width;
    const uint source_token = args.first_token + token;
    const uint ring = (uint)((args.first_position + source_token) % args.capacity);
    const ulong cache_offset = (ulong)ring * kv_width + element;
    const ulong source_offset = (ulong)source_token * kv_width + element;
    key_cache[cache_offset] = half(new_key[source_offset]);
    value_cache[cache_offset] = half(new_value[source_offset]);
}

/* The attention gate is a sigmoid projection of the layer input, applied
 * before the output projection. */
kernel void kernel_inkling2_attention_output_gate(
        constant ds4_metal_args_inkling2 &args [[buffer(0)]],
        device const float *attention [[buffer(1)]],
        device const float *gate_logits [[buffer(2)]],
        device float *out [[buffer(3)]],
        uint index [[thread_position_in_grid]]) {
    if (index >= args.count) return;
    const float logit = gate_logits[index];
    const float gate = isnan(logit) ? logit : inkling2_sigmoid(logit);
    out[index] = attention[index] * gate;
}

/* Causal depthwise short convolution. The history stays chronological and is
 * updated by the same channel owner after all output tokens have consumed it. */
kernel void kernel_inkling2_shortconv(
        constant ds4_metal_args_inkling2_shortconv &args [[buffer(0)]],
        device const float *x [[buffer(1)]],
        device const float *static_taps [[buffer(2)]],
        device const float *dynamic_taps [[buffer(3)]],
        device float *history [[buffer(4)]],
        device float *out [[buffer(5)]],
        uint channel [[thread_position_in_grid]]) {
    if (channel >= args.n_channels) return;
    const uint width = args.n_channels;
    const uint head_dim = width / args.n_heads;
    const uint head = channel / head_dim;
    float previous[3] = {
        history[channel], history[width + channel], history[2u * width + channel]
    };
    uint history_count = args.history_count;
    for (uint i = 0; i < 3u - history_count; i++) previous[i] = 0.0f;
    const float divisor = sqrt((float)((args.has_dynamic_taps != 0u ? 2u : 1u) *
                                       args.kernel_size + 1u));
    for (uint token = 0; token < args.n_tokens; token++) {
        const float current = x[(uint64_t)token * width + channel];
        float sum = 0.0f;
        for (uint lag = 0; lag < args.kernel_size; lag++) {
            float sample = current;
            if (lag != 0u) {
                sample = lag <= history_count ? previous[3u - lag] : 0.0f;
            }
            float tap = static_taps[(uint64_t)channel * args.kernel_size +
                                    (args.kernel_size - 1u - lag)];
            if (args.has_dynamic_taps != 0u) {
                tap += dynamic_taps[((uint64_t)token * args.n_heads + head) *
                                    args.kernel_size + lag];
            }
            sum += sample * tap;
        }
        out[(uint64_t)token * width + channel] = (current + sum) / divisor;
        previous[0] = previous[1];
        previous[1] = previous[2];
        previous[2] = current;
        if (history_count < 3u) history_count++;
    }
    history[channel] = previous[0];
    history[width + channel] = previous[1];
    history[2u * width + channel] = previous[2];
}
