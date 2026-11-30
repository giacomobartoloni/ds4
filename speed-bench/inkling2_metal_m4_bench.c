#define _DARWIN_C_SOURCE

#include "ds4_gpu.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    QUERY_HEADS = 24,
    KV_HEADS = 8,
    HEAD_DIM = 128,
    SLIDING_WINDOW = 1024,
    CONTEXT = 8192,
    WARMUP = 2,
    RUNS = 3,
    REPETITIONS = 3,
};

bool ds4_log_is_tty(FILE *fp) {
    (void)fp;
    return false;
}

static double monotonic_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

static int run_case(const char *name, ds4_gpu_tensor *out,
                    const ds4_gpu_tensor *query,
                    const ds4_gpu_tensor *keys,
                    const ds4_gpu_tensor *values,
                    const ds4_gpu_tensor *bias,
                    const ds4_gpu_tensor *sinks,
                    uint32_t capacity, uint32_t count,
                    uint64_t oldest_position, uint64_t query_position,
                    uint32_t sliding_window) {
    for (uint32_t i = 0; i < WARMUP; i++) {
        if (!ds4_gpu_inkling2_attention_decode_tensor(
                out, query, keys, values, bias, sinks,
                QUERY_HEADS, KV_HEADS, HEAD_DIM, capacity, count,
                oldest_position, query_position, sliding_window,
                SLIDING_WINDOW)) return 0;
    }
    for (uint32_t run = 0; run < RUNS; run++) {
        const double start = monotonic_ms();
        for (uint32_t i = 0; i < REPETITIONS; i++) {
            if (!ds4_gpu_inkling2_attention_decode_tensor(
                    out, query, keys, values, bias, sinks,
                    QUERY_HEADS, KV_HEADS, HEAD_DIM, capacity, count,
                    oldest_position, query_position, sliding_window,
                    SLIDING_WINDOW)) return 0;
        }
        const double elapsed = monotonic_ms() - start;
        fprintf(stderr, "Inkling2 synthetic %s run %u: %.3f ms/op\n",
                name, run + 1u, elapsed / REPETITIONS);
    }
    return 1;
}

/* Identical buffers and causal range, rotating the eligible paths. */
static int run_prefill_ab(const ds4_gpu_tensor *keys,
                          const ds4_gpu_tensor *values) {
    enum { MAX_T = DS4_INKLING_GPU_MOE_MAX_TOKENS,
           QW = QUERY_HEADS * HEAD_DIM, KW = KV_HEADS * HEAD_DIM };
    static const uint32_t counts[] = {2048u, CONTEXT, CONTEXT, CONTEXT, CONTEXT,
                                      0u, 1024u, 1024u};
    static const uint32_t chunks[] = {8u, 8u, 32u, 128u, 512u, 32u, 32u, 512u};
    static const uint32_t windows[] = {0u, 0u, 0u, 0u, 0u, 0u, 1024u, 1024u};
    static const char *names[] = {"baseline", "split-K", "tiled"};
    const char *env = "DS4_INKLING2_PREFILL_SPLIT_K";
    const char *disable = "DS4_METAL_DISABLE_INKLING2_PREFILL_SPLIT_K";
    const char *tiled_env = "DS4_INKLING2_PREFILL_TILED";
    const char *tiled_disable = "DS4_METAL_DISABLE_INKLING2_PREFILL_TILED";
    const char *prior_tiled = getenv(tiled_env);
    const char *prior_tiled_disable = getenv(tiled_disable);
    char *saved_tiled = prior_tiled ? strdup(prior_tiled) : NULL;
    char *saved_tiled_disable = prior_tiled_disable ? strdup(prior_tiled_disable) : NULL;
    const char *prior = getenv(env);
    const char *prior_disable = getenv(disable);
    char *saved = prior ? strdup(prior) : NULL;
    char *saved_disable = prior_disable ? strdup(prior_disable) : NULL;
    const uint64_t qbytes = (uint64_t)MAX_T * QW * sizeof(float);
    const uint64_t kvbytes = (uint64_t)MAX_T * KW * sizeof(float);
    const uint64_t bbytes = (uint64_t)MAX_T * QUERY_HEADS * SLIDING_WINDOW * sizeof(float);
    const uint64_t sbytes = (uint64_t)MAX_T * QUERY_HEADS * sizeof(float);
    float *host = calloc(1, (size_t)bbytes);
    ds4_gpu_tensor *q = NULL, *nk = NULL, *nv = NULL, *bias = NULL;
    ds4_gpu_tensor *sink = NULL, *out = NULL;
    int ok = host && (!prior || saved) && (!prior_disable || saved_disable) &&
        (!prior_tiled || saved_tiled) && (!prior_tiled_disable || saved_tiled_disable);
    int changed = 0;
    if (!ok) goto cleanup;
    changed = 1;
    if (unsetenv(disable) != 0 || unsetenv(tiled_disable) != 0) {
        ok = 0; goto cleanup;
    }
    q = ds4_gpu_tensor_alloc(qbytes); nk = ds4_gpu_tensor_alloc(kvbytes);
    nv = ds4_gpu_tensor_alloc(kvbytes); bias = ds4_gpu_tensor_alloc(bbytes);
    sink = ds4_gpu_tensor_alloc(sbytes); out = ds4_gpu_tensor_alloc(qbytes);
    ok = q && nk && nv && bias && sink && out &&
        ds4_gpu_tensor_write(q, 0, host, qbytes) &&
        ds4_gpu_tensor_write(nk, 0, host, kvbytes) &&
        ds4_gpu_tensor_write(bias, 0, host, bbytes) &&
        ds4_gpu_tensor_write(sink, 0, host, sbytes);
    if (!ok) goto cleanup;
    for (size_t i = 0; i < (size_t)MAX_T * KW; ++i) host[i] = 1.0f;
    ok = ds4_gpu_tensor_write(nv, 0, host, kvbytes);
    for (size_t c = 0; ok && c < sizeof(chunks) / sizeof(chunks[0]); ++c) {
        const uint32_t old = counts[c], n = chunks[c], window = windows[c];
        if (n > MAX_T) continue;
        const bool split_ok = window == 0u && (uint64_t)old + n >= 2048u;
        const uint32_t modes = split_ok ? 3u : 2u;
        double sum[3] = {0.0, 0.0, 0.0};
        /* Rotate order: one warmup, then three synchronous measurements. */
        for (uint32_t run = 0; ok && run <= RUNS; ++run) {
            for (uint32_t k = 0; ok && k < modes; ++k) {
                uint32_t mode = (run + k) % modes;
                if (!split_ok && mode == 1u) mode = 2u;
                ok = setenv(env, mode == 1u ? "1" : "0", 1) == 0 &&
                     setenv(tiled_env, mode == 2u ? "1" : "0", 1) == 0;
                if (!ok) break;
                // Check dispatch outside the timed runs to avoid labelling
                // a fallback as a measured experimental kernel.
                if (run == 0u) ds4_gpu_test_set_flags(DS4_GPU_TEST_COUNT_KERNELS);
                const uint64_t before = run == 0u
                    ? ds4_gpu_test_kernel_runs(mode == 2u
                        ? "kernel_inkling2_attention_prefill_tiled"
                        : mode == 1u ? "kernel_inkling2_attention_prefill_split_partial"
                                     : "kernel_inkling2_attention_prefill") : 0u;
                const double start = monotonic_ms();
                ok = ds4_gpu_inkling2_attention_prefill_tensor(
                    out, q, keys, values, nk, nv, bias, sink,
                    QUERY_HEADS, KV_HEADS, HEAD_DIM, CONTEXT, old, n,
                    0u, old, window, SLIDING_WINDOW);
                const double ms = monotonic_ms() - start;
                if (run == 0u) {
                    const uint64_t after = ds4_gpu_test_kernel_runs(mode == 2u
                        ? "kernel_inkling2_attention_prefill_tiled"
                        : mode == 1u ? "kernel_inkling2_attention_prefill_split_partial"
                                     : "kernel_inkling2_attention_prefill");
                    ds4_gpu_test_set_flags(0u);
                    if (after <= before) {
                        fprintf(stderr, "Inkling2 prefill %s kernel not selected\n", names[mode]);
                        ok = 0;
                    }
                }
                if (ok && run != 0u) {
                    sum[mode] += ms;
                    fprintf(stderr, "Inkling2 prefill old=%u tokens=%u window=%u %s run %u: %.3f ms/chunk (%.3f ms/query)\n",
                            old, n, window, names[mode], run, ms, ms / n);
                }
            }
        }
        if (ok && sum[2] > 0.0) {
            fprintf(stderr, "Inkling2 prefill A/B old=%u tokens=%u window=%u baseline=%.3f tiled=%.3f ms/chunk speedup=%.3fx\n",
                    old, n, window, sum[0] / RUNS, sum[2] / RUNS, sum[0] / sum[2]);
            if (split_ok && sum[1] > 0.0)
                fprintf(stderr, "Inkling2 prefill A/B old=%u tokens=%u split-K=%.3f tiled=%.3f ms/chunk speedup=%.3fx\n",
                        old, n, sum[1] / RUNS, sum[2] / RUNS, sum[1] / sum[2]);
        }
    }
cleanup:
    if (changed && (saved ? setenv(env, saved, 1) : unsetenv(env))) ok = 0;
    if (changed && (saved_disable ? setenv(disable, saved_disable, 1) : unsetenv(disable))) ok = 0;
    if (changed && (saved_tiled ? setenv(tiled_env, saved_tiled, 1) : unsetenv(tiled_env))) ok = 0;
    if (changed && (saved_tiled_disable ? setenv(tiled_disable, saved_tiled_disable, 1) : unsetenv(tiled_disable))) ok = 0;
    free(saved_tiled); free(saved_tiled_disable);
    free(saved); free(saved_disable); free(host);
    ds4_gpu_tensor_free(q); ds4_gpu_tensor_free(nk); ds4_gpu_tensor_free(nv);
    ds4_gpu_tensor_free(bias); ds4_gpu_tensor_free(sink); ds4_gpu_tensor_free(out);
    return ok;
}

int main(void) {
    const uint64_t kv_width = (uint64_t)KV_HEADS * HEAD_DIM;
    const uint64_t kv_elements = (uint64_t)CONTEXT * kv_width;
    uint16_t *keys_host = calloc((size_t)kv_elements, sizeof(uint16_t));
    uint16_t *values_host = malloc((size_t)kv_elements * sizeof(uint16_t));
    float *query_host = calloc((size_t)QUERY_HEADS * HEAD_DIM, sizeof(float));
    float *bias_host = calloc((size_t)QUERY_HEADS * SLIDING_WINDOW, sizeof(float));
    float *sink_host = calloc(QUERY_HEADS, sizeof(float));
    if (!keys_host || !values_host || !query_host || !bias_host || !sink_host) {
        fprintf(stderr, "Inkling2 M4 benchmark host allocation failed\n");
        free(keys_host);
        free(values_host);
        free(query_host);
        free(bias_host);
        free(sink_host);
        return 1;
    }
    for (uint64_t i = 0; i < kv_elements; i++) values_host[i] = 0x3c00u;

    ds4_gpu_tensor *query = ds4_gpu_tensor_alloc(
        (uint64_t)QUERY_HEADS * HEAD_DIM * sizeof(float));
    ds4_gpu_tensor *keys = ds4_gpu_tensor_alloc(kv_elements * sizeof(uint16_t));
    ds4_gpu_tensor *values = ds4_gpu_tensor_alloc(kv_elements * sizeof(uint16_t));
    ds4_gpu_tensor *bias = ds4_gpu_tensor_alloc(
        (uint64_t)QUERY_HEADS * SLIDING_WINDOW * sizeof(float));
    ds4_gpu_tensor *sinks = ds4_gpu_tensor_alloc(QUERY_HEADS * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(
        (uint64_t)QUERY_HEADS * HEAD_DIM * sizeof(float));
    int ok = query && keys && values && bias && sinks && out && ds4_gpu_init() &&
        ds4_gpu_tensor_write(query, 0, query_host,
            (uint64_t)QUERY_HEADS * HEAD_DIM * sizeof(float)) &&
        ds4_gpu_tensor_write(keys, 0, keys_host, kv_elements * sizeof(uint16_t)) &&
        ds4_gpu_tensor_write(values, 0, values_host, kv_elements * sizeof(uint16_t)) &&
        ds4_gpu_tensor_write(bias, 0, bias_host,
            (uint64_t)QUERY_HEADS * SLIDING_WINDOW * sizeof(float)) &&
        ds4_gpu_tensor_write(sinks, 0, sink_host, QUERY_HEADS * sizeof(float));
    if (ok) {
        fprintf(stderr,
                "Inkling2 synthetic M4 attention benchmark: %u query heads, "
                "%u KV heads x %u dim, %u warmups, %u runs x %u synchronous ops; "
                "no model weights\n",
                QUERY_HEADS, KV_HEADS, HEAD_DIM, WARMUP, RUNS, REPETITIONS);
        ok = run_case("SWA-1024", out, query, keys, values, bias, sinks,
                      SLIDING_WINDOW, SLIDING_WINDOW,
                      CONTEXT - SLIDING_WINDOW, CONTEXT - 1u,
                      SLIDING_WINDOW) &&
             run_case("full-8192", out, query, keys, values, bias, sinks,
                      CONTEXT, CONTEXT, 0, CONTEXT - 1u, 0);
        if (ok) ok = run_prefill_ab(keys, values);
    }
    if (!ok) fprintf(stderr, "Inkling2 M4 attention benchmark failed\n");
    ds4_gpu_tensor_free(query);
    ds4_gpu_tensor_free(keys);
    ds4_gpu_tensor_free(values);
    ds4_gpu_tensor_free(bias);
    ds4_gpu_tensor_free(sinks);
    ds4_gpu_tensor_free(out);
    ds4_gpu_cleanup();
    free(keys_host);
    free(values_host);
    free(query_host);
    free(bias_host);
    free(sink_host);
    return ok ? 0 : 1;
}
