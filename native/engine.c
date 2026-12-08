// Minimal CPU inference engine for the TinyLLM v9 quantized bundle (Apple Silicon).
//
// Weights stay in a read-only file mapping and are used in place (MLX int8 group
// quantization: value = scale * q + bias), so they never become dirty memory.
// Activations are fp32; matrix products use fp16 inputs with fp32 accumulation.
#include <arm_neon.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define BLOCK 16      // tokens processed together during prompt evaluation
#define GROUP 64      // quantization group size
#define MAX_THREADS 16
#define SPIN 20000    // busy-wait iterations before a worker goes to sleep

// ---------------------------------------------------------------- thread pool

typedef void (*job_fn)(void *arg, int begin, int end);

static struct {
    pthread_t threads[MAX_THREADS];
    int n_threads;
    pthread_mutex_t lock;
    pthread_cond_t wake;
    atomic_uint generation;
    atomic_int next, done, active;
    job_fn fn;
    void *arg;
    int total, grain;
} pool = {.lock = PTHREAD_MUTEX_INITIALIZER, .wake = PTHREAD_COND_INITIALIZER};

static void pool_run_chunks(void) {
    for (;;) {
        int begin = atomic_fetch_add(&pool.next, pool.grain);
        if (begin >= pool.total) return;
        int end = begin + pool.grain < pool.total ? begin + pool.grain : pool.total;
        pool.fn(pool.arg, begin, end);
        atomic_fetch_add(&pool.done, end - begin);
    }
}

static void *pool_worker(void *unused) {
    (void)unused;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    unsigned seen = 0;
    for (;;) {
        int spins = 0;
        while (atomic_load(&pool.generation) == seen && spins++ < SPIN) __asm__ volatile("yield");
        if (atomic_load(&pool.generation) == seen) {
            pthread_mutex_lock(&pool.lock);
            while (atomic_load(&pool.generation) == seen) pthread_cond_wait(&pool.wake, &pool.lock);
            pthread_mutex_unlock(&pool.lock);
        }
        // `active` keeps the publisher from rewriting the job while it is being read.
        atomic_fetch_add(&pool.active, 1);
        seen = atomic_load(&pool.generation);
        if (!(seen & 1)) pool_run_chunks();
        atomic_fetch_sub(&pool.active, 1);
    }
    return NULL;
}

static void parallel_for(job_fn fn, void *arg, int total, int grain) {
    if (pool.n_threads <= 1) { fn(arg, 0, total); return; }
    // Odd generation = job being written; workers skip it.
    atomic_fetch_add(&pool.generation, 1);
    while (atomic_load(&pool.active)) __asm__ volatile("yield");
    pool.fn = fn; pool.arg = arg; pool.total = total; pool.grain = grain;
    atomic_store(&pool.next, 0);
    atomic_store(&pool.done, 0);
    pthread_mutex_lock(&pool.lock);
    atomic_fetch_add(&pool.generation, 1);
    pthread_cond_broadcast(&pool.wake);
    pthread_mutex_unlock(&pool.lock);
    pool_run_chunks();
    while (atomic_load(&pool.done) < total) __asm__ volatile("yield");
}

static void pool_start(int n) {
    if (pool.n_threads) return;
    pool.n_threads = n < 1 ? 1 : n > MAX_THREADS ? MAX_THREADS : n;
    for (int i = 1; i < pool.n_threads; i++) pthread_create(&pool.threads[i], NULL, pool_worker, NULL);
}

// ---------------------------------------------------------------------- model

typedef struct { const uint8_t *w; const __fp16 *scales, *biases; int rows, cols; } Matrix;
typedef struct { const __fp16 *attn_norm, *ffn_norm; Matrix q, k, v, o, gate, up, down; } Layer;

typedef struct {
    int vocab, dim, n_layers, n_heads, n_kv, ffn, ctx, head_dim, pos;
    float eps;
    const uint8_t *map;
    size_t map_size;
    const __fp16 *emb, *norm;
    Layer *layers;
    __fp16 *keys, *values;  // [layer][kv_head][ctx][head_dim]
    float *cos, *sin;       // [ctx][head_dim]
    float *x, *h, *a, *b, *logits, *work;
    __fp16 *x16;
    float *xsum;
    int32_t *order;
    uint8_t *seen;
} Engine;

// offsets (bytes from the start of the file): token embedding, then per layer
// attn_norm, q/k/v/o (weight, scales, biases), ffn_norm, gate/up/down (idem), final norm.
Engine *engine_new(const char *path, const int64_t *offsets, const int *config, float theta,
                   float eps, int n_threads) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }
    void *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return NULL;

    Engine *e = calloc(1, sizeof *e);
    e->map = map; e->map_size = (size_t)st.st_size;
    e->vocab = config[0]; e->dim = config[1]; e->n_layers = config[2];
    e->n_heads = config[3]; e->n_kv = config[4]; e->ffn = config[5]; e->ctx = config[6];
    e->head_dim = e->dim / e->n_heads;
    e->eps = eps;

    int i = 0;
#define PTR(type) ((const type *)(e->map + offsets[i++]))
#define MATRIX(m, r, c) do { m.w = PTR(uint8_t); m.scales = PTR(__fp16); m.biases = PTR(__fp16); \
                             m.rows = r; m.cols = c; } while (0)
    e->emb = PTR(__fp16);
    e->layers = calloc((size_t)e->n_layers, sizeof *e->layers);
    int kv_dim = e->n_kv * e->head_dim;
    for (int l = 0; l < e->n_layers; l++) {
        Layer *y = &e->layers[l];
        y->attn_norm = PTR(__fp16);
        MATRIX(y->q, e->dim, e->dim); MATRIX(y->k, kv_dim, e->dim);
        MATRIX(y->v, kv_dim, e->dim); MATRIX(y->o, e->dim, e->dim);
        y->ffn_norm = PTR(__fp16);
        MATRIX(y->gate, e->ffn, e->dim); MATRIX(y->up, e->ffn, e->dim);
        MATRIX(y->down, e->dim, e->ffn);
    }
    e->norm = PTR(__fp16);

    size_t kv = (size_t)e->n_layers * e->n_kv * e->ctx * e->head_dim;
    e->keys = calloc(kv, sizeof(__fp16));
    e->values = calloc(kv, sizeof(__fp16));
    int wide = e->ffn > e->dim ? e->ffn : e->dim;
    e->x = malloc(sizeof(float) * BLOCK * e->dim);
    e->h = malloc(sizeof(float) * BLOCK * e->dim);
    e->a = malloc(sizeof(float) * BLOCK * wide);
    e->b = malloc(sizeof(float) * BLOCK * wide);
    e->x16 = malloc(sizeof(__fp16) * BLOCK * wide);
    e->xsum = malloc(sizeof(float) * BLOCK * (wide / GROUP));
    e->logits = calloc((size_t)e->vocab, sizeof(float));
    e->work = malloc(sizeof(float) * e->vocab);
    e->order = malloc(sizeof(int32_t) * e->vocab);
    e->seen = malloc((size_t)e->vocab);

    // Same float32 formulas then fp16 rounding as the MLX reference.
    e->cos = malloc(sizeof(float) * e->ctx * e->head_dim);
    e->sin = malloc(sizeof(float) * e->ctx * e->head_dim);
    int half = e->head_dim / 2;
    for (int p = 0; p < e->ctx; p++)
        for (int j = 0; j < half; j++) {
            float freq = expf((float)(2 * j) * (-logf(theta) / (float)e->head_dim));
            float angle = (float)p * freq;
            float c = (float)(__fp16)cosf(angle), s = (float)(__fp16)sinf(angle);
            e->cos[p * e->head_dim + j] = e->cos[p * e->head_dim + half + j] = c;
            e->sin[p * e->head_dim + j] = e->sin[p * e->head_dim + half + j] = s;
        }
    pool_start(n_threads);
    return e;
}

void engine_reset(Engine *e) { e->pos = 0; }
int engine_position(const Engine *e) { return e->pos; }
const float *engine_logits(const Engine *e) { return e->logits; }

// ------------------------------------------------------------------- kernels

static inline float dot_f16(const __fp16 *a, const __fp16 *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        float16x8_t a0 = vld1q_f16(a + i), a1 = vld1q_f16(a + i + 8);
        float16x8_t b0 = vld1q_f16(b + i), b1 = vld1q_f16(b + i + 8);
        s0 = vfmlalq_low_f16(s0, a0, b0); s1 = vfmlalq_high_f16(s1, a0, b0);
        s2 = vfmlalq_low_f16(s2, a1, b1); s3 = vfmlalq_high_f16(s3, a1, b1);
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; i++) sum += (float)a[i] * (float)b[i];
    return sum;
}

typedef struct { const Matrix *m; const __fp16 *x; const float *xsum; float *out; int n; } MatJob;

// out[t][r] for rows [4*begin, 4*end): four rows share each load of the input.
static void matmul_rows(void *arg, int begin, int end) {
    const MatJob *job = arg;
    const Matrix *m = job->m;
    int groups = m->cols / GROUP;
    for (int block = begin; block < end; block++) {
        int r0 = block * 4;
        const uint8_t *w = m->w + (size_t)r0 * m->cols;
        const __fp16 *s = m->scales + (size_t)r0 * groups, *bias = m->biases + (size_t)r0 * groups;
        for (int t = 0; t < job->n; t++) {
            const __fp16 *x = job->x + (size_t)t * m->cols;
            const float *xsum = job->xsum + (size_t)t * groups;
            float32x4_t acc[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
            float offset[4] = {0, 0, 0, 0};
            for (int g = 0; g < groups; g++) {
                float16x8_t xv[8];
                for (int k = 0; k < 8; k++) xv[k] = vld1q_f16(x + g * GROUP + 8 * k);
                for (int r = 0; r < 4; r++) {
                    const uint8_t *row = w + (size_t)r * m->cols + g * GROUP;
                    float32x4_t d0 = vdupq_n_f32(0), d1 = d0, d2 = d0, d3 = d0;
#pragma clang loop unroll(full)
                    for (int k = 0; k < 4; k++) {
                        uint8x16_t q = vld1q_u8(row + 16 * k);
                        float16x8_t lo = vcvtq_f16_u16(vmovl_u8(vget_low_u8(q)));
                        float16x8_t hi = vcvtq_f16_u16(vmovl_high_u8(q));
                        d0 = vfmlalq_low_f16(d0, lo, xv[2 * k]);
                        d1 = vfmlalq_high_f16(d1, lo, xv[2 * k]);
                        d2 = vfmlalq_low_f16(d2, hi, xv[2 * k + 1]);
                        d3 = vfmlalq_high_f16(d3, hi, xv[2 * k + 1]);
                    }
                    float32x4_t d = vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3));
                    acc[r] = vfmaq_n_f32(acc[r], d, (float)s[r * groups + g]);
                    offset[r] += (float)bias[r * groups + g] * xsum[g];
                }
            }
            for (int r = 0; r < 4; r++)
                job->out[(size_t)t * m->rows + r0 + r] = vaddvq_f32(acc[r]) + offset[r];
        }
    }
}

// x: n vectors of m->cols fp32, out: n vectors of m->rows fp32.
static void matmul(Engine *e, const Matrix *m, const float *x, float *out, int n) {
    int groups = m->cols / GROUP;
    for (int t = 0; t < n; t++)
        for (int g = 0; g < groups; g++) {
            float sum = 0;
            for (int i = 0; i < GROUP; i++) {
                int at = t * m->cols + g * GROUP + i;
                e->x16[at] = (__fp16)x[at];
                sum += (float)e->x16[at];
            }
            e->xsum[t * groups + g] = sum;
        }
    MatJob job = {m, e->x16, e->xsum, out, n};
    parallel_for(matmul_rows, &job, m->rows / 4, 4);
}

static void rms_norm(const float *x, const __fp16 *weight, float eps, float *out, int dim) {
    float sum = 0;
    for (int i = 0; i < dim; i++) sum += x[i] * x[i];
    float scale = 1.0f / sqrtf(sum / (float)dim + eps);
    for (int i = 0; i < dim; i++) out[i] = x[i] * scale * (float)weight[i];
}

static void rope(const Engine *e, float *v, int pos) {
    int d = e->head_dim, half = d / 2;
    const float *c = e->cos + (size_t)pos * d, *s = e->sin + (size_t)pos * d;
    for (int j = 0; j < half; j++) {
        float a = v[j], b = v[j + half];
        v[j] = a * c[j] - b * s[j];
        v[j + half] = b * c[j + half] + a * s[j + half];
    }
}

typedef struct { Engine *e; int layer, n; const float *q; float *out; } AttnJob;

static void attend(void *arg, int begin, int end) {
    const AttnJob *job = arg;
    Engine *e = job->e;
    int d = e->head_dim, per_kv = e->n_heads / e->n_kv;
    float scale = 1.0f / sqrtf((float)d);
    for (int item = begin; item < end; item++) {
        int t = item / e->n_heads, head = item % e->n_heads, kv = head / per_kv;
        size_t base = ((size_t)job->layer * e->n_kv + kv) * e->ctx * d;
        int length = e->pos + t + 1;  // causal: only positions up to this token
        __fp16 q[d];
        for (int i = 0; i < d; i++) q[i] = (__fp16)job->q[t * e->dim + head * d + i];
        float scores[e->ctx], max = -INFINITY, total = 0;
        for (int j = 0; j < length; j++) {
            scores[j] = dot_f16(q, e->keys + base + (size_t)j * d, d) * scale;
            if (scores[j] > max) max = scores[j];
        }
        for (int j = 0; j < length; j++) total += scores[j] = expf(scores[j] - max);
        float *out = job->out + t * e->dim + head * d;
        memset(out, 0, sizeof(float) * d);
        for (int j = 0; j < length; j++) {
            float32x4_t p = vdupq_n_f32(scores[j] / total);
            const __fp16 *v = e->values + base + (size_t)j * d;
            for (int i = 0; i < d; i += 8) {
                float16x8_t val = vld1q_f16(v + i);
                vst1q_f32(out + i, vfmaq_f32(vld1q_f32(out + i), vcvt_f32_f16(vget_low_f16(val)), p));
                vst1q_f32(out + i + 4, vfmaq_f32(vld1q_f32(out + i + 4), vcvt_high_f32_f16(val), p));
            }
        }
    }
}

typedef struct { Engine *e; const __fp16 *x; } HeadJob;

static void output_head(void *arg, int begin, int end) {
    const HeadJob *job = arg;
    Engine *e = job->e;
    for (int v = begin; v < end; v++)
        e->logits[v] = dot_f16(e->emb + (size_t)v * e->dim, job->x, e->dim);
}

static void forward_block(Engine *e, const int32_t *tokens, int n, int want_logits) {
    int dim = e->dim, d = e->head_dim, kv_dim = e->n_kv * d;
    for (int t = 0; t < n; t++) {
        const __fp16 *row = e->emb + (size_t)tokens[t] * dim;
        for (int i = 0; i < dim; i++) e->x[t * dim + i] = (float)row[i];
    }
    for (int l = 0; l < e->n_layers; l++) {
        const Layer *y = &e->layers[l];
        for (int t = 0; t < n; t++)
            rms_norm(e->x + t * dim, y->attn_norm, e->eps, e->h + t * dim, dim);

        for (int part = 0; part < 2; part++) {  // keys then values, into the cache
            matmul(e, part ? &y->v : &y->k, e->h, e->a, n);
            __fp16 *cache = part ? e->values : e->keys;
            for (int t = 0; t < n; t++)
                for (int kv = 0; kv < e->n_kv; kv++) {
                    float *vec = e->a + t * kv_dim + kv * d;
                    if (!part) rope(e, vec, e->pos + t);
                    __fp16 *dst = cache + (((size_t)l * e->n_kv + kv) * e->ctx + e->pos + t) * d;
                    for (int i = 0; i < d; i++) dst[i] = (__fp16)vec[i];
                }
        }
        matmul(e, &y->q, e->h, e->a, n);
        for (int t = 0; t < n; t++)
            for (int head = 0; head < e->n_heads; head++)
                rope(e, e->a + t * dim + head * d, e->pos + t);
        AttnJob attn = {e, l, n, e->a, e->b};
        parallel_for(attend, &attn, n * e->n_heads, 1);
        matmul(e, &y->o, e->b, e->h, n);
        for (int i = 0; i < n * dim; i++) e->x[i] += e->h[i];

        for (int t = 0; t < n; t++)
            rms_norm(e->x + t * dim, y->ffn_norm, e->eps, e->h + t * dim, dim);
        matmul(e, &y->gate, e->h, e->a, n);
        matmul(e, &y->up, e->h, e->b, n);
        for (int i = 0; i < n * e->ffn; i++)
            e->a[i] = e->a[i] / (1.0f + expf(-e->a[i])) * e->b[i];
        matmul(e, &y->down, e->a, e->h, n);
        for (int i = 0; i < n * dim; i++) e->x[i] += e->h[i];
    }
    e->pos += n;
    if (want_logits) {
        rms_norm(e->x + (n - 1) * dim, e->norm, e->eps, e->h, dim);
        for (int i = 0; i < dim; i++) e->x16[i] = (__fp16)e->h[i];
        HeadJob head = {e, e->x16};
        parallel_for(output_head, &head, e->vocab, 512);
    }
}

// Append n tokens to the context; logits are those of the last one.
int engine_eval(Engine *e, const int32_t *tokens, int n) {
    if (n <= 0 || e->pos + n > e->ctx) return -1;
    for (int i = 0; i < n; i++)
        if (tokens[i] < 0 || tokens[i] >= e->vocab) return -2;
    for (int i = 0; i < n; i += BLOCK) {
        int size = n - i < BLOCK ? n - i : BLOCK;
        forward_block(e, tokens + i, size, i + size == n);
    }
    return 0;
}

// ------------------------------------------------------------------ sampling

static const float *sort_values;

static int by_value_desc(const void *a, const void *b) {
    int32_t i = *(const int32_t *)a, j = *(const int32_t *)b;
    if (sort_values[i] != sort_values[j]) return sort_values[i] < sort_values[j] ? 1 : -1;
    return i - j;
}

static float kth_largest(float *v, int n, int k) {
    int lo = 0, hi = n - 1, target = k - 1;
    while (lo < hi) {
        float pivot = v[lo + (hi - lo) / 2];
        int i = lo, j = hi;
        while (i <= j) {
            while (v[i] > pivot) i++;
            while (v[j] < pivot) j--;
            if (i <= j) { float tmp = v[i]; v[i++] = v[j]; v[j--] = tmp; }
        }
        if (target <= j) hi = j;
        else if (target >= i) lo = i;
        else break;
    }
    return v[target];
}

static double next_uniform(uint64_t *state) {  // splitmix64
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return (double)((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
}

// Same order as the Python server: repetition penalty, no-repeat n-gram,
// temperature, top-k, top-p. temperature <= 0 means greedy.
int engine_sample(Engine *e, const int32_t *history, int n, float temperature, int top_k,
                  float top_p, float penalty, int ngram, uint64_t *rng) {
    int vocab = e->vocab;
    float *l = e->work;
    memcpy(l, e->logits, sizeof(float) * vocab);
    if (penalty > 1.0f) {
        memset(e->seen, 0, (size_t)vocab);
        for (int i = 0; i < n; i++) {
            int id = history[i];
            if (id < 0 || id >= vocab || e->seen[id]) continue;
            e->seen[id] = 1;
            l[id] = l[id] > 0 ? l[id] / penalty : l[id] * penalty;
        }
    }
    if (ngram > 1 && n >= ngram - 1) {
        const int32_t *tail = history + n - (ngram - 1);
        for (int i = 0; i + ngram <= n; i++)
            if (!memcmp(history + i, tail, sizeof(int32_t) * (size_t)(ngram - 1)))
                l[history[i + ngram - 1]] = -INFINITY;
    }
    int best = 0;
    for (int i = 1; i < vocab; i++)
        if (l[i] > l[best]) best = i;
    if (temperature <= 0) return best;

    for (int i = 0; i < vocab; i++) l[i] /= temperature;
    float cutoff = -INFINITY;
    if (top_k > 0 && top_k < vocab) {
        float *copy = malloc(sizeof(float) * vocab);
        memcpy(copy, l, sizeof(float) * vocab);
        cutoff = kth_largest(copy, vocab, top_k);
        free(copy);
    }
    int count = 0;
    for (int i = 0; i < vocab; i++)
        if (l[i] >= cutoff && l[i] > -INFINITY) e->order[count++] = i;
    if (!count) return best;
    sort_values = l;
    qsort(e->order, (size_t)count, sizeof *e->order, by_value_desc);

    float max = l[e->order[0]];
    double total = 0;
    for (int i = 0; i < count; i++) total += exp((double)(l[e->order[i]] - max));
    int kept = count;
    if (top_p < 1.0f) {
        double before = 0;  // probability mass ahead of the current token
        for (int i = 0; i < count; i++) {
            if (i > 0 && before > top_p) { kept = i; break; }
            before += exp((double)(l[e->order[i]] - max)) / total;
        }
    }
    double mass = 0;
    for (int i = 0; i < kept; i++) mass += exp((double)(l[e->order[i]] - max));
    double pick = next_uniform(rng) * mass;
    for (int i = 0; i < kept; i++) {
        pick -= exp((double)(l[e->order[i]] - max));
        if (pick <= 0) return e->order[i];
    }
    return e->order[kept - 1];
}
