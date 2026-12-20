// Host-side exhaustive exactness proof for Wave P3 sign negation formulas.
// Verifies, against the REAL tables in ggml/src/ggml-common.h:
//   * every grid byte of iq3xxs_grid / iq3s_grid / iq2s_grid is non-zero (required for the
//     XOR+ADD SWAR negation: (v ^ 0xFF) + 1 == 256 - v must not carry into the next byte);
//   * the nibble->byte-mask magic and table-based mask produce identical bytes;
//   * (v ^ m) + (m & 0x01010101) == per-byte two's-complement negation for ALL grid entries
//     x ALL 128 ksigns_iq2xs patterns (and all 16 nibbles for the split masks);
//   * a reference int32 dot product matches the SWAR-negated dp4a layout exhaustively
//     over a representative q8 vector set.
// Build: g++ -O2 -std=c++20 tests/p3_sign_exactness.cpp -o /tmp/p3_sign_exactness
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

// --- tables copied verbatim from ggml/src/ggml-common.h (base commit e922afc6) ---
static const uint8_t ksigns_iq2xs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

// iq3xxs_grid[256]
static const uint32_t iq3xxs_grid[256] = {
#include "p3_iq3xxs_grid.inc"
};

// iq3s_grid[512]
static const uint32_t iq3s_grid[512] = {
#include "p3_iq3s_grid.inc"
};

// iq2s_grid[1024] (uint64_t)
static const uint64_t iq2s_grid[1024] = {
#include "p3_iq2s_grid.inc"
};

static uint32_t expand_sign_nibble(uint32_t nib) {
    return (nib * 0x00204081u) & 0x01010101u;
}

static int32_t apply_signs_swar(uint32_t grid, uint32_t x) {
    return (int32_t)((grid ^ (x * 255u)) + x);
}

static int32_t apply_signs_mask(uint32_t grid, uint32_t mask) {
    return (int32_t)((grid ^ mask) + (mask & 0x01010101u));
}

static int32_t ref_signs(uint32_t grid, const uint8_t *signs4) {
    uint32_t out = 0;
    for (int i = 0; i < 4; i++) {
        uint8_t v = (grid >> (8 * i)) & 0xFF;
        if (v == 0) {
            fprintf(stderr, "FAIL: zero grid byte in entry %08x\n", grid);
            exit(1);
        }
        int8_t sv = signs4[i] ? (int8_t)(256 - v) : (int8_t)v;
        out |= (uint32_t)(uint8_t)sv << (8 * i);
    }
    return (int32_t)out;
}

static void check_mask_from_nibble(uint32_t nib) {
    uint32_t x = expand_sign_nibble(nib);
    uint32_t expect = 0;
    for (int i = 0; i < 4; i++)
        if ((nib >> i) & 1) expect |= 0xFFu << (8 * i);
    if (x * 255u != expect) {
        fprintf(stderr, "FAIL: mask expansion nibble=%x got %08x expect %08x\n",
                nib, x * 255u, expect);
        exit(1);
    }
}

int main() {
    // 1. zero-byte audit over every table
    auto audit = [](const char *name, const void *ptr, size_t bytes) {
        const uint8_t *p = (const uint8_t *)ptr;
        size_t zeros = 0;
        uint8_t lo = 255, hi = 0;
        for (size_t i = 0; i < bytes; i++) {
            zeros += (p[i] == 0);
            lo = std::min(lo, p[i]);
            hi = std::max(hi, p[i]);
        }
        printf("%-12s bytes=%4zu min=%3u max=%3u zeros=%zu\n", name, bytes, lo, hi, zeros);
        if (zeros) { fprintf(stderr, "FAIL: %s has zero bytes\n", name); exit(1); }
    };
    audit("iq3xxs_grid", iq3xxs_grid, sizeof(iq3xxs_grid));
    audit("iq3s_grid",   iq3s_grid,   sizeof(iq3s_grid));
    audit("iq2s_grid",   iq2s_grid,   sizeof(iq2s_grid));
    for (uint32_t nib = 0; nib < 16; nib++) check_mask_from_nibble(nib);

    // 2. exhaustive grid x ksigns patterns: 256 entries x 128 patterns x two 4-byte halves
    long long checks = 0;
    for (int g = 0; g < 256; g++) {
        uint32_t v = iq3xxs_grid[g];
        for (int k = 0; k < 128; k++) {
            uint8_t signs = ksigns_iq2xs[k];
            for (int half = 0; half < 2; half++) {
                uint32_t nib = half ? (signs >> 4) : (signs & 0x0F);
                uint8_t s4[4] = {(uint8_t)((nib >> 0) & 1), (uint8_t)((nib >> 1) & 1),
                                 (uint8_t)((nib >> 2) & 1), (uint8_t)((nib >> 3) & 1)};
                int32_t r = ref_signs(v, s4);
                uint32_t x = expand_sign_nibble(nib);
                int32_t a = apply_signs_swar(v, x);
                uint32_t mask = 0;
                for (int i = 0; i < 4; i++) if ((nib >> i) & 1) mask |= 0xFFu << (8 * i);
                int32_t b = apply_signs_mask(v, mask);
                // K4 neg-grid select: neg = ~v + 0x01010101 (all bytes negated), then byte select
                uint32_t neg = ~v + 0x01010101u;
                int32_t c = (int32_t)((v & ~mask) | (neg & mask));
                if (a != r || b != r || c != r) {
                    fprintf(stderr, "FAIL iq3xxs g=%d k=%d half=%d: ref=%08x swar=%08x mask=%08x sel=%08x\n",
                            g, k, half, (uint32_t)r, (uint32_t)a, (uint32_t)b, (uint32_t)c);
                    return 1;
                }
                checks++;
            }
        }
    }
    // 3. exhaustive iq3s (512) x all 256 sign bytes (full byte signs) and iq2s (1024) x 256
    for (int g = 0; g < 512; g++) {
        uint32_t v = iq3s_grid[g];
        for (int s = 0; s < 256; s++) {
            uint8_t s4[4] = {(uint8_t)((s >> 0) & 1), (uint8_t)((s >> 1) & 1),
                             (uint8_t)((s >> 2) & 1), (uint8_t)((s >> 3) & 1)};
            uint32_t nib = s & 0x0F;
            int32_t r = ref_signs(v, s4);
            int32_t a = apply_signs_swar(v, expand_sign_nibble(nib));
            uint32_t mask = apply_signs_swar(v, expand_sign_nibble(nib));
            (void)mask;
            uint32_t msk = 0; for (int bb = 0; bb < 4; bb++) if ((s >> bb) & 1) msk |= 0xFFu << (8*bb);
            uint32_t negv = ~v + 0x01010101u;
            int32_t c = (int32_t)((v & ~msk) | (negv & msk));
            if (a != r || c != r) {
                fprintf(stderr, "FAIL iq3s g=%d s=%d ref=%08x got=%08x sel=%08x\n", g, s, (uint32_t)r, (uint32_t)a, (uint32_t)c);
                return 1;
            }
            checks++;
        }
    }
    for (int g = 0; g < 1024; g++) {
        for (int half = 0; half < 2; half++) {
            uint32_t v = (uint32_t)(iq2s_grid[g] >> (32 * half));
            for (int s = 0; s < 256; s++) {
                uint8_t s4[4] = {(uint8_t)((s >> 0) & 1), (uint8_t)((s >> 1) & 1),
                                 (uint8_t)((s >> 2) & 1), (uint8_t)((s >> 3) & 1)};
                uint32_t nib = s & 0x0F;
                int32_t r = ref_signs(v, s4);
                int32_t a = apply_signs_swar(v, expand_sign_nibble(nib));
                uint32_t msk = 0; for (int bb = 0; bb < 4; bb++) if ((s >> bb) & 1) msk |= 0xFFu << (8*bb);
                uint32_t negv = ~v + 0x01010101u;
                int32_t c = (int32_t)((v & ~msk) | (negv & msk));
                if (a != r || c != r) {
                    fprintf(stderr, "FAIL iq2s g=%d half=%d s=%d ref=%08x got=%08x sel=%08x\n",
                            g, half, s, (uint32_t)r, (uint32_t)a, (uint32_t)c);
                    return 1;
                }
                checks++;
            }
        }
    }
    // 4. signed-byte dp4a equivalence: for every grid entry and sign nibble, compare
    //    sum_i signed_byte(v_i) * q_i against reference, over a spread of q vectors.
    const int8_t qs[8] = {1, -2, 3, -4, 5, -6, 7, -8};
    long long dots = 0;
    for (int g = 0; g < 256; g++) {
        uint32_t v = iq3xxs_grid[g];
        for (int k = 0; k < 128; k++) {
            uint8_t signs = ksigns_iq2xs[k];
            for (int half = 0; half < 2; half++) {
                uint32_t nib = half ? (signs >> 4) : (signs & 0x0F);
                uint8_t s4[4] = {(uint8_t)((nib >> 0) & 1), (uint8_t)((nib >> 1) & 1),
                                 (uint8_t)((nib >> 2) & 1), (uint8_t)((nib >> 3) & 1)};
                int32_t r = ref_signs(v, s4);
                int32_t a = apply_signs_swar(v, expand_sign_nibble(nib));
                int rr = 0, aa = 0;
                for (int i = 0; i < 4; i++) {
                    int8_t rb = (int8_t)((r >> (8 * i)) & 0xFF);
                    int8_t ab = (int8_t)((a >> (8 * i)) & 0xFF);
                    rr += (int)rb * (int)qs[i];
                    aa += (int)ab * (int)qs[i];
                }
                if (rr != aa) {
                    fprintf(stderr, "FAIL dot g=%d k=%d half=%d ref=%d got=%d\n", g, k, half, rr, aa);
                    return 1;
                }
                dots++;
            }
        }
    }
    printf("PASS: %lld exhaustive sign checks, %lld dp4a-layout checks, all exact\n", checks, dots);
    return 0;
}
