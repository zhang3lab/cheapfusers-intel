// cinfba_schemeB.hpp -- scheme-B record pack/decode shared by the probes.
//
// A record is 4 consecutive weight rows x 1 k-pair (12 B), matching one dpasw A
// lane (4 rows x 2 k = 16 B out).  Byte layout, identical to the one the
// gemmstone decode reads (probe/gemmstone/m1/stage/cinfba_new.cxx):
//
//   bytes 0..3  lo_x = [lo(r0,k0) lo(r1,k0) lo(r0,k1) lo(r1,k1)]
//   bytes 4..7  lo_y = [lo(r2,k0) lo(r3,k0) lo(r2,k1) lo(r3,k1)]
//   bytes 8..11 code
//
// code byte j: bit7 = sgn of hi0 slot j, bits2..0 = q of hi0 slot j,
//              bits6..4 = q of hi1 slot j, bit3 = sgn of hi1 slot (j+3)&3.
// hi0 slots = [hi(r1,k1) hi(r0,k0) hi(r1,k0) hi(r0,k1)]
// hi1 slots = [hi(r3,k1) hi(r2,k0) hi(r3,k0) hi(r2,k1)]
//
// Value v: (E>>1) = H + q, q in [0,7]; lo = (w & 0x7F) | ((w>>7 & 1) << 7);
// high byte = (sgn << 7) | (H + q).
//
// Stream layout: **SoA inside each 96 B group window** (v2, for SIMD8 decode).
// For every 16-row tile and every 16-k window, each 4-row group g occupies:
//
//   dwords  0..7  : lo_x of the 8 k-pair records
//   dwords  8..15 : lo_y of the 8 records
//   dwords 16..23 : code of the 8 records
//
// so the gemmstone decode can load one GRF per field and run its 11 ops on all
// 8 records at once.  The 96 B block position/stride is unchanged from the AoS
// version, so no kernel addressing changes -- only the host packer.
#pragma once

#include <cstdint>
#include <cstring>

namespace cinfbaB {

constexpr uint32_t kMask = 0xFF00FF00u;
constexpr uint32_t kQSignMask = 0x87878787u;
constexpr int kRowsPerRecord = 4;
constexpr int kRecordBytes = 12;
constexpr int kDwordsPerRecord = 3;

// Slot tables: which (row, kIndex) each hi plane byte carries.
static constexpr int hi0_row[4] = {1, 0, 1, 0};
static constexpr int hi0_k[4]   = {1, 0, 0, 1};
static constexpr int hi1_row[4] = {3, 2, 3, 2};
static constexpr int hi1_k[4]   = {1, 0, 0, 1};
// lo plane byte order (same as lo_x then lo_y).
static constexpr int lo_row[8] = {0, 1, 0, 1, 2, 3, 2, 3};
static constexpr int lo_k[8]   = {0, 0, 1, 1, 0, 0, 1, 1};

inline uint32_t bitselect(uint32_t a, uint32_t b, uint32_t m) { return (a & m) | (b & ~m); }

// Pack 4 rows x 2 k values (bf16 bits) into a record.  H is per row; q must
// land in [0,7] (returns false if the value needs an escape).
inline bool packRecord(const uint16_t w[kRowsPerRecord][2], const int H[kRowsPerRecord], uint8_t out[kRecordBytes])
{
    int q[kRowsPerRecord][2], s[kRowsPerRecord][2];
    for (int row = 0; row < kRowsPerRecord; ++row)
        for (int j = 0; j < 2; ++j) {
            int E = (w[row][j] >> 7) & 0xFF;
            s[row][j] = w[row][j] >> 15;
            q[row][j] = (E >> 1) - H[row];
            if (q[row][j] < 0 || q[row][j] > 7) return false;
        }
    for (int i = 0; i < 8; ++i) {
        int row = lo_row[i], kk = lo_k[i];
        out[i] = uint8_t((w[row][kk] & 0x7F) | (((w[row][kk] >> 7) & 1) << 7));
    }
    for (int j = 0; j < 4; ++j) {
        int v0r = hi0_row[j], v0k = hi0_k[j];
        int v1r = hi1_row[j], v1k = hi1_k[j];
        int wob = (j + 3) & 3;
        int w1r = hi1_row[wob], w1k = hi1_k[wob];
        out[8 + j] = uint8_t((s[v0r][v0k] << 7) | (q[v0r][v0k] & 7)
                           | ((q[v1r][v1k] & 7) << 4) | (s[w1r][w1k] << 3));
    }
    return true;
}

// Reference decode of one record (the 11-op sequence in byte semantics).
inline void decodeRecord(const uint8_t in[kRecordBytes], const int H[kRowsPerRecord], uint32_t out[4])
{
    uint32_t lox, loy, code;
    std::memcpy(&lox, in + 0, 4);
    std::memcpy(&loy, in + 4, 4);
    std::memcpy(&code, in + 8, 4);
    uint32_t hrepA = uint32_t(H[1]) | (uint32_t(H[0]) << 8) | (uint32_t(H[1]) << 16) | (uint32_t(H[0]) << 24);
    uint32_t hrepB = uint32_t(H[3]) | (uint32_t(H[2]) << 8) | (uint32_t(H[3]) << 16) | (uint32_t(H[2]) << 24);
    uint32_t rot = (code >> 4) | (code << 28);
    uint32_t hi0 = (code & kQSignMask) + hrepA;
    uint32_t hi1 = (rot & kQSignMask) + hrepB;
    auto il = [](uint32_t lp, uint32_t hp, uint32_t &o0, uint32_t &o1) {
        o0 = bitselect(lp, hp, kMask);
        uint32_t t = bitselect(hp, lp, kMask);
        o1 = (t >> 8) | (t << 24);
    };
    il(hi0, lox, out[0], out[1]);
    il(hi1, loy, out[2], out[3]);
}

// The stream is tile-major (see docs section 19.5): for every 16-row tile and
// every 16-k window, [group0 96 B][group1][group2][group3] = 384 B, and each
// 96 B group is field-major (SoA): [lo_x x8][lo_y x8][code x8].
constexpr int kRowsPerTile = 16;
constexpr int kKPerWindow = 16;
constexpr int kBytesPerWindow = 384;
constexpr int kBytesPerGroup = 96;
constexpr int kFieldDwords = 8;     // 8 k-pair records per 16-k window
constexpr int kFieldBytes = 32;

// Byte offset of one dword field of the record covering rows [n0,n0+4) and
// k-pair [k0,k0+2).  field: 0 = lo_x, 1 = lo_y, 2 = code.
inline size_t recordFieldOffset(int n0, int k0, int K, int field)
{
    int tile   = n0 / kRowsPerTile;
    int group  = (n0 % kRowsPerTile) / kRowsPerRecord;
    int window = k0 / kKPerWindow;
    int pair   = (k0 % kKPerWindow) / 2;
    size_t tileBytes = size_t(K) * 24;      // (K/16) windows * 384 B
    return size_t(tile) * tileBytes + size_t(window) * kBytesPerWindow
         + size_t(group) * kBytesPerGroup + size_t(field) * kFieldBytes
         + size_t(pair) * 4;
}

// Scatter one 12 B record into the SoA window.
inline void storeRecordSoA(uint8_t *stream, int n0, int k0, int K, const uint8_t rec[kRecordBytes])
{
    std::memcpy(stream + recordFieldOffset(n0, k0, K, 0), rec + 0, 4);
    std::memcpy(stream + recordFieldOffset(n0, k0, K, 1), rec + 4, 4);
    std::memcpy(stream + recordFieldOffset(n0, k0, K, 2), rec + 8, 4);
}

// Offset of the record start in the old (AoS) layout.  Kept for the probes /
// cross-checks that still describe the logical 12 B record.
inline size_t recordOffset(int n0, int k0, int K)
{
    int tile   = n0 / kRowsPerTile;
    int group  = (n0 % kRowsPerTile) / kRowsPerRecord;
    int window = k0 / kKPerWindow;
    int pair   = (k0 % kKPerWindow) / 2;
    size_t tileBytes = size_t(K) * 24;      // (K/16) windows * 384 B
    return size_t(tile) * tileBytes + size_t(window) * kBytesPerWindow
         + size_t(group) * kBytesPerGroup + size_t(pair) * kRecordBytes;
}

} // namespace cinfbaB
