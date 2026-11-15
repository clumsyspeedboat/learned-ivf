/**
 * @file format.hpp
 * @brief PQ storage format: the single source of truth for how packed
 *        product-quantization codes are laid out and decoded.
 *
 * Both the serving core (which reads codes) and the index-build core (which
 * writes them) depend only on this header, so the packed layout can never drift
 * between writer and reader. FAISS packs sub-byte codes LSB-first; these
 * routines follow that convention. Nothing here includes Python or NumPy
 * headers.
 */
#pragma once

#include <cstdint>

namespace lrivfpq::format {

/**
 * @brief Number of bytes needed to store @p m subquantizer codes at @p bits
 *        bits each.
 *
 * For 8-bit codes this is one byte per subquantizer; sub-byte codes are packed
 * contiguously and the total is rounded up to whole bytes.
 *
 * @param m    Number of subquantizer codes per row.
 * @param bits Bit width of each code (1-8).
 * @return Packed row width in bytes.
 */
inline std::int64_t packed_width(std::int64_t m, int bits) {
    return bits == 8 ? m : (m * static_cast<std::int64_t>(bits) + 7) / 8;
}

/**
 * @brief Whether @p bits is a supported PQ code width.
 * @param bits Candidate bit width.
 * @return @c true iff @p bits is in [1, 8].
 */
inline bool bits_valid(int bits) {
    return bits >= 1 && bits <= 8;
}

/**
 * @brief Whether a packed code matrix is wide enough for the requested layout.
 * @param code_width Number of columns (bytes) in the packed code matrix.
 * @param m          Logical number of subquantizer codes per row.
 * @param bits       Bit width of each code (1-8).
 * @return @c true iff @p code_width >= packed_width(@p m, @p bits).
 */
inline bool width_ok(std::int64_t code_width, std::int64_t m, int bits) {
    return code_width >= packed_width(m, bits);
}

/**
 * @brief Read a single subquantizer code from a packed row.
 *
 * Kept for per-element access on the standalone scoring path; prefer
 * @ref decode_row when decoding a whole row.
 *
 * @param data    Base pointer to the packed code buffer.
 * @param row     Row index.
 * @param subq    Subquantizer index within the row.
 * @param bits    Bit width of each code (1-8).
 * @param stride0 Row stride in elements (bytes, since codes are uint8).
 * @param stride1 Column stride in elements.
 * @return The decoded code value in [0, 2^bits).
 */
inline std::uint8_t read_code(
        const std::uint8_t* data,
        std::int64_t row,
        std::int64_t subq,
        int bits,
        std::int64_t stride0,
        std::int64_t stride1) {
    if (bits == 8) {
        return data[row * stride0 + subq * stride1];
    }
    const std::int64_t bit_off = subq * static_cast<std::int64_t>(bits);
    const std::int64_t byte_idx = bit_off / 8;
    const int shift = static_cast<int>(bit_off % 8);
    std::uint32_t value = static_cast<std::uint32_t>(data[row * stride0 + byte_idx * stride1]) >> shift;
    const int spill = shift + bits - 8;
    if (spill > 0) {
        value |= static_cast<std::uint32_t>(data[row * stride0 + (byte_idx + 1) * stride1]) << (bits - spill);
    }
    return static_cast<std::uint8_t>(value & ((1u << bits) - 1u));
}

/**
 * @brief Decode one packed PQ code row into an explicit per-subquantizer byte
 *        buffer.
 *
 * A single streaming pass avoids the per-element byte/shift arithmetic that
 * @ref read_code pays.
 *
 * @param data    Base pointer to the packed code buffer.
 * @param row     Row index to decode.
 * @param stride0 Row stride in elements.
 * @param stride1 Column stride in elements.
 * @param bits    Bit width of each code (1-8).
 * @param m       Number of subquantizer codes to decode.
 * @param[out] out Destination buffer; must hold at least @p m bytes.
 */
inline void decode_row(
        const std::uint8_t* data,
        std::int64_t row,
        std::int64_t stride0,
        std::int64_t stride1,
        int bits,
        std::int64_t m,
        std::uint8_t* out) {
    const std::uint8_t* base = data + row * stride0;
    if (bits == 8) {
        for (std::int64_t j = 0; j < m; ++j) {
            out[j] = base[j * stride1];
        }
        return;
    }
    std::uint32_t buf = 0;
    int nbits = 0;
    std::int64_t byte_idx = 0;
    const std::uint32_t mask = (1u << bits) - 1u;
    for (std::int64_t j = 0; j < m; ++j) {
        while (nbits < bits) {
            buf |= static_cast<std::uint32_t>(base[byte_idx * stride1]) << nbits;
            ++byte_idx;
            nbits += 8;
        }
        out[j] = static_cast<std::uint8_t>(buf & mask);
        buf >>= bits;
        nbits -= bits;
    }
}

}  // namespace lrivfpq::format
