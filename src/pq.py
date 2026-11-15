from __future__ import annotations

import numpy as np


def pad_to_m(x: np.ndarray, m: int) -> tuple[np.ndarray, int]:
    d = x.shape[1]
    dsub = int(np.ceil(d / m))
    d_pad = dsub * m
    if d_pad == d:
        return x.astype(np.float32, copy=False), d_pad
    pad = np.zeros((x.shape[0], d_pad - d), dtype=np.float32)
    return np.hstack([x.astype(np.float32, copy=False), pad]), d_pad


def packed_code_size(m: int, bits: int) -> int:
    """Return the number of bytes used by one packed PQ code."""
    if bits <= 0 or bits > 8:
        raise ValueError(f"PQ bits must be in [1, 8], got {bits}")
    return int((int(m) * int(bits) + 7) // 8)


def unpack_pq_codes(codes: np.ndarray, *, m: int, bits: int) -> np.ndarray:
    """Unpack FAISS LSB-packed PQ codes to ``(n, m)`` uint8 values."""
    if bits == 8 and codes.shape[1] == m:
        return np.ascontiguousarray(codes, dtype=np.uint8)
    packed = np.ascontiguousarray(codes, dtype=np.uint8)
    if packed.ndim != 2 or packed.shape[1] < packed_code_size(m, bits):
        raise ValueError("packed PQ code matrix has incompatible shape")
    n = packed.shape[0]
    mask = (1 << bits) - 1
    out = np.empty((n, m), dtype=np.uint8)
    for i in range(m):
        bit_off = i * bits
        byte_idx = bit_off // 8
        shift = bit_off % 8
        value = packed[:, byte_idx].astype(np.uint32) >> shift
        spill = shift + bits - 8
        if spill > 0:
            value |= packed[:, byte_idx + 1].astype(np.uint32) << (bits - spill)
        out[:, i] = value & mask
    return out


# ---------------------------------------------------------------------------
# FAISS-backed PQ engine (C++ inner loops, optional OPQ rotation)
# ---------------------------------------------------------------------------

class FaissPQEngine:
    """Wraps faiss.ProductQuantizer (+ optional OPQMatrix) for fast PQ ops.

    This replaces the pure-Python train/encode/distance functions with
    FAISS SIMD-accelerated C++ equivalents.
    """

    def __init__(self, d_pad: int, m: int, bits: int, *, opq: bool = False):
        import faiss
        self.d_pad = d_pad
        self.m = m
        self.bits = bits
        self.dsub = d_pad // m
        self.ksub = 1 << bits
        self.opq = opq
        self._pq: faiss.ProductQuantizer | None = None
        self._opq_matrix: np.ndarray | None = None  # (d_pad, d_pad) rotation

    # -- training -------------------------------------------------------------

    def train(self, residuals: np.ndarray, seed: int = 0) -> None:
        """Train PQ codebooks (and optionally OPQ rotation) on residual vectors."""
        import faiss
        x = self._ensure_padded(residuals)
        if self.opq:
            opq_mat = faiss.OPQMatrix(self.d_pad, self.m)
            opq_mat.niter = 10
            pq = faiss.ProductQuantizer(self.d_pad, self.m, self.bits)
            # OPQMatrix.train trains both the rotation and the PQ
            opq_mat.pq = pq
            opq_mat.train(x)
            self._pq = faiss.ProductQuantizer(self.d_pad, self.m, self.bits)
            # Copy trained PQ from OPQ
            self._pq = opq_mat.pq
            # Extract rotation matrix
            self._opq_matrix = faiss.vector_to_array(opq_mat.A).reshape(self.d_pad, self.d_pad).copy()
        else:
            pq = faiss.ProductQuantizer(self.d_pad, self.m, self.bits)
            pq.train(x)
            self._pq = pq
            self._opq_matrix = None

    def encode(self, residuals: np.ndarray) -> np.ndarray:
        """Encode residuals to serving PQ codes.

        For 8-bit PQ this returns the conventional ``(n, m)`` uint8 code
        matrix.  For sub-byte PQ, FAISS already emits packed byte streams; keep
        that packed representation so b4/b6 variants have real storage wins
        instead of unpacking back to one byte per subquantizer.
        """
        x = self._ensure_padded(residuals)
        if self._opq_matrix is not None:
            x = x @ self._opq_matrix.T
        packed = self._pq.compute_codes(np.ascontiguousarray(x, dtype=np.float32))
        n = x.shape[0]
        if self.bits == 8:
            return packed.reshape(n, self.m)
        code_bytes = packed_code_size(self.m, self.bits)
        return np.ascontiguousarray(packed.reshape(n, code_bytes), dtype=np.uint8)

    def encode_unpacked(self, residuals: np.ndarray) -> np.ndarray:
        """Encode residuals and return an explicit ``(n, m)`` code matrix."""
        codes = self.encode(residuals)
        if self.bits == 8:
            return codes
        return unpack_pq_codes(codes, m=self.m, bits=self.bits)

    def decode_serving_codes(self, codes: np.ndarray) -> np.ndarray:
        """Decode packed or unpacked serving codes through FAISS."""
        packed = codes
        if self.bits == 8:
            packed = np.ascontiguousarray(codes.reshape(codes.shape[0], self.m), dtype=np.uint8)
        else:
            packed = np.ascontiguousarray(codes.reshape(codes.shape[0], packed_code_size(self.m, self.bits)), dtype=np.uint8)
        return self._pq.decode(packed)

    # -- distance computation -------------------------------------------------

    def compute_distance_table(self, residual_q: np.ndarray) -> np.ndarray:
        """Compute ADC distance table for a single query residual.

        Returns (m, ksub) float32 array, same layout as the old adc_table().
        """
        import faiss
        q = self._ensure_padded_single(residual_q)
        if self._opq_matrix is not None:
            q = q @ self._opq_matrix.T
        # faiss SDT needs an output buffer: (m * ksub,) float32
        dis_table = np.empty(self.m * self.ksub, dtype=np.float32)
        self._pq.compute_distance_table(
            faiss.swig_ptr(np.ascontiguousarray(q, dtype=np.float32)),
            faiss.swig_ptr(dis_table),
        )
        return dis_table.reshape(self.m, self.ksub)

    # -- codebook extraction (for backward compat with FitState) ---------------

    def get_codebooks(self) -> np.ndarray:
        """Extract codebooks as (m, ksub, dsub) float32 array."""
        import faiss
        centroids_flat = faiss.vector_to_array(self._pq.centroids)
        return centroids_flat.reshape(self.m, self.ksub, self.dsub).copy()

    def get_opq_matrix(self, *, copy: bool = True) -> np.ndarray | None:
        if self._opq_matrix is None:
            return None
        return self._opq_matrix.copy() if copy else self._opq_matrix

    # -- reconstruction from saved codebooks -----------------------------------

    @classmethod
    def from_codebooks(
        cls,
        codebooks: np.ndarray,
        bits: int = 8,
        opq_matrix: np.ndarray | None = None,
    ) -> FaissPQEngine:
        """Reconstruct engine from saved (m, ksub, dsub) codebooks."""
        import faiss
        m, ksub, dsub = codebooks.shape
        d_pad = m * dsub
        eng = cls(d_pad, m, bits, opq=opq_matrix is not None)
        pq = faiss.ProductQuantizer(d_pad, m, bits)
        faiss.copy_array_to_vector(
            codebooks.reshape(-1).astype(np.float32, copy=False), pq.centroids
        )
        pq.is_trained = True
        eng._pq = pq
        eng._opq_matrix = opq_matrix.copy() if opq_matrix is not None else None
        return eng

    # -- internals -------------------------------------------------------------

    def _ensure_padded(self, x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32, copy=False)
        if x.shape[1] == self.d_pad:
            return x
        if x.shape[1] > self.d_pad:
            return x[:, :self.d_pad]
        pad = np.zeros((x.shape[0], self.d_pad - x.shape[1]), dtype=np.float32)
        return np.hstack([x, pad])

    def _ensure_padded_single(self, v: np.ndarray) -> np.ndarray:
        v = v.ravel().astype(np.float32, copy=False)
        if v.shape[0] == self.d_pad:
            return v.reshape(1, -1)
        if v.shape[0] > self.d_pad:
            return v[:self.d_pad].reshape(1, -1)
        pad = np.zeros(self.d_pad - v.shape[0], dtype=np.float32)
        return np.concatenate([v, pad]).reshape(1, -1)
