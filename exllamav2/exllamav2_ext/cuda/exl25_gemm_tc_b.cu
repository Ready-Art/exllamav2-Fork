// EXL2.5 tensor-core instantiations: 5/6/8-bit.

#include "exl25_gemm_tc.cuh"

template <int bits, bool rw, bool mulr>
static fp_exl25_gemm_kernel pick_m_kn(int max_m, int kn, int* smem)
{
    #define EXL25_TC_PICK_M(M) \
        if (max_m <= M) { \
            if (kn == 128) { *smem = exl25_tc_smem_bytes<M, 128>(); return exl25_gemm_tc_kernel<bits, M, 128, rw, mulr>; } \
            if (kn == 256) { *smem = exl25_tc_smem_bytes<M, 256>(); return exl25_gemm_tc_kernel<bits, M, 256, rw, mulr>; } \
            return NULL; \
        }
    // m >= 16 routing only (measured: TC loses to hfma2 at m=4/8 on sm86)
    EXL25_TC_PICK_M(16)
    #undef EXL25_TC_PICK_M
    return NULL;
}

template <int bits>
static fp_exl25_gemm_kernel pick_rw(int max_m, int kn, bool rw, bool mulr, int* smem)
{
    if (!rw && !mulr) return pick_m_kn<bits, false, false>(max_m, kn, smem);
    if ( rw && !mulr) return pick_m_kn<bits, true,  false>(max_m, kn, smem);
    if (!rw &&  mulr) return pick_m_kn<bits, false, true >(max_m, kn, smem);
    return pick_m_kn<bits, true, true>(max_m, kn, smem);
}

fp_exl25_gemm_kernel pick_exl25_tc_kernel_b(int bits, int max_m, int kn, bool r_weights, bool mul_r_weights, int* smem)
{
    *smem = 0;
    if (bits == 5) return pick_rw<5>(max_m, kn, r_weights, mul_r_weights, smem);
    if (bits == 6) return pick_rw<6>(max_m, kn, r_weights, mul_r_weights, smem);
    if (bits == 8) return pick_rw<8>(max_m, kn, r_weights, mul_r_weights, smem);
    return NULL;
}
