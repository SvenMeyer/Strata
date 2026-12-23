// ncx_cpu_expert_iq_avx2_rows.inc - parameterized Q8_K integer row kernels for GGUF IQ1_M..Q8_0,
// included twice by ncx_cpu_expert_iq_avx2.cpp: once for plain AVX2 (NCX_IQ_VNNI=0, vpmaddubsw+vpmaddwd+vpaddd)
// and once under target("avxvnni") (NCX_IQ_VNNI=1, VEX vpdpwssd / vpdpbusd).
// Both produce bit-identical results; M=1 processes 2 rows in parallel sharing activation loads & nz32 checks.
// Expects: NCX_IQ_VNNI (0 or 1), NCX_IQ_FN (target attribute or empty), h2f_avx2(), hsum8_ps(), IqDec32Avx2<>.

NCX_IQ_FN inline __m256i iq_dpwssd(__m256i acc, __m256i a, __m256i b) {
#if NCX_IQ_VNNI
    return _mm256_dpwssd_avx_epi32(acc, a, b);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
#endif
}

NCX_IQ_FN inline __m256i iq_dpbusd(__m256i acc, __m256i u, __m256i s) {
#if NCX_IQ_VNNI
    return _mm256_dpbusd_avx_epi32(acc, u, s);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1)));
#endif
}

// M=1 R-row parallel kernel for IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS (R=2 shares activation loads)
template <int CODE, int R>
NCX_IQ_FN inline void rows_iq_std_r(const uint8_t* base, int nsb, int r0, const Q8KBlk* qx, float* out) {
    using Dec = IqDec32Avx2<CODE>;
    const size_t rowb = static_cast<size_t>(nsb) * Dec::SBB;
    const uint8_t* rowp[R];
    __m256 accf[R];
    for (int r = 0; r < R; ++r) {
        rowp[r] = base + static_cast<size_t>(r0 + r) * rowb;
        accf[r] = _mm256_setzero_ps();
    }
    for (int s = 0; s < nsb; ++s) {
        const uint8_t nz = qx[s].nz32;
        if (!nz) continue;
        const uint8_t* sb[R];
        __m256i acci[R];
        for (int r = 0; r < R; ++r) {
            sb[r] = rowp[r] + static_cast<size_t>(s) * Dec::SBB;
            _mm_prefetch(reinterpret_cast<const char*>(sb[r] + 2048), _MM_HINT_T0);
            acci[r] = _mm256_setzero_si256();
        }
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t bit = static_cast<uint8_t>(1u << ib);
            if (!(nz & bit)) continue;
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[s].qs + ib * 32));
            for (int r = 0; r < R; ++r) {
                __m256i g, sgn, sc;
                Dec::decode(sb[r], ib, g, sgn, sc);
                const __m256i xs = _mm256_sign_epi8(xv, sgn);
                const __m256i p16 = _mm256_maddubs_epi16(g, xs);
                acci[r] = iq_dpwssd(acci[r], p16, sc);
            }
        }
        const float xd = qx[s].d * Dec::K;
        for (int r = 0; r < R; ++r) {
            const float dx = h2f_avx2(iq_u16(sb[r])) * xd;
            accf[r] = _mm256_fmadd_ps(_mm256_set1_ps(dx), _mm256_cvtepi32_ps(acci[r]), accf[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8_ps(accf[r]);
}

// Generic M-token row dot for IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS
template <int CODE, int M>
NCX_IQ_FN void rows_iq_std_m(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    if constexpr (M == 1) {
        int i = 0;
        for (; i + 2 <= nrows; i += 2) rows_iq_std_r<CODE, 2>(base, nsb, r0 + i, qx[0], outs[0] + i);
        if (i < nrows) rows_iq_std_r<CODE, 1>(base, nsb, r0 + i, qx[0], outs[0] + i);
        return;
    }
    using Dec = IqDec32Avx2<CODE>;
    const size_t rowb = static_cast<size_t>(nsb) * Dec::SBB;
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + static_cast<size_t>(r0 + i) * rowb;
        __m256 accf[M];
        for (int m = 0; m < M; ++m) accf[m] = _mm256_setzero_ps();
        for (int s = 0; s < nsb; ++s) {
            uint8_t any_nz = 0;
            for (int m = 0; m < M; ++m) any_nz |= qx[m][s].nz32;
            if (!any_nz) continue;
            const uint8_t* sb = rowp + static_cast<size_t>(s) * Dec::SBB;
            _mm_prefetch(reinterpret_cast<const char*>(sb + 2048), _MM_HINT_T0);
            __m256i acci[M];
            for (int m = 0; m < M; ++m) acci[m] = _mm256_setzero_si256();
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t bit = static_cast<uint8_t>(1u << ib);
                if (!(any_nz & bit)) continue;
                __m256i g, sgn, sc;
                Dec::decode(sb, ib, g, sgn, sc);
                for (int m = 0; m < M; ++m) {
                    if (!(qx[m][s].nz32 & bit)) continue;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[m][s].qs + ib * 32));
                    const __m256i xs = _mm256_sign_epi8(xv, sgn);
                    const __m256i p16 = _mm256_maddubs_epi16(g, xs);
                    acci[m] = iq_dpwssd(acci[m], p16, sc);
                }
            }
            const float dx = h2f_avx2(iq_u16(sb)) * Dec::K;
            for (int m = 0; m < M; ++m) {
                if (!qx[m][s].nz32) continue;
                accf[m] = _mm256_fmadd_ps(_mm256_set1_ps(dx * qx[m][s].d), _mm256_cvtepi32_ps(acci[m]), accf[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = hsum8_ps(accf[m]);
    }
}

// IQ1_M M=1 R-row parallel kernel
template <int R>
NCX_IQ_FN inline void rows_iq1m_r(const uint8_t* base, int nsb, int r0, const Q8KBlk* qx, float* out) {
    const size_t rowb = static_cast<size_t>(nsb) * 56u;
    const __m256i one8 = _mm256_set1_epi8(1);
    const uint8_t* rowp[R];
    __m256 accf[R];
    for (int r = 0; r < R; ++r) {
        rowp[r] = base + static_cast<size_t>(r0 + r) * rowb;
        accf[r] = _mm256_setzero_ps();
    }
    for (int s = 0; s < nsb; ++s) {
        const uint8_t nz = qx[s].nz32;
        if (!nz) continue;
        const uint8_t* sb[R];
        uint16_t scw[R][4];
        float dx[R];
        __m256i acci[R];
        int32_t bias[R];
        for (int r = 0; r < R; ++r) {
            sb[r] = rowp[r] + static_cast<size_t>(s) * 56u;
            _mm_prefetch(reinterpret_cast<const char*>(sb[r] + 2048), _MM_HINT_T0);
            scw[r][0] = iq_u16(sb[r] + 48);
            scw[r][1] = iq_u16(sb[r] + 50);
            scw[r][2] = iq_u16(sb[r] + 52);
            scw[r][3] = iq_u16(sb[r] + 54);
            const uint16_t db = static_cast<uint16_t>((scw[r][0] >> 12) | ((scw[r][1] >> 8) & 0x00F0u) |
                                                      ((scw[r][2] >> 4) & 0x0F00u) | (scw[r][3] & 0xF000u));
            dx[r] = h2f_avx2(db) * 0.125f;
            acci[r] = _mm256_setzero_si256();
            bias[r] = 0;
        }
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t bit = static_cast<uint8_t>(1u << ib);
            if (!(nz & bit)) continue;
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[s].qs + ib * 32));
            const int16_t* bs = qx[s].bsums8 + ib * 4;
            const int sh = 6 * (ib & 1);
            for (int r = 0; r < R; ++r) {
                const uint8_t* qs = sb[r];
                const uint8_t* qh = sb[r] + 32;
                const uint16_t sw = scw[r][ib >> 1];
                const int s0 = 2 * static_cast<int>((sw >> sh) & 7u) + 1;
                const int s1 = 2 * static_cast<int>((sw >> (sh + 3)) & 7u) + 1;
                const uint8_t h0 = qh[ib * 2 + 0], h1 = qh[ib * 2 + 1];
                const uint32_t i0 = static_cast<uint32_t>(qs[ib * 4 + 0]) | ((static_cast<uint32_t>(h0) << 8) & 0x700u);
                const uint32_t i1 = static_cast<uint32_t>(qs[ib * 4 + 1]) | ((static_cast<uint32_t>(h0) << 4) & 0x700u);
                const uint32_t i2 = static_cast<uint32_t>(qs[ib * 4 + 2]) | ((static_cast<uint32_t>(h1) << 8) & 0x700u);
                const uint32_t i3 = static_cast<uint32_t>(qs[ib * 4 + 3]) | ((static_cast<uint32_t>(h1) << 4) & 0x700u);
                const __m256i gv = _mm256_add_epi8(
                    _mm256_set_epi64x(static_cast<long long>(iqtab::iq1s_grid[i3]),
                                      static_cast<long long>(iqtab::iq1s_grid[i2]),
                                      static_cast<long long>(iqtab::iq1s_grid[i1]),
                                      static_cast<long long>(iqtab::iq1s_grid[i0])),
                    one8);
                const __m256i sc = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16(static_cast<short>(s0 * 8))),
                                                           _mm_set1_epi16(static_cast<short>(s1 * 8)), 1);
                const __m256i p16 = _mm256_maddubs_epi16(gv, xv);
                acci[r] = iq_dpwssd(acci[r], p16, sc);
                const int c0 = s0 * ((h0 & 0x08u) ? 9 : 7);
                const int c1 = s0 * ((h0 & 0x80u) ? 9 : 7);
                const int c2 = s1 * ((h1 & 0x08u) ? 9 : 7);
                const int c3 = s1 * ((h1 & 0x80u) ? 9 : 7);
                bias[r] += c0 * bs[0] + c1 * bs[1] + c2 * bs[2] + c3 * bs[3];
            }
        }
        for (int r = 0; r < R; ++r) {
            const float scf = dx[r] * qx[s].d;
            accf[r] = _mm256_fmadd_ps(_mm256_set1_ps(scf), _mm256_cvtepi32_ps(acci[r]), accf[r]);
            accf[r] = _mm256_sub_ps(accf[r], _mm256_setr_ps(scf * static_cast<float>(bias[r]), 0, 0, 0, 0, 0, 0, 0));
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8_ps(accf[r]);
}

// IQ1_M multi-RHS
template <int M>
NCX_IQ_FN void rows_iq1m_m(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    if constexpr (M == 1) {
        int i = 0;
        for (; i + 2 <= nrows; i += 2) rows_iq1m_r<2>(base, nsb, r0 + i, qx[0], outs[0] + i);
        if (i < nrows) rows_iq1m_r<1>(base, nsb, r0 + i, qx[0], outs[0] + i);
        return;
    }
    const size_t rowb = static_cast<size_t>(nsb) * 56u;
    const __m256i one8 = _mm256_set1_epi8(1);
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + static_cast<size_t>(r0 + i) * rowb;
        __m256 accf[M];
        for (int m = 0; m < M; ++m) accf[m] = _mm256_setzero_ps();
        for (int s = 0; s < nsb; ++s) {
            uint8_t any_nz = 0;
            for (int m = 0; m < M; ++m) any_nz |= qx[m][s].nz32;
            if (!any_nz) continue;
            const uint8_t* sb = rowp + static_cast<size_t>(s) * 56u;
            _mm_prefetch(reinterpret_cast<const char*>(sb + 2048), _MM_HINT_T0);
            const uint8_t* qs = sb;
            const uint8_t* qh = sb + 32;
            const uint16_t scw[4] = {iq_u16(sb + 48), iq_u16(sb + 50), iq_u16(sb + 52), iq_u16(sb + 54)};
            const uint16_t db = static_cast<uint16_t>((scw[0] >> 12) | ((scw[1] >> 8) & 0x00F0u) |
                                                      ((scw[2] >> 4) & 0x0F00u) | (scw[3] & 0xF000u));
            const float dx = h2f_avx2(db) * 0.125f;
            __m256i acci[M];
            int32_t bias[M];
            for (int m = 0; m < M; ++m) { acci[m] = _mm256_setzero_si256(); bias[m] = 0; }
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t bit = static_cast<uint8_t>(1u << ib);
                if (!(any_nz & bit)) continue;
                const uint16_t sw = scw[ib >> 1];
                const int sh = 6 * (ib & 1);
                const int s0 = 2 * static_cast<int>((sw >> sh) & 7u) + 1;
                const int s1 = 2 * static_cast<int>((sw >> (sh + 3)) & 7u) + 1;
                const uint8_t h0 = qh[ib * 2 + 0], h1 = qh[ib * 2 + 1];
                const uint32_t i0 = static_cast<uint32_t>(qs[ib * 4 + 0]) | ((static_cast<uint32_t>(h0) << 8) & 0x700u);
                const uint32_t i1 = static_cast<uint32_t>(qs[ib * 4 + 1]) | ((static_cast<uint32_t>(h0) << 4) & 0x700u);
                const uint32_t i2 = static_cast<uint32_t>(qs[ib * 4 + 2]) | ((static_cast<uint32_t>(h1) << 8) & 0x700u);
                const uint32_t i3 = static_cast<uint32_t>(qs[ib * 4 + 3]) | ((static_cast<uint32_t>(h1) << 4) & 0x700u);
                const __m256i gv = _mm256_add_epi8(
                    _mm256_set_epi64x(static_cast<long long>(iqtab::iq1s_grid[i3]),
                                      static_cast<long long>(iqtab::iq1s_grid[i2]),
                                      static_cast<long long>(iqtab::iq1s_grid[i1]),
                                      static_cast<long long>(iqtab::iq1s_grid[i0])),
                    one8);
                const __m256i sc = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16(static_cast<short>(s0 * 8))),
                                                           _mm_set1_epi16(static_cast<short>(s1 * 8)), 1);
                const int c0 = s0 * ((h0 & 0x08u) ? 9 : 7);
                const int c1 = s0 * ((h0 & 0x80u) ? 9 : 7);
                const int c2 = s1 * ((h1 & 0x08u) ? 9 : 7);
                const int c3 = s1 * ((h1 & 0x80u) ? 9 : 7);
                for (int m = 0; m < M; ++m) {
                    if (!(qx[m][s].nz32 & bit)) continue;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[m][s].qs + ib * 32));
                    const __m256i p16 = _mm256_maddubs_epi16(gv, xv);
                    acci[m] = iq_dpwssd(acci[m], p16, sc);
                    const int16_t* bs = qx[m][s].bsums8 + ib * 4;
                    bias[m] += c0 * bs[0] + c1 * bs[1] + c2 * bs[2] + c3 * bs[3];
                }
            }
            for (int m = 0; m < M; ++m) {
                if (!qx[m][s].nz32) continue;
                const float scf = dx * qx[m][s].d;
                accf[m] = _mm256_fmadd_ps(_mm256_set1_ps(scf), _mm256_cvtepi32_ps(acci[m]), accf[m]);
                accf[m] = _mm256_sub_ps(accf[m], _mm256_setr_ps(scf * static_cast<float>(bias[m]), 0, 0, 0, 0, 0, 0, 0));
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = hsum8_ps(accf[m]);
    }
}

// Q4_K M=1 R-row parallel kernel
template <int R>
NCX_IQ_FN inline void rows_q4k_r(const uint8_t* base, int nsb, int r0, const Q8KBlk* qx, float* out) {
    const size_t rowb = static_cast<size_t>(nsb) * 144u;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const uint8_t* rowp[R];
    __m256 accf[R];
    for (int r = 0; r < R; ++r) {
        rowp[r] = base + static_cast<size_t>(r0 + r) * rowb;
        accf[r] = _mm256_setzero_ps();
    }
    for (int s = 0; s < nsb; ++s) {
        const uint8_t nz = qx[s].nz32;
        if (!nz) continue;
        const uint8_t* sb[R];
        __m256i acci[R];
        int32_t msum[R];
        for (int r = 0; r < R; ++r) {
            sb[r] = rowp[r] + static_cast<size_t>(s) * 144u;
            acci[r] = _mm256_setzero_si256();
            msum[r] = 0;
        }
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t bit = static_cast<uint8_t>(1u << ib);
            if (!(nz & bit)) continue;
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[s].qs + ib * 32));
            const int16_t* bs = qx[s].bsums8 + ib * 4;
            const int32_t bsum = bs[0] + bs[1] + bs[2] + bs[3];
            for (int r = 0; r < R; ++r) {
                const uint8_t* sc12 = sb[r] + 4;
                uint8_t scv = 0, mnv = 0;
                if (ib < 4) { scv = sc12[ib] & 63u; mnv = sc12[ib + 4] & 63u; }
                else { scv = (sc12[ib + 4] & 0x0Fu) | ((sc12[ib - 4] >> 6) << 4); mnv = (sc12[ib + 4] >> 4) | ((sc12[ib] >> 6) << 4); }
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb[r] + 16 + ((ib >> 1) << 5)));
                const __m256i q4 = (ib & 1) ? _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f) : _mm256_and_si256(raw, m0f);
                const __m256i sc = _mm256_set1_epi16(static_cast<short>(scv));
                acci[r] = iq_dpwssd(acci[r], _mm256_maddubs_epi16(q4, xv), sc);
                msum[r] += static_cast<int32_t>(mnv) * bsum;
            }
        }
        for (int r = 0; r < R; ++r) {
            const float d = h2f_avx2(iq_u16(sb[r]));
            const float dmin = h2f_avx2(iq_u16(sb[r] + 2));
            accf[r] = _mm256_fmadd_ps(_mm256_set1_ps(d * qx[s].d), _mm256_cvtepi32_ps(acci[r]), accf[r]);
            accf[r] = _mm256_sub_ps(accf[r], _mm256_setr_ps(dmin * qx[s].d * static_cast<float>(msum[r]), 0, 0, 0, 0, 0, 0, 0));
        }
    }
    for (int r = 0; r < R; ++r) out[r] = hsum8_ps(accf[r]);
}

// Q4_K multi-RHS
template <int M>
NCX_IQ_FN void rows_q4k_m(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    if constexpr (M == 1) {
        int i = 0;
        for (; i + 2 <= nrows; i += 2) rows_q4k_r<2>(base, nsb, r0 + i, qx[0], outs[0] + i);
        if (i < nrows) rows_q4k_r<1>(base, nsb, r0 + i, qx[0], outs[0] + i);
        return;
    }
    const size_t rowb = static_cast<size_t>(nsb) * 144u;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + static_cast<size_t>(r0 + i) * rowb;
        __m256 accf[M];
        for (int m = 0; m < M; ++m) accf[m] = _mm256_setzero_ps();
        for (int s = 0; s < nsb; ++s) {
            uint8_t any_nz = 0;
            for (int m = 0; m < M; ++m) any_nz |= qx[m][s].nz32;
            if (!any_nz) continue;
            const uint8_t* sb = rowp + static_cast<size_t>(s) * 144u;
            const float d = h2f_avx2(iq_u16(sb));
            const float dmin = h2f_avx2(iq_u16(sb + 2));
            const uint8_t* sc12 = sb + 4;
            __m256i acci[M];
            int32_t msum[M];
            for (int m = 0; m < M; ++m) { acci[m] = _mm256_setzero_si256(); msum[m] = 0; }
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t bit = static_cast<uint8_t>(1u << ib);
                if (!(any_nz & bit)) continue;
                uint8_t scv = 0, mnv = 0;
                if (ib < 4) { scv = sc12[ib] & 63u; mnv = sc12[ib + 4] & 63u; }
                else { scv = (sc12[ib + 4] & 0x0Fu) | ((sc12[ib - 4] >> 6) << 4); mnv = (sc12[ib + 4] >> 4) | ((sc12[ib] >> 6) << 4); }
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb + 16 + ((ib >> 1) << 5)));
                const __m256i q4 = (ib & 1) ? _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f) : _mm256_and_si256(raw, m0f);
                const __m256i sc = _mm256_set1_epi16(static_cast<short>(scv));
                for (int m = 0; m < M; ++m) {
                    if (!(qx[m][s].nz32 & bit)) continue;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[m][s].qs + ib * 32));
                    acci[m] = iq_dpwssd(acci[m], _mm256_maddubs_epi16(q4, xv), sc);
                    const int16_t* bs = qx[m][s].bsums8 + ib * 4;
                    msum[m] += static_cast<int>(mnv) * (bs[0] + bs[1] + bs[2] + bs[3]);
                }
            }
            for (int m = 0; m < M; ++m) {
                if (!qx[m][s].nz32) continue;
                accf[m] = _mm256_fmadd_ps(_mm256_set1_ps(d * qx[m][s].d), _mm256_cvtepi32_ps(acci[m]), accf[m]);
                accf[m] = _mm256_sub_ps(accf[m], _mm256_setr_ps(dmin * qx[m][s].d * static_cast<float>(msum[m]), 0, 0, 0, 0, 0, 0, 0));
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = hsum8_ps(accf[m]);
    }
}

// Q8_0 multi-RHS (uses vpdpbusd under AVX-VNNI; 1-row for M=1 avoids YMM spill / stream split at 272 B/sb)
template <int M>
NCX_IQ_FN void rows_q80_m(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    const size_t rowb = static_cast<size_t>(nsb) * 272u;
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* rowp = base + static_cast<size_t>(r0 + i) * rowb;
        __m256 accf[M];
        for (int m = 0; m < M; ++m) accf[m] = _mm256_setzero_ps();
        for (int s = 0; s < nsb; ++s) {
            uint8_t any_nz = 0;
            for (int m = 0; m < M; ++m) any_nz |= qx[m][s].nz32;
            if (!any_nz) continue;
            const uint8_t* sb = rowp + static_cast<size_t>(s) * 272u;
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t bit = static_cast<uint8_t>(1u << ib);
                if (!(any_nz & bit)) continue;
                const uint8_t* blk = sb + ib * 34;
                const float dw = h2f_avx2(iq_u16(blk));
                const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2));
                const __m256i wa = _mm256_abs_epi8(wv);
                for (int m = 0; m < M; ++m) {
                    if (!(qx[m][s].nz32 & bit)) continue;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx[m][s].qs + ib * 32));
                    const __m256i xs = _mm256_sign_epi8(xv, wv);
                    const __m256i dp = iq_dpbusd(_mm256_setzero_si256(), wa, xs);
                    accf[m] = _mm256_fmadd_ps(_mm256_set1_ps(dw * qx[m][s].d), _mm256_cvtepi32_ps(dp), accf[m]);
                }
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = hsum8_ps(accf[m]);
    }
}

template <int M>
NCX_IQ_FN void dispatch_iq_m(int code, const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, float* const* outs) {
    switch (code) {
        case DC_IQ1_M:   rows_iq1m_m<M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ2_XXS: rows_iq_std_m<DC_IQ2_XXS, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ2_XS:  rows_iq_std_m<DC_IQ2_XS, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ2_S:   rows_iq_std_m<DC_IQ2_S, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ3_XXS: rows_iq_std_m<DC_IQ3_XXS, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ3_S:   rows_iq_std_m<DC_IQ3_S, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_IQ4_XS:  rows_iq_std_m<DC_IQ4_XS, M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_Q4_K:    rows_q4k_m<M>(base, nsb, r0, nrows, qx, outs); break;
        case DC_Q8_0:    rows_q80_m<M>(base, nsb, r0, nrows, qx, outs); break;
        default: break;
    }
}
