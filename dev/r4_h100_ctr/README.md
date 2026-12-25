# H100 SXM (`sm_90a`, CUDA 13.0.88) Triangle Contraction Microbench Study (`2-WG ctr8pp` & `pers200`)

Standalone, self-contained CUDA `sm_90a` harnesses prepared in response to `WARP` (`sokrypton/colabfold-agents#5#issuecomment-8072976590`) on top of `opus-55-opt-h100` (`C277` `b1adb449`).

Hardware & toolchain for all included logs (`logs/`):
- **GPU:** NVIDIA H100 80GB HBM3 SXM (132 SMs, 700 W cap, 50 MB L2, driver `620.70.10`)
- **Compiler:** CUDA `13.0.88` (`nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a`)
- **Spills / warnings:** `0` warnings, `0 B` stack, `0` spill loads/stores across all candidate kernels (`cuobjdump --dump-sass` verified `0` WGMMA serialization on all candidates).

---

## 1. `kt_r2_c2_ctr8pp.cu` — `L=200` 8-bit `2-WG ctr8pp` (`130` regs) vs verbatim `C276` `tc8::contractK`

### Compile & run
```bash
nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a \
  dev/r4_h100_ctr/kt_r2_c2_ctr8pp.cu -lcuda -o /tmp/kt_r2_c2_ctr8pp
/tmp/kt_r2_c2_ctr8pp
```

### Exact layout, dimensions & verification (`logs/h100_ctr8pp.log`)
- **Baseline:** Verbatim `C276` (`1276a920`, unchanged in `C277` `b1adb449`) `tc8::contractK` (`NWG=4`, `512` thr, `NPMAX=288`, `BROWS=144`, `k3=0`, `108` regs, `231,552 B` SMEM, `L2_PROMOTION_NONE`), plus `diag_tc8_fenced` adding `wgmma.fence.sync.aligned` after `if (idx == 0) barWait(bFull + 1, 0)` (`tc8_90.cuh:185`) to decompose CUDA 13.0 `ptxas` `C7520` serialization.
- **Candidate (`ctr8pp_2wg`, `130` regs, `158,856 B` SMEM, `256` thr, `0` `setmaxnreg`):** Full `B` (`208 x 224 = 46,592 B`) + all 4 row-blocks of `A` (`57.3 KB`) + `2x C` (`53.2 KB`) resident simultaneously; dual-lead (`tid=0/128`) TMA loads; `7x QGMMA.64x208x32.F32.E4M3.E4M3` (`128B + 64B + 32B` K-tiling, `K=224`, `NB=208`) with a single `WARPGROUP.DEPBAR.LE gsb0, 0x0`; `13x stmatrix.m8n8.x4` + `4x UTMASTG.3D` (`3x64`-col `128B` + `1x16`-col `32B`).
- **Dimensions & scope:** Main `C=128`, `ne=200`, `ld=208` (`208 x 208` plane, `cs=43,264`), `e4m3` inputs `a, b` zero-padded in `[200..208)` on rows and columns; `bf16` output `p` with live-store clipping `pdr = 200`, `pdc = min(ld, ceil16(200)) = 208`. Standalone harness covers the main `128 x 200 x 200` (`ld=208`) contraction (not yet wired into `C277` auxiliary contractions).
- **Padding & parity verification:**
  - Live square: **`128 x 200 x 200 = 5,120,000` live BF16 outputs** — **`0` bit diffs** vs `stock_tc8` across all 10 variants (`vs_cpu rel_rms = 1.682954e-03`, `max_abs = 6.860018e-03`, identical to `stock_tc8`).
  - Padding check (output prefilled with `0xBEEF` sentinel before launch): **`padColNZ = 0`** (all `128 x 200 x 8` trailing padding columns `[200..208)` on live rows written as exact `0`), and **`oobRowClob = 0`** (all `128 x 8 x 208` OOB rows `[200..208)` untouched at `0xBEEF`).

### H100 SXM timings (`1,184` calls, CUDA Graph, median of 5 replays)
| Variant | L2-Warm 1-set (`22.15 MB`) | L2-Warm 2-set (`44.30 MB < 50 MB`) | HBM-Cold 8-set (`177.2 MB`) |
|---|---:|---:|---:|
| `stock_tc8` (verbatim `C276`) | `9.664 ms` (`8.16 us`) | `12.691 ms` (`10.72 us`) | `13.495 ms` (`11.40 us`) |
| `diag_tc8_fenced` (no `C7520`) | `9.330 ms` (`-0.333 ms`) | `12.319 ms` (`-0.372 ms`) | `13.177 ms` (`-0.318 ms`) |
| **`ctr8pp_2wg_o1_l2128`** (`130` regs) | **`8.052 ms` (`-1.612 ms`, `-16.7%`)** | **`10.539 ms` (`-2.152 ms`, `-17.0%`)** | **`11.646 ms` (`-1.849 ms`, `-13.7%`)** |
| `ctr8pp_2wg_o0_l2128` (`130` regs) | `8.035 ms` (`-1.629 ms`, `-16.9%`) | `10.776 ms` (`-1.915 ms`, `-15.1%`) | `11.865 ms` (`-1.630 ms`, `-12.1%`) |

---

## 2. `kt_r2_c5_ctr600.cu` — `L=400` 16-bit `pers200` vs pre-`C277` (`C276`) `ctr4s` (+ `L=600..1200` negative results)

### Compile & run
```bash
nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a --default-stream per-thread \
  dev/r4_h100_ctr/kt_r2_c5_ctr600.cu -lcuda -lcublasLt -o /tmp/kt_r2_c5_ctr600
/tmp/kt_r2_c5_ctr600
```

### Important baseline caveat vs `C277` (`b1adb449`)
- Our `k_ctr4s_ref` baseline in `kt_r2_c5_ctr600.cu:1041` is verbatim **`C276` (`1276a920`) `ctr4s`** — **before** `C277` (`b1adb449`, `af3/src/ctr400s.cuh:163-188`) added `LAST_KS=1` zero-padded K-tail trimming, XOR tile decode, and `mt == 3` idle-WG skipping!
- Therefore, most of `pers200`'s `-3.55 ms` win over `C276` `ctr4s` (`63.68 -> 60.13 ms`) comes from those exact three improvements; the remaining architectural difference vs `C277`'s updated `ctr400s.cuh` is **`BN=200` (`400 = 2 x 200`, `0%` col pad, bank-conflict-free `400 B` epilogue + `SW64`/`SW32` K-tail) vs `BN=208` (`400 = 2 x 208 - 16`)**.
- **Layout & verification at `L=400` (`logs/h100_pers200_ctr600.log`):** `C=128`, `m=400`, `ld=400`, `2`-slot cold buffers (`122.9 MB` HBM/call), `1,228` calls/fold (`R10`); **`0 / 20,480,000` bit diffs** (`max_abs = 0.000000`) vs `ctr4s_ref`.
  - `ctr4s_ref` (`C276` pre-`b1adb449`): `51.85 us/call` (`63.68 ms` for 1,228 calls, `316.0 TF/s`, `2.37 TB/s`)
  - `pers200_1p_o1` (`BM=128, BN=200`): `48.97 us/call` (`60.13 ms`, `-3.55 ms / -5.57%`, `334.6 TF/s`, `2.51 TB/s`)
  - `L=600/800/1000/1200` `16a2` & `L=600` `8a2`: all `0` bit diffs, all slower than `cuBLASLt` (see `logs/h100_pers200_ctr600.log`).
