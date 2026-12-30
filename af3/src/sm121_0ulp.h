// sm121_0ulp.h - Compile-time opt-in switch unlocking strict 0-ULP ("Same bytes")
// sm_120 (<114 SM) Blackwell kernels on DGX Spark GB10 (sm_121a, 48 SMs).
// Default 0: 0-token / 0-byte SASS diff across all architectures.
// --define=LF_SM121_0ULP_UNLOCK=1: enables verified 0-ULP sm_121a paths (0-byte change on sm_120a).
#pragma once
#ifndef LF_SM121_0ULP_UNLOCK
#define LF_SM121_0ULP_UNLOCK 0
#endif
