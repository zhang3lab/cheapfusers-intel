# cinfba scheme-B host layout

`cinfba_schemeB.hpp` is the host-side 12-bit scheme-B record pack/decode helper
used by `rt/src/weights.cpp` (synthetic streams) and `rt/src/real.cpp` (real
checkpoint encoding). The device-side decoder lives in oneDNN's gemmstone
(`src/gpu/intel/gemmstone/generator/pieces/cinfba.cxx`); this header defines the
stream layout that the host encoder and the GEMM kernel must agree on.

The include path expected by the runtime is `cinfba/cinfba_schemeB.hpp`; the
runtime Makefile adds `-I../third_party`. The header is vendored here so the
release does not depend on the original `lossless_gemm_a750` probe directory.
