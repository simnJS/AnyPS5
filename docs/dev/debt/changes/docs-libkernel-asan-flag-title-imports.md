# libkernel

## change [sceKernelIsAddressSanitizerEnabled]

- [sceKernelIsAddressSanitizerEnabled](../../../core/libs/prx/libkernel/System/src/Sanitizer.cpp) - returns 0 for every call. The host always reports disabled because guest sanitizer activation is not modeled; what the native query reads is not measured. Six titles import it (NID `jh+8XiK4LeE`, one reference each), and the console exports that NID from `libkernel`, `libkernel_sys` and `libkernel_web`. 0 is a retail title's answer, as [shadPS4](https://github.com/shadps4-emu/shadPS4/blob/e771049b94e75517dbb8504ed159b0dce81f33b6/src/core/libraries/kernel/memory.cpp#L516-L519) returns. Closes when: guest sanitizer activation is modelled
