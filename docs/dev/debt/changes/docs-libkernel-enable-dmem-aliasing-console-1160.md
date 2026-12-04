# libkernel

## change [sceKernelEnableDmemAliasing]

- [sceKernelEnableDmemAliasing](../../../core/libs/prx/libkernel/DirectMemory/Export.cpp) (libkernel) returns 0 and records no flag: `DoMapDirect` in [DirectMemory.cpp](../../../core/libs/prx/libkernel/DirectMemory/DirectMemory.cpp) maps allocated direct memory any number of times. A PS5 payload (firmware 11.60) also mapped it twice without the call, but the call returned `SCE_KERNEL_ERROR_EPERM`; a homebrew title, whose no-argument `int` form this follows, says it [reports 0](https://github.com/mihawk-99/PS5_ProsperoEden/blob/a0b65fe50dd48d4064e2f58fa9c8d44665478878/src/host_memory.cpp#L201) in its process, so 0 is kept. [shadPS4](https://github.com/shadps4-emu/shadPS4/blob/e0a466753a1aacbc8db8253be685bf7ab4d9daae/src/core/libraries/kernel/memory.cpp#L39-L43) (PS4) sets a flag that lifts the `EBUSY` of a second map. Closes when: a title process is measured refusing a second map of the same direct memory without the call
