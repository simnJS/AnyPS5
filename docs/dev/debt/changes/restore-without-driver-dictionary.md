# kyty

## add Functional

- [RestorePipelineBinary](../../../core/kyty/graphics/host_gpu/renderer/pipeline/shaders.cpp) (kyty) - on the NVIDIA proprietary driver it leaves out the stored binary whose key contains `_NVDICT_`, the driver's shared compression dictionary, when it recreates a pipeline. Driver 621.47 decompresses with the dictionary its process already loaded and refuses a binary compressed with another one either way, but when it is given the dictionary binary it keeps about 2 MiB for every restored pipeline that destroying the pipeline does not return. The key format is undocumented; if a driver changes it, restores pass every binary again.
