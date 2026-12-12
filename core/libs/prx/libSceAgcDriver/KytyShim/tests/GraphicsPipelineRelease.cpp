#include "prx/libSceAgcDriver/KytyShim/src/Runtime.hpp"

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/hostStats.h"
#include "common/threads.h"
#include "graphics/host_gpu/driverMemoryReport.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/memoryTelemetry.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/presentation/window.h"

#include <fmt/format.h>
#include <spirv-tools/libspirv.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace Libs::Graphics {

struct GraphicsPipelineReleaseTestAccess {
	static void QueueStartupCompute(PipelineCache& cache, const ShaderModule& module) {
		cache.m_restore_jobs.push_back({.compute = true, .module = &module});
	}
	static void QueueStartupGraphics(PipelineCache& cache, const GraphicsPipelineKey& key,
	                                 const std::array<const ShaderModule*, 4>& stages) {
		cache.m_restore_jobs.push_back({.key = key, .stages = stages});
	}
	static void StartStartupJobs(PipelineCache& cache) {
		cache.m_manifest_warm = true;
		cache.m_async_handoff = true;
		cache.StartManifestWorkers();
	}
	static bool ComputeKept(PipelineCache& cache, uint64_t id) {
		std::lock_guard lock(cache.m_async_mutex);
		return cache.m_async_ready_compute.contains(id);
	}
	static bool ComputeReleased(PipelineCache& cache, uint64_t id) {
		std::lock_guard lock(cache.m_async_mutex);
		return cache.m_released_compute.contains(id);
	}
	static bool GraphicsKept(PipelineCache& cache, const GraphicsPipelineKey& key) {
		std::lock_guard lock(cache.m_async_mutex);
		return cache.m_async_ready.contains(key);
	}
	static bool GraphicsReleased(PipelineCache& cache, const GraphicsPipelineKey& key) {
		std::lock_guard lock(cache.m_async_mutex);
		return cache.m_released_graphics.contains(key);
	}
	static bool PrepareRecordedLibraries(PipelineCache& cache, const GraphicsPipelineKey& key,
	                                     const PipelineLibraries::Stages& stages) {
		return cache.m_libraries != nullptr && cache.m_libraries->PrepareRecorded(key, stages, true);
	}
	static size_t RecordedLibrariesKept(PipelineCache& cache) {
		if (cache.m_libraries == nullptr) return 0;
		std::lock_guard lock(cache.m_libraries->m_mutex);
		return cache.m_libraries->m_recorded_kept;
	}
	static bool RecreateReleasedGraphics(PipelineCache& cache, const GraphicsPipelineKey& key,
	                                     const std::array<const ShaderModule*, 4>& stages,
	                                     PipelineCache::Pipeline& out) {
		if (!cache.TakeReleasedGraphics(key)) return false;
		const auto started = std::chrono::steady_clock::now();
		const bool reused =
		    cache.CreateGraphicsPipelineNow(out, key, stages, PipelineCache::GraphicsProbe::CachedLibraries);
		cache.NoteReleasedGraphicsRecreate(reused, std::chrono::steady_clock::now() - started,
		                                   PipelineCache::GraphicsPipelineKeyHash {}(key));
		return reused;
	}
	static void DestroyPipeline(PipelineCache& cache, PipelineCache::Pipeline& pipeline) {
		cache.DestroyPreparedPipeline(pipeline);
	}
	static bool LinkFromCache(PipelineCache& cache, PipelineCache::Pipeline& out, const GraphicsPipelineKey& key,
	                          const PipelineLibraries::Stages& stages) {
		if (cache.m_libraries == nullptr || !cache.m_libraries->Linkable(key, stages)) return false;
		CreateGraphicsPipelineLayout(cache.m_graphics, out, key, stages);
		if (cache.m_libraries->Link(out, key, stages, PipelineLibraries::LinkMode::Ready)) return true;
		cache.DestroyPreparedPipeline(out);
		return false;
	}
	static bool UseDriverCache(PipelineCache& cache) {
		if (!cache.m_graphics.pipeline_cache_lookup_enabled) return false;
		return cache.m_driver_cache ||
		       MemoryTelemetry::Create(cache.m_graphics.device, vk::PipelineCacheCreateInfo {}, cache.m_driver_cache) ==
		           vk::Result::eSuccess;
	}
};

}

namespace {

using namespace Libs::Graphics;
using Access = GraphicsPipelineReleaseTestAccess;
namespace fs = std::filesystem;

constexpr const char* Name = "kyty_shim_graphics_pipeline_release";
constexpr uint32_t    GraphicsCount = 32u;
constexpr uint32_t    ComputeCount  = 4u;

constexpr std::array<uint32_t, 91> VertexSpirv {
	0x07230203u, 0x00010600u, 0x00070000u, 0x00000011u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu,
	0x00000000u, 0x00000001u, 0x0006000fu, 0x00000000u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u,
	0x00050048u, 0x00000003u, 0x00000000u, 0x0000000bu, 0x00000000u, 0x00030047u, 0x00000003u, 0x00000002u,
	0x00020013u, 0x00000004u, 0x00030021u, 0x00000005u, 0x00000004u, 0x00040015u, 0x00000006u, 0x00000020u,
	0x00000001u, 0x00030016u, 0x00000007u, 0x00000020u, 0x00040017u, 0x00000008u, 0x00000007u, 0x00000004u,
	0x0004002bu, 0x00000006u, 0x00000009u, 0x00000000u, 0x0004002bu, 0x00000007u, 0x0000000au, 0x00000000u,
	0x0004002bu, 0x00000007u, 0x0000000bu, 0x3f800000u, 0x0003001eu, 0x00000003u, 0x00000008u, 0x00040020u,
	0x0000000cu, 0x00000003u, 0x00000003u, 0x00040020u, 0x0000000du, 0x00000003u, 0x00000008u, 0x0004003bu,
	0x0000000cu, 0x00000002u, 0x00000003u, 0x00050036u, 0x00000004u, 0x00000001u, 0x00000000u, 0x00000005u,
	0x000200f8u, 0x0000000eu, 0x00070050u, 0x00000008u, 0x0000000fu, 0x0000000au, 0x0000000au, 0x0000000au,
	0x0000000bu, 0x00050041u, 0x0000000du, 0x00000010u, 0x00000002u, 0x00000009u, 0x0003003eu, 0x00000010u,
	0x0000000fu, 0x000100fdu, 0x00010038u,
};

int g_failures = 0;

void Require(bool condition, const std::string& message) {
	if (condition) return;
	std::fprintf(stderr, "%s: FAILED: %s\n", Name, message.c_str());
	std::exit(1);
}

void Check(bool condition, const std::string& message) {
	if (condition) return;
	std::fprintf(stderr, "%s: FAILED: %s\n", Name, message.c_str());
	g_failures++;
}

void SetEnvVar(const char* name, const char* value) {
#if defined(_WIN32)
	_putenv_s(name, value);
#else
	setenv(name, value, 1);
#endif
}

int NoDevice(const char* why) {
	const char* required = std::getenv("ANYPS5_REQUIRE_VULKAN");
	Require(required == nullptr || std::strcmp(required, "1") != 0,
	        std::string("ANYPS5_REQUIRE_VULKAN=1 and ") + why);
	std::printf("%s: skipped, %s\n", Name, why);
	return 77;
}

std::vector<uint32_t> AssembleSpirv(const std::string& text, const char* what) {
	spvtools::SpirvTools  tools(SPV_ENV_VULKAN_1_3);
	std::vector<uint32_t> spirv;
	Require(tools.Assemble(text, &spirv), std::string("SPIR-V assembly failed for ") + what);
	return spirv;
}

std::vector<uint32_t> BuildFragmentSpirv(uint32_t variant, uint32_t steps) {
	const float base = 0.25f + static_cast<float>(variant % 251u) * 0.003f;
	const float inc  = 0.0001f + static_cast<float>((variant / 251u) + 1u) * 0.00001f;
	std::string text = fmt::format(R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %out_color %frag_coord
               OpExecutionMode %main OriginUpperLeft
               OpDecorate %out_color Location 0
               OpDecorate %frag_coord BuiltIn FragCoord
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
      %float = OpTypeFloat 32
       %vec4 = OpTypeVector %float 4
   %ptr_vec4 = OpTypePointer Output %vec4
%ptr_in_vec4 = OpTypePointer Input %vec4
  %out_color = OpVariable %ptr_vec4 Output
 %frag_coord = OpVariable %ptr_in_vec4 Input
       %c_a  = OpConstant %float {:.8f}
       %c_b  = OpConstant %float {:.8f}
       %one  = OpConstant %float 1.0
      %va_c  = OpConstantComposite %vec4 %c_a %c_b %c_a %one
      %vb_c  = OpConstantComposite %vec4 %c_b %one %c_a %c_b
)",
	                               base, inc);
	for (uint32_t k = 0; k < 8u; k++) {
		const float val = 0.125f + static_cast<float>((variant * 7u + k * 13u) % 509u) * 0.0017f;
		text += fmt::format("       %k_{} = OpConstant %float {:.8f}\n", k, val);
	}
	for (uint32_t k = 0; k < 8u; k++) {
		text += fmt::format("      %kv_{} = OpConstantComposite %vec4 %k_{} %k_{} %k_{} %k_{}\n", k, k, (k + 1u) % 8u,
		                    (k + 3u) % 8u, (k + 5u) % 8u);
	}
	text += R"(
       %main = OpFunction %void None %fn
      %entry = OpLabel
        %pos = OpLoad %vec4 %frag_coord
        %va0 = OpFMul %vec4 %pos %va_c
        %vb0 = OpFMul %vec4 %pos %vb_c
)";
	std::string a_prev = "%va0";
	std::string b_prev = "%vb0";
	for (uint32_t i = 0; i < steps; i++) {
		const std::string ab  = fmt::format("%ab_{}", i);
		const std::string mix = fmt::format("%mix_{}", i);
		const std::string nx  = fmt::format("%nx_{}", i);
		const std::string ny  = fmt::format("%ny_{}", i);
		text += fmt::format("       {} = OpFMul %vec4 {} {}\n", ab, a_prev, b_prev);
		text += fmt::format("       {} = OpFAdd %vec4 {} %kv_{}\n", mix, ab, i % 8u);
		text += fmt::format("       {} = OpFAdd %vec4 {} %pos\n", nx, mix);
		text += fmt::format("       {} = OpFSub %vec4 {} {}\n", ny, b_prev, nx);
		a_prev = nx;
		b_prev = ny;
	}
	text += fmt::format("               OpStore %out_color {}\n", a_prev);
	text += R"(
               OpReturn
               OpFunctionEnd
)";
	return AssembleSpirv(text, "fragment");
}

std::vector<uint32_t> BuildComputeSpirv(uint32_t width) {
	const std::string text = fmt::format(R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize {} 1 1
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %main = OpFunction %void None %fn
      %entry = OpLabel
               OpReturn
               OpFunctionEnd
)",
	                                     width);
	return AssembleSpirv(text, "compute");
}

struct OwnedModule {
	vk::Device   device = nullptr;
	ShaderModule mod {};

	OwnedModule(vk::Device dev, std::span<const uint32_t> spirv, ShaderType stage, uint64_t id, uint64_t hash)
	    : device(dev) {
		mod.id               = id;
		mod.info.stage       = stage;
		mod.info.shader_hash = hash;
		mod.spirv_words      = static_cast<uint32_t>(spirv.size());
		vk::ShaderModuleCreateInfo info {.codeSize = spirv.size() * sizeof(uint32_t), .pCode = spirv.data()};
		const auto created = device.createShaderModule(info);
		Require(created.result == vk::Result::eSuccess, "createShaderModule failed");
		mod.module = created.value;
	}
	~OwnedModule() {
		if (device && mod.module) device.destroyShaderModule(mod.module, nullptr);
	}
	OwnedModule(const OwnedModule&)            = delete;
	OwnedModule& operator=(const OwnedModule&) = delete;
};

GraphicsPipelineKey MakeGraphicsKey(uint64_t vs_id, uint64_t ps_id) {
	GraphicsPipelineKey key {};
	key.stage_ids                        = {vs_id, 0u, 0u, ps_id};
	key.rendering.color_count            = 1u;
	key.rendering.color_formats[0]       = vk::Format::eR8G8B8A8Unorm;
	key.rendering.depth_format           = vk::Format::eUndefined;
	key.rendering.stencil_format         = vk::Format::eUndefined;
	key.static_params.samples            = 1u;
	key.static_params.polygon_mode       = vk::PolygonMode::eFill;
	key.static_params.topology           = vk::PrimitiveTopology::eTriangleList;
	key.static_params.depth_clip_enable  = true;
	key.static_params.color_mask[0]      = 0x0fu;
	key.static_params.color_srcblend[0]  = static_cast<uint32_t>(Prospero::BlendFactor::kOne);
	key.static_params.color_destblend[0] = static_cast<uint32_t>(Prospero::BlendFactor::kZero);
	key.static_params.color_comb_fcn[0]  = static_cast<uint32_t>(Prospero::BlendOp::kAdd);
	return key;
}

struct MemorySample {
	uint64_t live_pipelines  = 0;
	uint64_t driver_pipeline = 0;
	uint64_t driver_other    = 0;
	uint64_t rss             = 0;
	uint64_t private_bytes   = 0;
};

MemorySample SampleMemory(const GraphicContext& graphics) {
	const auto host = Common::ReadProcessMemory();
	return {
	    .live_pipelines  = MemoryTelemetry::live_objects<vk::Pipeline>.load(std::memory_order_relaxed),
	    .driver_pipeline = graphics.driver_memory_report
	                           ? graphics.driver_memory_report->Bytes(DriverMemoryReport::Pipeline).value_or(0)
	                           : 0,
	    .driver_other    = graphics.driver_memory_report
	                           ? graphics.driver_memory_report->Bytes(DriverMemoryReport::Other).value_or(0)
	                           : 0,
	    .rss             = host.rss.value_or(0),
	    .private_bytes   = host.private_bytes.value_or(0),
	};
}

void WriteSample(const fs::path& path, const MemorySample& sample) {
	std::ofstream out(path, std::ios::binary | std::ios::trunc);
	Require(static_cast<bool>(out), "could not open sample output file");
	out << sample.live_pipelines << " " << sample.driver_pipeline << " " << sample.driver_other << " " << sample.rss
	    << " " << sample.private_bytes << "\n";
}

int RunMeasureChild(bool release_mode, const fs::path& dir) {
	SetEnvVar("KYTY_PIPELINE_RELEASE_GRAPHICS", release_mode ? "1" : "0");
	SetEnvVar("KYTY_PIPELINE_LIBRARIES", "1");
	SetEnvVar("KYTY_PIPELINE_MANIFEST", "0");

	GraphicContext graphics {};
	std::string    error;
	if (!CreateHeadlessVulkan(graphics, nullptr, error)) {
		return NoDevice(error.c_str());
	}
	struct HeadlessGuard {
		GraphicContext& graphics;
		~HeadlessGuard() {
			if (graphics.device) graphics.device.destroy(nullptr);
			if (graphics.instance) graphics.instance.destroy(nullptr);
		}
	} headless_guard {graphics};
	if (!graphics.compute_pipeline_binaries && !graphics.pipeline_cache_lookup_enabled) {
		return NoDevice("driver supports neither VK_KHR_pipeline_binary nor pipeline cache lookup");
	}
	const auto bins_dir = dir / (release_mode ? "bins-released" : "bins-kept");
	fs::create_directories(bins_dir);
	if (graphics.compute_pipeline_binaries) {
		graphics.compute_pipeline_binary_directory = bins_dir;
	}

	const auto vs = std::make_unique<OwnedModule>(graphics.device, VertexSpirv, ShaderType::Vertex, 0x800001u,
	                                              0x7665727400000801ull);
	std::vector<std::unique_ptr<OwnedModule>> pixel_modules;
	std::vector<GraphicsPipelineKey>          graphics_keys;
	std::vector<PipelineLibraries::Stages>    graphics_stages;
	pixel_modules.reserve(GraphicsCount);
	graphics_keys.reserve(GraphicsCount);
	graphics_stages.reserve(GraphicsCount);
	for (uint32_t i = 0; i < GraphicsCount; i++) {
		const auto spv = BuildFragmentSpirv(100u + i, 80u);
		const auto id  = 0x810000u + i;
		pixel_modules.push_back(std::make_unique<OwnedModule>(graphics.device, spv, ShaderType::Pixel, id,
		                                                      0x7069786500008000ull + i));
		graphics_keys.push_back(MakeGraphicsKey(vs->mod.id, id));
		graphics_stages.push_back({&vs->mod, nullptr, nullptr, &pixel_modules.back()->mod});
	}

	std::vector<std::unique_ptr<OwnedModule>> compute_modules;
	compute_modules.reserve(ComputeCount);
	for (uint32_t i = 0; i < ComputeCount; i++) {
		const auto spv = BuildComputeSpirv(64u + i);
		compute_modules.push_back(std::make_unique<OwnedModule>(graphics.device, spv, ShaderType::Compute, 0x820000u + i,
		                                                        0x636f6d7000008000ull + i));
	}

	{
		PipelineCache cache(graphics, nullptr, {}, true, 2, 2, PipelineRetention::Keep);
		Require(cache.ReleaseAheadGraphics() == release_mode, "ReleaseAheadGraphics did not match setting");
		if (!graphics.compute_pipeline_binaries) {
			Require(Access::UseDriverCache(cache), "could not create driver pipeline cache");
		}

		for (uint32_t i = 0; i < ComputeCount; i++) {
			Access::QueueStartupCompute(cache, compute_modules[i]->mod);
		}
		for (uint32_t i = 0; i < GraphicsCount; i++) {
			Access::QueueStartupGraphics(cache, graphics_keys[i], graphics_stages[i]);
		}
		Access::StartStartupJobs(cache);

		const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
		bool       settled  = false;
		while (!settled && std::chrono::steady_clock::now() < deadline) {
			settled = true;
			for (uint32_t i = 0; i < ComputeCount && settled; i++) {
				const auto id = compute_modules[i]->mod.id;
				settled       = Access::ComputeKept(cache, id) || Access::ComputeReleased(cache, id);
			}
			for (uint32_t i = 0; i < GraphicsCount && settled; i++) {
				settled = Access::GraphicsKept(cache, graphics_keys[i]) ||
				          Access::GraphicsReleased(cache, graphics_keys[i]);
			}
			if (!settled) std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
		Require(settled, "startup manifest jobs did not finish");

		uint32_t compute_kept = 0, compute_released = 0;
		for (uint32_t i = 0; i < ComputeCount; i++) {
			const auto id = compute_modules[i]->mod.id;
			compute_kept += Access::ComputeKept(cache, id) ? 1u : 0u;
			compute_released += Access::ComputeReleased(cache, id) ? 1u : 0u;
		}
		uint32_t graphics_kept = 0, graphics_released = 0;
		for (uint32_t i = 0; i < GraphicsCount; i++) {
			graphics_kept += Access::GraphicsKept(cache, graphics_keys[i]) ? 1u : 0u;
			graphics_released += Access::GraphicsReleased(cache, graphics_keys[i]) ? 1u : 0u;
		}
		const auto after_precompile = SampleMemory(graphics);
		const auto counts_before    = cache.GetReleasedGraphicsCounts();

		std::printf("[measure-%s] device=%s compute_kept=%u compute_released=%u graphics_kept=%u graphics_released=%u "
		            "live_pipelines=%llu driver_pipeline=%llu driver_other=%llu rss=%llu private=%llu "
		            "stats_released=%llu stats_on_disk=%llu stats_libs=%llu\n",
		            release_mode ? "released" : "kept", graphics.physical_device_properties.deviceName.data(),
		            compute_kept, compute_released, graphics_kept, graphics_released,
		            static_cast<unsigned long long>(after_precompile.live_pipelines),
		            static_cast<unsigned long long>(after_precompile.driver_pipeline),
		            static_cast<unsigned long long>(after_precompile.driver_other),
		            static_cast<unsigned long long>(after_precompile.rss),
		            static_cast<unsigned long long>(after_precompile.private_bytes),
		            static_cast<unsigned long long>(counts_before.released),
		            static_cast<unsigned long long>(counts_before.on_disk),
		            static_cast<unsigned long long>(counts_before.libraries_released));

		Check(compute_kept == ComputeCount && compute_released == 0u,
		      "compute pipelines did not stay resident");

		if (!release_mode) {
			Check(graphics_kept == GraphicsCount && graphics_released == 0u,
			      "graphics pipelines were released when setting was off");
			Check(counts_before.released == 0u, "released count nonzero when setting was off");
			WriteSample(dir / "sample-kept.txt", after_precompile);
		} else {
			Check(graphics_kept == 0u && graphics_released == GraphicsCount,
			      "ahead graphics pipelines were not all released when setting was on");
			Check(counts_before.released == GraphicsCount,
			      "released graphics count did not match created manifest pipelines");
			WriteSample(dir / "sample-released.txt", after_precompile);

			if (graphics.pipeline_library_enabled) {
				Check(Access::PrepareRecordedLibraries(cache, graphics_keys[0], graphics_stages[0]),
				      "PrepareRecordedLibraries failed");
				const auto counts_after_lib = cache.GetReleasedGraphicsCounts();
				Check(Access::RecordedLibrariesKept(cache) == 0u,
				      "recorded stage libraries stayed resident when release setting was on");
				Check(counts_after_lib.libraries_released >= 2u,
				      "released stage library count did not increase");
				PipelineCache::Pipeline linked {};
				Check(Access::LinkFromCache(cache, linked, graphics_keys[0], graphics_stages[0]),
				      "LinkFromCache failed after releasing recorded stage libraries");
				Access::DestroyPipeline(cache, linked);
			}

			std::vector<PipelineCache::Pipeline> recreated;
			recreated.reserve(GraphicsCount);
			for (uint32_t i = 0; i < GraphicsCount; i++) {
				PipelineCache::Pipeline pipe {};
				const bool ok = Access::RecreateReleasedGraphics(cache, graphics_keys[i], graphics_stages[i], pipe);
				Check(ok && pipe.pipeline && pipe.pipeline_layout,
				      "released graphics pipeline failed to recreate from binary at index " + std::to_string(i));
				recreated.push_back(pipe);
			}
			const auto counts_after = cache.GetReleasedGraphicsCounts();
			const double total_ms   = static_cast<double>(counts_after.recreate_ns) / 1e6;
			const double avg_ms     = counts_after.recreated != 0 ? total_ms / static_cast<double>(counts_after.recreated) : 0.0;
			const double max_ms     = static_cast<double>(counts_after.recreate_max_ns) / 1e6;
			std::printf("[measure-recreate] recreated=%llu failed=%llu total_ms=%.2f avg_ms=%.2f max_ms=%.2f\n",
			            static_cast<unsigned long long>(counts_after.recreated),
			            static_cast<unsigned long long>(counts_after.recreate_failed), total_ms, avg_ms, max_ms);
			Check(counts_after.recreated == GraphicsCount && counts_after.recreate_failed == 0u,
			      "released graphics recreate counts did not match");
			for (auto& pipe: recreated) {
				Access::DestroyPipeline(cache, pipe);
			}
		}
	}

	pixel_modules.clear();
	compute_modules.clear();
	std::fflush(nullptr);
	return g_failures == 0 ? 0 : 1;
}

}

extern "C" int RunKytyGraphicsPipelineReleaseChild(const char* mode, const char* dir) {
	try {
		const Common::SoftExitScope soft_exit;
		KytyShim::StartRuntime();
		Common::InitializeThreads();
		const fs::path path(dir);
		if (std::string_view(mode) == "measure-kept") return RunMeasureChild(false, path);
		if (std::string_view(mode) == "measure-released") return RunMeasureChild(true, path);
		throw std::runtime_error(std::string("unknown child mode: ") + mode);
	} catch (const std::exception& error) {
		std::fprintf(stderr, "%s: FAILED: %s\n", Name, error.what());
		return 1;
	}
}
