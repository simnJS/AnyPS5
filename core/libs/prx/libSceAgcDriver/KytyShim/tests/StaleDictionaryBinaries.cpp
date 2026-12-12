#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <fmt/format.h>
#include <xxhash.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

std::mutex               g_log_mutex;
std::vector<std::string> g_log_lines;

void ClearLogs() {
	std::lock_guard lock(g_log_mutex);
	g_log_lines.clear();
}

std::vector<std::string> TakeLogs() {
	std::lock_guard lock(g_log_mutex);
	return std::exchange(g_log_lines, {});
}

}

namespace Log {

void Initialize() {}
void Flush() {}
bool IsSilent() { return false; }

void Write(fmt::text_style, std::string_view) {}

void WriteToConsoleAndLog(std::string_view text) {
	std::lock_guard lock(g_log_mutex);
	g_log_lines.emplace_back(text);
}

void WriteToSessionLog(std::string_view) {}

}

namespace {

using namespace Libs::Graphics;
namespace fs = std::filesystem;

constexpr const char* Name = "kyty_shim_stale_dictionary_binaries";

int g_failures = 0;

void Check(bool condition, const std::string& message) {
	if (condition) return;
	std::fprintf(stderr, "%s: FAILED: %s\n", Name, message.c_str());
	g_failures++;
}

void Require(bool condition, const std::string& message) {
	if (!condition) throw std::runtime_error(message);
}

struct BinaryKeyDisk {
	uint32_t                                                  size = 0;
	std::array<uint8_t, VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR> bytes {};
};

struct BinaryHeaderDisk {
	std::array<char, 8> magic {};
	BinaryKeyDisk       device {};
	BinaryKeyDisk       pipeline {};
	uint32_t            count = 0;
};
static_assert(sizeof(BinaryHeaderDisk) == 84);

struct BinaryRecordDisk {
	BinaryKeyDisk key {};
	uint32_t      size     = 0;
	uint64_t      checksum = 0;
};
static_assert(sizeof(BinaryRecordDisk) == 48);

BinaryKeyDisk MakeKey(std::string_view text) {
	BinaryKeyDisk key {};
	Require(!text.empty() && text.size() <= key.bytes.size(), "binary key size out of range");
	key.size = static_cast<uint32_t>(text.size());
	std::memcpy(key.bytes.data(), text.data(), text.size());
	return key;
}

std::vector<uint8_t> MakeBlob(std::string_view tag, size_t size) {
	std::vector<uint8_t> out(size);
	for (size_t i = 0; i < size; i++) {
		out[i] = static_cast<uint8_t>(tag[i % tag.size()] ^ static_cast<uint8_t>((i * 131u) & 0xffu));
	}
	return out;
}

bool ContainsDictionaryMarker(const BinaryKeyDisk& key) {
	if (key.size == 0 || key.size > key.bytes.size()) return false;
	return std::string_view(reinterpret_cast<const char*>(key.bytes.data()), key.size).find("_NVDICT_") !=
	       std::string_view::npos;
}

struct FakeBinaryBlob {
	BinaryKeyDisk        key {};
	std::vector<uint8_t> data;
};

struct FakePipelineState {
	uint64_t id       = 0;
	bool     captured = false;
	bool     released = false;
};

struct FakeVulkanDriver {
	inline static FakeVulkanDriver* active = nullptr;

	vk::detail::DispatchLoaderDynamic previous_dispatcher;
	uintptr_t                         next_handle = 0x100000u;

	std::vector<uint8_t> active_dictionary = MakeBlob("nvdict-current-7601", 512);
	bool                 emit_dictionary   = true;
	bool                 driver_cache_hits = true;
	bool                 force_refuse      = false;

	uint32_t compiles        = 0;
	uint32_t binary_restores = 0;
	uint32_t cache_lookups   = 0;
	uint32_t cache_hits      = 0;

	std::unordered_set<uintptr_t>                    live_set_layouts;
	std::unordered_set<uintptr_t>                    live_pipeline_layouts;
	std::unordered_map<uintptr_t, FakePipelineState> live_pipelines;
	std::unordered_map<uintptr_t, FakeBinaryBlob>    live_binaries;

	FakeVulkanDriver(): previous_dispatcher(VULKAN_HPP_DEFAULT_DISPATCHER) {
		active = this;
		auto& d = VULKAN_HPP_DEFAULT_DISPATCHER;
		d.vkGetPhysicalDeviceProperties2       = &GetPhysicalDeviceProperties2;
		d.vkCreateDescriptorSetLayout          = &CreateDescriptorSetLayout;
		d.vkDestroyDescriptorSetLayout         = &DestroyDescriptorSetLayout;
		d.vkCreatePipelineLayout               = &CreatePipelineLayout;
		d.vkDestroyPipelineLayout              = &DestroyPipelineLayout;
		d.vkDestroyShaderModule                = &DestroyShaderModule;
		d.vkGetPipelineKeyKHR                  = &GetPipelineKeyKHR;
		d.vkCreatePipelineBinariesKHR          = &CreatePipelineBinariesKHR;
		d.vkDestroyPipelineBinaryKHR           = &DestroyPipelineBinaryKHR;
		d.vkGetPipelineBinaryDataKHR           = &GetPipelineBinaryDataKHR;
		d.vkReleaseCapturedPipelineDataKHR     = &ReleaseCapturedPipelineDataKHR;
		d.vkCreateComputePipelines             = &CreateComputePipelines;
		d.vkCreateGraphicsPipelines            = &CreateGraphicsPipelines;
		d.vkDestroyPipeline                    = &DestroyPipeline;
	}

	~FakeVulkanDriver() {
		VULKAN_HPP_DEFAULT_DISPATCHER = previous_dispatcher;
		active                        = nullptr;
	}

	FakeVulkanDriver(const FakeVulkanDriver&)            = delete;
	FakeVulkanDriver& operator=(const FakeVulkanDriver&) = delete;

	void ResetCounts() {
		compiles        = 0;
		binary_restores = 0;
		cache_lookups   = 0;
		cache_hits      = 0;
	}

	template <class Handle>
	Handle NewHandle() {
		return reinterpret_cast<Handle>(next_handle++);
	}

	static VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceProperties2(VkPhysicalDevice,
	                                                               VkPhysicalDeviceProperties2* properties) {
		for (auto* next = static_cast<VkBaseOutStructure*>(properties->pNext); next != nullptr; next = next->pNext) {
			if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES) {
				auto* v12 = reinterpret_cast<VkPhysicalDeviceVulkan12Properties*>(next);
				v12->maxDescriptorSetUpdateAfterBindSampledImages      = 1'000'000u;
				v12->maxPerStageDescriptorUpdateAfterBindSampledImages = 1'000'000u;
				v12->maxPerStageUpdateAfterBindResources               = 1'000'000u;
			}
		}
	}

	static VKAPI_ATTR VkResult VKAPI_CALL CreateDescriptorSetLayout(VkDevice,
	                                                                const VkDescriptorSetLayoutCreateInfo*,
	                                                                const VkAllocationCallbacks*,
	                                                                VkDescriptorSetLayout* out) {
		const auto handle = active->NewHandle<VkDescriptorSetLayout>();
		active->live_set_layouts.insert(reinterpret_cast<uintptr_t>(handle));
		*out = handle;
		return VK_SUCCESS;
	}

	static VKAPI_ATTR void VKAPI_CALL DestroyDescriptorSetLayout(VkDevice, VkDescriptorSetLayout layout,
	                                                             const VkAllocationCallbacks*) {
		if (layout == VK_NULL_HANDLE) return;
		Check(active->live_set_layouts.erase(reinterpret_cast<uintptr_t>(layout)) == 1u,
		      "destroyed unknown VkDescriptorSetLayout");
	}

	static VKAPI_ATTR VkResult VKAPI_CALL CreatePipelineLayout(VkDevice, const VkPipelineLayoutCreateInfo*,
	                                                           const VkAllocationCallbacks*, VkPipelineLayout* out) {
		const auto handle = active->NewHandle<VkPipelineLayout>();
		active->live_pipeline_layouts.insert(reinterpret_cast<uintptr_t>(handle));
		*out = handle;
		return VK_SUCCESS;
	}

	static VKAPI_ATTR void VKAPI_CALL DestroyPipelineLayout(VkDevice, VkPipelineLayout layout,
	                                                        const VkAllocationCallbacks*) {
		if (layout == VK_NULL_HANDLE) return;
		Check(active->live_pipeline_layouts.erase(reinterpret_cast<uintptr_t>(layout)) == 1u,
		      "destroyed unknown VkPipelineLayout");
	}

	static VKAPI_ATTR void VKAPI_CALL DestroyShaderModule(VkDevice, VkShaderModule, const VkAllocationCallbacks*) {}

	static VKAPI_ATTR VkResult VKAPI_CALL GetPipelineKeyKHR(VkDevice, const VkPipelineCreateInfoKHR* info,
	                                                        VkPipelineBinaryKeyKHR* out) {
		Require(info != nullptr && info->pNext != nullptr && out != nullptr, "null getPipelineKeyKHR input");
		std::vector<uint64_t> words;
		const auto*           base = static_cast<const VkBaseInStructure*>(info->pNext);
		words.push_back(static_cast<uint64_t>(base->sType));
		if (base->sType == VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO) {
			const auto* ci = reinterpret_cast<const VkComputePipelineCreateInfo*>(base);
			words.push_back(reinterpret_cast<uintptr_t>(ci->stage.module));
			words.push_back(static_cast<uint64_t>(ci->flags));
		} else if (base->sType == VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO) {
			const auto* gi = reinterpret_cast<const VkGraphicsPipelineCreateInfo*>(base);
			words.push_back(static_cast<uint64_t>(gi->stageCount));
			for (uint32_t i = 0; i < gi->stageCount; i++) {
				words.push_back(static_cast<uint64_t>(gi->pStages[i].stage));
				words.push_back(reinterpret_cast<uintptr_t>(gi->pStages[i].module));
			}
			for (const auto* n = static_cast<const VkBaseInStructure*>(gi->pNext); n != nullptr; n = n->pNext) {
				if (n->sType == VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT) {
					const auto* lib = reinterpret_cast<const VkGraphicsPipelineLibraryCreateInfoEXT*>(n);
					words.push_back(0x47504c00ull | static_cast<uint64_t>(lib->flags));
				}
			}
		}
		const uint64_t h1 = XXH3_64bits_withSeed(words.data(), words.size() * sizeof(uint64_t), 0x101ull);
		const uint64_t h2 = XXH3_64bits_withSeed(words.data(), words.size() * sizeof(uint64_t), 0x202ull);
		out->keySize      = 16u;
		std::memset(out->key, 0, sizeof(out->key));
		std::memcpy(out->key, &h1, sizeof(h1));
		std::memcpy(out->key + sizeof(h1), &h2, sizeof(h2));
		return VK_SUCCESS;
	}

	static VKAPI_ATTR VkResult VKAPI_CALL CreatePipelineBinariesKHR(VkDevice,
	                                                                const VkPipelineBinaryCreateInfoKHR* info,
	                                                                const VkAllocationCallbacks*,
	                                                                VkPipelineBinaryHandlesInfoKHR* out) {
		Require(info != nullptr && out != nullptr, "null createPipelineBinariesKHR input");
		if (info->pKeysAndDataInfo != nullptr) {
			const auto* kd = info->pKeysAndDataInfo;
			if (out->pPipelineBinaries == nullptr) {
				out->pipelineBinaryCount = kd->binaryCount;
				return VK_SUCCESS;
			}
			Require(out->pipelineBinaryCount >= kd->binaryCount, "insufficient handle capacity");
			out->pipelineBinaryCount = kd->binaryCount;
			for (uint32_t i = 0; i < kd->binaryCount; i++) {
				FakeBinaryBlob blob {};
				blob.key.size = kd->pPipelineBinaryKeys[i].keySize;
				std::memcpy(blob.key.bytes.data(), kd->pPipelineBinaryKeys[i].key, blob.key.size);
				const auto* bytes = static_cast<const uint8_t*>(kd->pPipelineBinaryData[i].pData);
				blob.data.assign(bytes, bytes + kd->pPipelineBinaryData[i].dataSize);
				const auto handle = active->NewHandle<VkPipelineBinaryKHR>();
				active->live_binaries.emplace(reinterpret_cast<uintptr_t>(handle), std::move(blob));
				out->pPipelineBinaries[i] = handle;
			}
			return VK_SUCCESS;
		}
		Require(info->pipeline != VK_NULL_HANDLE, "createPipelineBinariesKHR without keys or pipeline");
		const auto found = active->live_pipelines.find(reinterpret_cast<uintptr_t>(info->pipeline));
		Require(found != active->live_pipelines.end(), "unknown pipeline in createPipelineBinariesKHR");
		Check(found->second.captured && !found->second.released,
		      "createPipelineBinariesKHR on uncaptured or already-released pipeline");
		const uint32_t count = active->emit_dictionary ? 2u : 1u;
		if (out->pPipelineBinaries == nullptr) {
			out->pipelineBinaryCount = count;
			return VK_SUCCESS;
		}
		Require(out->pipelineBinaryCount >= count, "insufficient binary output slots");
		out->pipelineBinaryCount = count;
		FakeBinaryBlob code_blob {};
		code_blob.key  = MakeKey(fmt::format("NV_CODE_{:08x}", found->second.id));
		code_blob.data = MakeBlob(fmt::format("code-{}", found->second.id), 192);
		const auto code_handle = active->NewHandle<VkPipelineBinaryKHR>();
		active->live_binaries.emplace(reinterpret_cast<uintptr_t>(code_handle), std::move(code_blob));
		out->pPipelineBinaries[0] = code_handle;
		if (count == 2u) {
			FakeBinaryBlob dict_blob {};
			dict_blob.key  = MakeKey("NV_BIN__NVDICT_0");
			dict_blob.data = active->active_dictionary;
			const auto dict_handle = active->NewHandle<VkPipelineBinaryKHR>();
			active->live_binaries.emplace(reinterpret_cast<uintptr_t>(dict_handle), std::move(dict_blob));
			out->pPipelineBinaries[1] = dict_handle;
		}
		return VK_SUCCESS;
	}

	static VKAPI_ATTR void VKAPI_CALL DestroyPipelineBinaryKHR(VkDevice, VkPipelineBinaryKHR binary,
	                                                           const VkAllocationCallbacks*) {
		if (binary == VK_NULL_HANDLE) return;
		Check(active->live_binaries.erase(reinterpret_cast<uintptr_t>(binary)) == 1u,
		      "destroyed unknown VkPipelineBinaryKHR");
	}

	static VKAPI_ATTR VkResult VKAPI_CALL GetPipelineBinaryDataKHR(VkDevice,
	                                                               const VkPipelineBinaryDataInfoKHR* info,
	                                                               VkPipelineBinaryKeyKHR*            key,
	                                                               size_t*                            size,
	                                                               void*                              data) {
		const auto found = active->live_binaries.find(reinterpret_cast<uintptr_t>(info->pipelineBinary));
		Require(found != active->live_binaries.end(), "unknown VkPipelineBinaryKHR in getPipelineBinaryDataKHR");
		const auto& blob = found->second;
		key->sType       = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR;
		key->pNext       = nullptr;
		key->keySize     = blob.key.size;
		std::memset(key->key, 0, sizeof(key->key));
		std::memcpy(key->key, blob.key.bytes.data(), blob.key.size);
		if (data == nullptr) {
			*size = blob.data.size();
			return VK_SUCCESS;
		}
		Require(*size >= blob.data.size(), "getPipelineBinaryDataKHR buffer too small");
		*size = blob.data.size();
		std::memcpy(data, blob.data.data(), blob.data.size());
		return VK_SUCCESS;
	}

	static VKAPI_ATTR VkResult VKAPI_CALL
	ReleaseCapturedPipelineDataKHR(VkDevice, const VkReleaseCapturedPipelineDataInfoKHR* info,
	                               const VkAllocationCallbacks*) {
		const auto found = active->live_pipelines.find(reinterpret_cast<uintptr_t>(info->pipeline));
		Require(found != active->live_pipelines.end(), "releaseCapturedPipelineDataKHR on unknown pipeline");
		Check(found->second.captured && !found->second.released,
		      "releaseCapturedPipelineDataKHR on uncaptured or already-released pipeline");
		found->second.released = true;
		return VK_SUCCESS;
	}

	static VkResult CreateOnePipeline(VkPipelineCache cache, VkPipelineCreateFlags base_flags, const void* p_next,
	                                  VkPipeline* out) {
		*out                                           = VK_NULL_HANDLE;
		VkPipelineCreateFlags2KHR       flags2         = base_flags;
		const VkPipelineBinaryInfoKHR*  binary_info    = nullptr;
		for (const auto* n = static_cast<const VkBaseInStructure*>(p_next); n != nullptr; n = n->pNext) {
			if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR) {
				flags2 = reinterpret_cast<const VkPipelineCreateFlags2CreateInfoKHR*>(n)->flags;
			} else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR) {
				binary_info = reinterpret_cast<const VkPipelineBinaryInfoKHR*>(n);
			}
		}
		const bool capture = (flags2 & VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR) != 0;
		if (capture) {
			Check(cache == VK_NULL_HANDLE, "capture create passed a non-null VkPipelineCache");
		}
		if (binary_info != nullptr) {
			if (active->force_refuse) {
				return VK_PIPELINE_COMPILE_REQUIRED;
			}
			for (uint32_t i = 0; i < binary_info->binaryCount; i++) {
				const auto found = active->live_binaries.find(reinterpret_cast<uintptr_t>(binary_info->pPipelineBinaries[i]));
				Require(found != active->live_binaries.end(), "pipeline binary handle missing during restore");
				if (ContainsDictionaryMarker(found->second.key) && found->second.data != active->active_dictionary) {
					return VK_PIPELINE_COMPILE_REQUIRED;
				}
			}
			const auto handle = active->NewHandle<VkPipeline>();
			active->live_pipelines.emplace(reinterpret_cast<uintptr_t>(handle),
			                               FakePipelineState {.id = active->next_handle, .captured = false});
			active->binary_restores++;
			*out = handle;
			return VK_SUCCESS;
		}
		const bool fail_on_compile =
		    (flags2 & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR) != 0;
		if (fail_on_compile) {
			active->cache_lookups++;
			if (cache != VK_NULL_HANDLE && active->driver_cache_hits) {
				const auto handle = active->NewHandle<VkPipeline>();
				active->live_pipelines.emplace(reinterpret_cast<uintptr_t>(handle),
				                               FakePipelineState {.id = active->next_handle, .captured = false});
				active->cache_hits++;
				*out = handle;
				return VK_SUCCESS;
			}
			return VK_PIPELINE_COMPILE_REQUIRED;
		}
		const auto handle = active->NewHandle<VkPipeline>();
		active->live_pipelines.emplace(reinterpret_cast<uintptr_t>(handle),
		                               FakePipelineState {.id = active->next_handle, .captured = capture});
		active->compiles++;
		*out = handle;
		return VK_SUCCESS;
	}

	static VKAPI_ATTR VkResult VKAPI_CALL CreateComputePipelines(VkDevice, VkPipelineCache cache, uint32_t count,
	                                                             const VkComputePipelineCreateInfo* infos,
	                                                             const VkAllocationCallbacks*,
	                                                             VkPipeline* pipelines) {
		VkResult last = VK_SUCCESS;
		for (uint32_t i = 0; i < count; i++) {
			const auto res = CreateOnePipeline(cache, infos[i].flags, infos[i].pNext, &pipelines[i]);
			if (res != VK_SUCCESS) last = res;
		}
		return last;
	}

	static VKAPI_ATTR VkResult VKAPI_CALL CreateGraphicsPipelines(VkDevice, VkPipelineCache cache, uint32_t count,
	                                                              const VkGraphicsPipelineCreateInfo* infos,
	                                                              const VkAllocationCallbacks*,
	                                                              VkPipeline* pipelines) {
		VkResult last = VK_SUCCESS;
		for (uint32_t i = 0; i < count; i++) {
			const auto res = CreateOnePipeline(cache, infos[i].flags, infos[i].pNext, &pipelines[i]);
			if (res != VK_SUCCESS) last = res;
		}
		return last;
	}

	static VKAPI_ATTR void VKAPI_CALL DestroyPipeline(VkDevice, VkPipeline pipeline, const VkAllocationCallbacks*) {
		if (pipeline == VK_NULL_HANDLE) return;
		Check(active->live_pipelines.erase(reinterpret_cast<uintptr_t>(pipeline)) == 1u,
		      "destroyed unknown VkPipeline");
	}
};

struct ParsedIndex {
	BinaryHeaderDisk              header {};
	std::vector<BinaryRecordDisk> records;
	bool                          valid          = false;
	bool                          has_dictionary = false;
	uint64_t                      dictionary_sum = 0;
};

ParsedIndex ReadIndex(const fs::path& path) {
	ParsedIndex   out;
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) return out;
	const auto size = static_cast<size_t>(file.tellg());
	if (size < sizeof(BinaryHeaderDisk)) return out;
	std::vector<uint8_t> bytes(size);
	file.seekg(0);
	if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size))) return out;
	std::memcpy(&out.header, bytes.data(), sizeof(BinaryHeaderDisk));
	const std::string_view magic(out.header.magic.data(),
	                             strnlen(out.header.magic.data(), out.header.magic.size()));
	if (magic != "KYTYCB2" && magic != "KYTYCB1") return out;
	if (size < sizeof(BinaryHeaderDisk) + out.header.count * sizeof(BinaryRecordDisk)) return out;
	out.records.resize(out.header.count);
	std::memcpy(out.records.data(), bytes.data() + sizeof(BinaryHeaderDisk),
	            out.header.count * sizeof(BinaryRecordDisk));
	for (const auto& rec: out.records) {
		if (ContainsDictionaryMarker(rec.key)) {
			out.has_dictionary = true;
			out.dictionary_sum = rec.checksum;
		}
	}
	out.valid = true;
	return out;
}

fs::path SingleBinIn(const fs::path& dir) {
	fs::path found;
	size_t   count = 0;
	for (const auto& entry: fs::directory_iterator(dir)) {
		if (entry.path().extension() == ".bin") {
			found = entry.path();
			count++;
		}
	}
	Require(count == 1u, fmt::format("expected 1 .bin in {}, found {}", dir.string(), count));
	return found;
}

void WriteStaleFromValid(const fs::path& index_path, std::span<const uint8_t> stale_dict, bool inline_format) {
	const auto parsed = ReadIndex(index_path);
	Require(parsed.valid && !parsed.records.empty(), "cannot rewrite invalid index");
	const uint64_t dev_hash = XXH3_64bits(parsed.header.device.bytes.data(), parsed.header.device.size);

	std::vector<BinaryRecordDisk>     records;
	std::vector<std::vector<uint8_t>> blobs;
	for (const auto& rec: parsed.records) {
		if (ContainsDictionaryMarker(rec.key)) continue;
		const auto    rec_path = index_path.parent_path() / fmt::format("{:016x}-{:016x}.rec", dev_hash, rec.checksum);
		std::ifstream rf(rec_path, std::ios::binary);
		std::vector<uint8_t> blob((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
		Require(blob.size() == rec.size, "could not read code record");
		records.push_back(rec);
		blobs.push_back(std::move(blob));
	}

	BinaryRecordDisk dict_rec {};
	dict_rec.key      = MakeKey("NV_OLD__NVDICT_0");
	dict_rec.size     = static_cast<uint32_t>(stale_dict.size());
	dict_rec.checksum = XXH3_64bits(stale_dict.data(), stale_dict.size());
	records.push_back(dict_rec);
	blobs.emplace_back(stale_dict.begin(), stale_dict.end());

	BinaryHeaderDisk header = parsed.header;
	header.magic            = inline_format ? std::array<char, 8> {'K', 'Y', 'T', 'Y', 'C', 'B', '1', '\0'}
	                                        : std::array<char, 8> {'K', 'Y', 'T', 'Y', 'C', 'B', '2', '\0'};
	header.count            = static_cast<uint32_t>(records.size());

	if (!inline_format) {
		const auto dict_path =
		    index_path.parent_path() / fmt::format("{:016x}-{:016x}.rec", dev_hash, dict_rec.checksum);
		std::ofstream df(dict_path, std::ios::binary | std::ios::trunc);
		df.write(reinterpret_cast<const char*>(stale_dict.data()), static_cast<std::streamsize>(stale_dict.size()));
		Require(static_cast<bool>(df), "could not write stale dictionary record");
	}

	std::ofstream out(index_path, std::ios::binary | std::ios::trunc);
	out.write(reinterpret_cast<const char*>(&header), sizeof(header));
	out.write(reinterpret_cast<const char*>(records.data()),
	          static_cast<std::streamsize>(records.size() * sizeof(BinaryRecordDisk)));
	if (inline_format) {
		for (const auto& blob: blobs) {
			out.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
		}
	}
	Require(static_cast<bool>(out), "could not write stale index");
}

bool HasLogContaining(std::span<const std::string> lines, std::string_view a, std::string_view b = {},
                      std::string_view c = {}) {
	return std::ranges::any_of(lines, [&](const std::string& line) {
		return line.find(a) != std::string::npos && (b.empty() || line.find(b) != std::string::npos) &&
		       (c.empty() || line.find(c) != std::string::npos);
	});
}

void DestroyPipeline(GraphicContext& graphics, PipelineCache::Pipeline& pipeline) {
	MemoryTelemetry::Destroy(graphics.device, pipeline.pipeline);
	graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
	graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
	graphics.device.destroyDescriptorSetLayout(pipeline.fragment_set_layout, nullptr);
	pipeline = {};
}

GraphicContext MakeFakeContext(FakeVulkanDriver& driver, const fs::path& dir) {
	GraphicContext graphics {};
	graphics.physical_device                                             = driver.NewHandle<VkPhysicalDevice>();
	graphics.device                                                      = driver.NewHandle<VkDevice>();
	graphics.driver_id                                                   = vk::DriverId::eNvidiaProprietary;
	graphics.physical_device_properties.vendorID                         = 0x10deu;
	graphics.physical_device_properties.deviceID                         = 0x2dd8u;
	graphics.physical_device_properties.driverVersion                    = 0x8ca08000u;
	graphics.physical_device_properties.pipelineCacheUUID[0]             = 0x57u;
	graphics.physical_device_properties.pipelineCacheUUID[15]            = 0x4du;
	graphics.physical_device_properties.limits.maxDescriptorSetSamplers  = 4096u;
	graphics.physical_device_properties.limits.maxPerStageDescriptorSamplers = 1024u;
	graphics.physical_device_properties.limits.maxDescriptorSetSampledImages = 65536u;
	graphics.physical_device_properties.limits.maxPerStageDescriptorSampledImages = 65536u;
	graphics.physical_device_properties.limits.maxPerStageResources               = 65536u;
	graphics.physical_device_properties.limits.maxDescriptorSetStorageBuffers     = 65536u;
	graphics.physical_device_properties.limits.maxPerStageDescriptorStorageBuffers = 65536u;
	graphics.image_heap_capacity                                         = 65536u;
	graphics.max_push_descriptors                                        = 32u;
	graphics.pipeline_cache_lookup_enabled                               = true;
	graphics.pipeline_library_enabled                                    = true;
	graphics.compute_pipeline_binaries                                   = true;
	graphics.compute_pipeline_binary_directory                           = dir;
	return graphics;
}

ShaderModule MakeFakeShader(FakeVulkanDriver& driver, ShaderType stage, uint64_t hash, uint64_t id, uint32_t words) {
	ShaderModule mod {};
	mod.info.stage       = stage;
	mod.info.shader_hash = hash;
	mod.info.table_mode  = true;
	mod.id               = id;
	mod.spirv_words      = words;
	mod.module           = driver.NewHandle<VkShaderModule>();
	return mod;
}

GraphicsPipelineKey MakeFakeGraphicsKey(uint64_t vs_id, uint64_t ps_id) {
	GraphicsPipelineKey key {};
	key.stage_ids                        = {vs_id, 0u, 0u, ps_id};
	key.rendering.color_count            = 1u;
	key.rendering.color_formats[0]       = vk::Format::eR8G8B8A8Unorm;
	key.static_params.samples            = 1u;
	key.static_params.polygon_mode       = vk::PolygonMode::eFill;
	key.static_params.topology           = vk::PrimitiveTopology::eTriangleList;
	key.static_params.depth_clip_enable  = true;
	key.static_params.color_mask[0]      = 0x0fu;
	key.static_params.color_srcblend[0]  = static_cast<uint8_t>(Prospero::BlendFactor::kOne);
	key.static_params.color_destblend[0] = static_cast<uint8_t>(Prospero::BlendFactor::kZero);
	key.static_params.color_comb_fcn[0]  = static_cast<uint8_t>(Prospero::BlendOp::kAdd);
	return key;
}

void TestComputeStaleDictionaryResave(FakeVulkanDriver& driver, const fs::path& root) {
	const auto dir = root / "compute";
	fs::create_directories(dir);
	auto graphics = MakeFakeContext(driver, dir);
	const vk::PipelineCache driver_cache = driver.NewHandle<VkPipelineCache>();
	const auto              stale_dict   = MakeBlob("nvdict-old-4088", 512);
	const uint64_t          current_sum  = XXH3_64bits(driver.active_dictionary.data(), driver.active_dictionary.size());
	const uint64_t          stale_sum    = XXH3_64bits(stale_dict.data(), stale_dict.size());

	const auto mod = MakeFakeShader(driver, ShaderType::Compute, 0xc0de000000000001ull, 0x1101ull, 72000u);
	PipelineCache::Pipeline pipe {};
	Require(CreateComputePipeline(graphics, pipe, mod, driver_cache, ComputePipelineCacheMode::Full) ==
	            vk::Result::eSuccess,
	        "initial compute binary seed failed");
	DestroyPipeline(graphics, pipe);
	const auto bin_path = SingleBinIn(dir);
	Check(ReadIndex(bin_path).dictionary_sum == current_sum, "seeded compute binary missing current dictionary");

	WriteStaleFromValid(bin_path, stale_dict, false);
	Check(ReadIndex(bin_path).dictionary_sum == stale_sum, "failed to plant stale compute dictionary");
	ClearLoadedDriverDictionaries(graphics.device);
	ClearLogs();
	driver.ResetCounts();

	vk::Result lookup_result = vk::Result::eSuccess;
	Check(!FindComputePipeline(graphics, pipe, mod, driver_cache, &lookup_result),
	      "FindComputePipeline succeeded on stale-dictionary binary via driver_cache fallback");
	Check(lookup_result == vk::Result::ePipelineCompileRequired,
	      "FindComputePipeline did not report PipelineCompileRequired for stale dictionary");
	Check(driver.cache_lookups == 0u && driver.cache_hits == 0u && driver.compiles == 0u,
	      "stale-dictionary lookup unexpectedly probed VkPipelineCache or compiled during lookup");
	const auto lookup_logs = TakeLogs();
	Check(HasLogContaining(lookup_logs, "[kyty-pipeline-binary] refused kind=compute", "reason=stale-dictionary"),
	      "compute stale-dictionary refusal was not logged as reason=stale-dictionary");

	Require(CreateComputePipeline(graphics, pipe, mod, driver_cache, ComputePipelineCacheMode::KnownMiss) ==
	            vk::Result::eSuccess,
	        "KnownMiss compile after stale-dictionary lookup failed");
	DestroyPipeline(graphics, pipe);
	const auto compile_logs = TakeLogs();
	Check(driver.compiles == 1u, "KnownMiss did not compile exactly once");
	Check(HasLogContaining(compile_logs, "[kyty-pipeline-compile] kind=compute", "binary=stale-dictionary", "saved=1"),
	      "compute compile did not log binary=stale-dictionary saved=1");
	Check(ReadIndex(bin_path).dictionary_sum == current_sum,
	      "compute binary on disk was not re-saved with the current dictionary");

	driver.ResetCounts();
	ClearLoadedDriverDictionaries(graphics.device);
	Check(FindComputePipeline(graphics, pipe, mod, driver_cache, &lookup_result),
	      "re-saved compute binary failed to restore in a fresh dictionary state");
	DestroyPipeline(graphics, pipe);
	Check(driver.binary_restores == 1u && driver.compiles == 0u && TakeLogs().empty(),
	      "re-saved compute binary logged a refusal or compiled again");

	WriteStaleFromValid(bin_path, stale_dict, true);
	ClearLoadedDriverDictionaries(graphics.device);
	ClearLogs();
	driver.ResetCounts();
	Require(CreateComputePipeline(graphics, pipe, mod, driver_cache, ComputePipelineCacheMode::Full) ==
	            vk::Result::eSuccess,
	        "Full creation on inline KYTYCB1 stale-dictionary binary failed");
	DestroyPipeline(graphics, pipe);
	const auto inline_logs = TakeLogs();
	Check(HasLogContaining(inline_logs, "[kyty-pipeline-binary] refused kind=compute", "reason=stale-dictionary"),
	      "inline KYTYCB1 stale-dictionary binary did not log reason=stale-dictionary");
	Check(HasLogContaining(inline_logs, "[kyty-pipeline-compile] kind=compute", "binary=stale-dictionary", "saved=1"),
	      "inline KYTYCB1 stale-dictionary binary did not re-save on Full compile");
	const auto upgraded = ReadIndex(bin_path);
	Check(upgraded.valid && std::string_view(upgraded.header.magic.data(), 7) == "KYTYCB2" &&
	          upgraded.dictionary_sum == current_sum,
	      "inline KYTYCB1 stale binary was not replaced with a KYTYCB2 index carrying current dictionary");

	ClearLogs();
	driver.force_refuse = true;
	Check(!FindComputePipeline(graphics, pipe, mod, nullptr),
	      "forced refusal unexpectedly restored when dictionary was already loaded");
	driver.force_refuse = false;
	const auto loaded_refusal_logs = TakeLogs();
	Check(HasLogContaining(loaded_refusal_logs, "[kyty-pipeline-binary] refused kind=compute",
	                       "reason=driver-pipeline:PipelineCompileRequired"),
	      "refusal of an already-loaded dictionary should stay driver-pipeline:PipelineCompileRequired");

	const auto nodict_dir = root / "compute-nodict";
	fs::create_directories(nodict_dir);
	graphics.compute_pipeline_binary_directory = nodict_dir;
	driver.emit_dictionary                     = false;
	const auto small_mod = MakeFakeShader(driver, ShaderType::Compute, 0xc0de000000000002ull, 0x1102ull, 2048u);
	Require(CreateComputePipeline(graphics, pipe, small_mod, nullptr, ComputePipelineCacheMode::Full) ==
	            vk::Result::eSuccess,
	        "dictionary-free compute seed failed");
	DestroyPipeline(graphics, pipe);
	driver.emit_dictionary = true;
	ClearLoadedDriverDictionaries(graphics.device);
	ClearLogs();
	driver.force_refuse = true;
	Check(!FindComputePipeline(graphics, pipe, small_mod, nullptr),
	      "forced refusal on dictionary-free binary unexpectedly restored");
	driver.force_refuse = false;
	const auto nodict_logs = TakeLogs();
	Check(HasLogContaining(nodict_logs, "[kyty-pipeline-binary] refused kind=compute",
	                       "reason=driver-pipeline:PipelineCompileRequired"),
	      "dictionary-free refusal was misclassified as stale-dictionary");

	ClearLoadedDriverDictionaries(graphics.device);
}

void TestGraphicsStaleDictionaryResave(FakeVulkanDriver& driver, const fs::path& root) {
	const auto whole_dir = root / "graphics-whole";
	fs::create_directories(whole_dir);
	auto                    graphics     = MakeFakeContext(driver, whole_dir);
	const vk::PipelineCache driver_cache = driver.NewHandle<VkPipelineCache>();
	const auto              stale_dict   = MakeBlob("nvdict-old-03e8", 512);
	const uint64_t          current_sum  = XXH3_64bits(driver.active_dictionary.data(), driver.active_dictionary.size());

	const auto vs  = MakeFakeShader(driver, ShaderType::Vertex, 0x7673000000000010ull, 0x2101ull, 24000u);
	const auto ps  = MakeFakeShader(driver, ShaderType::Pixel, 0x7073000000000020ull, 0x2102ull, 38000u);
	const auto key = MakeFakeGraphicsKey(vs.id, ps.id);
	const PipelineLibraries::Stages stages {&vs, nullptr, nullptr, &ps};

	PipelineCache::Pipeline whole {};
	whole.native_bindings = true;
	CreateGraphicsPipelineLayout(graphics, whole, key, stages);
	Require(CreateGraphicsPipelineWhole(graphics, whole, key, stages, driver_cache, {}, whole.pipeline) ==
	            vk::Result::eSuccess,
	        "whole graphics seed failed");
	MemoryTelemetry::Destroy(graphics.device, whole.pipeline);
	whole.pipeline = nullptr;

	const auto whole_bin = SingleBinIn(whole_dir);
	WriteStaleFromValid(whole_bin, stale_dict, false);
	ClearLoadedDriverDictionaries(graphics.device);
	ClearLogs();
	driver.ResetCounts();

	bool restored         = true;
	bool stale_dictionary = false;
	const auto lookup_res = CreateGraphicsPipelineWhole(
	    graphics, whole, key, stages, driver_cache, vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired,
	    whole.pipeline, &restored, &stale_dictionary);
	Check(lookup_res == vk::Result::ePipelineCompileRequired && !restored && stale_dictionary && !whole.pipeline,
	      "whole graphics stale-dictionary lookup did not fail with stale_dictionary=true");
	Check(driver.cache_lookups == 0u && driver.cache_hits == 0u,
	      "whole graphics stale-dictionary lookup fell back to VkPipelineCache");
	Check(HasLogContaining(TakeLogs(), "[kyty-pipeline-binary] refused kind=graphics", "reason=stale-dictionary"),
	      "whole graphics stale-dictionary lookup did not log reason=stale-dictionary");

	const auto compile_res =
	    CreateGraphicsPipelineWhole(graphics, whole, key, stages, driver_cache, {}, whole.pipeline, &restored);
	Check(compile_res == vk::Result::eSuccess && !restored && static_cast<bool>(whole.pipeline),
	      "whole graphics compile after stale-dictionary refusal failed");
	MemoryTelemetry::Destroy(graphics.device, whole.pipeline);
	whole.pipeline = nullptr;
	Check(HasLogContaining(TakeLogs(), "[kyty-pipeline-compile] kind=graphics", "binary=stale-dictionary", "saved=1"),
	      "whole graphics compile did not log binary=stale-dictionary saved=1");
	Check(ReadIndex(whole_bin).dictionary_sum == current_sum,
	      "whole graphics binary on disk was not re-saved with the current dictionary");

	ClearLoadedDriverDictionaries(graphics.device);
	driver.ResetCounts();
	stale_dictionary = true;
	const auto warm_res = CreateGraphicsPipelineWhole(
	    graphics, whole, key, stages, driver_cache, vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired,
	    whole.pipeline, &restored, &stale_dictionary);
	Check(warm_res == vk::Result::eSuccess && restored && !stale_dictionary && static_cast<bool>(whole.pipeline),
	      "re-saved whole graphics binary failed to restore on warm lookup");
	Check(driver.binary_restores == 1u && driver.compiles == 0u && TakeLogs().empty(),
	      "re-saved whole graphics binary logged a refusal or compiled on warm lookup");
	DestroyPipeline(graphics, whole);

	const auto lib_dir = root / "graphics-library";
	fs::create_directories(lib_dir);
	graphics.compute_pipeline_binary_directory = lib_dir;
	PipelineCache::Pipeline lib_layout {};
	lib_layout.native_bindings = true;
	CreateGraphicsLibraryLayout(graphics, lib_layout, stages, PipelineLibraryPart::FragmentShader);

	auto seeded_lib = CreateGraphicsPipelineLibrary(graphics, lib_layout.pipeline_layout, true, key, stages,
	                                                PipelineLibraryPart::FragmentShader, driver_cache, {});
	Require(static_cast<bool>(seeded_lib.pipeline), "graphics_library seed failed");
	MemoryTelemetry::Destroy(graphics.device, seeded_lib.pipeline);

	const auto lib_bin = SingleBinIn(lib_dir);
	WriteStaleFromValid(lib_bin, stale_dict, false);
	ClearLoadedDriverDictionaries(graphics.device);
	ClearLogs();
	driver.ResetCounts();

	const auto refused_lib = CreateGraphicsPipelineLibrary(
	    graphics, lib_layout.pipeline_layout, true, key, stages, PipelineLibraryPart::FragmentShader, driver_cache,
	    vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired);
	Check(!refused_lib.pipeline && !refused_lib.restored,
	      "graphics_library stale-dictionary lookup unexpectedly returned a pipeline via driver_cache");
	Check(driver.cache_lookups == 0u && driver.cache_hits == 0u,
	      "graphics_library stale-dictionary lookup fell back to VkPipelineCache");
	Check(HasLogContaining(TakeLogs(), "[kyty-pipeline-binary] refused kind=graphics_library",
	                       "reason=stale-dictionary"),
	      "graphics_library stale-dictionary lookup did not log reason=stale-dictionary");

	const auto rebuilt_lib = CreateGraphicsPipelineLibrary(graphics, lib_layout.pipeline_layout, true, key, stages,
	                                                       PipelineLibraryPart::FragmentShader, driver_cache, {});
	Check(static_cast<bool>(rebuilt_lib.pipeline) && !rebuilt_lib.restored,
	      "graphics_library compile after stale-dictionary refusal failed");
	MemoryTelemetry::Destroy(graphics.device, rebuilt_lib.pipeline);
	Check(HasLogContaining(TakeLogs(), "[kyty-pipeline-compile] kind=graphics_library", "binary=stale-dictionary",
	                       "saved=1"),
	      "graphics_library compile did not log binary=stale-dictionary saved=1");
	Check(ReadIndex(lib_bin).dictionary_sum == current_sum,
	      "graphics_library binary on disk was not re-saved with the current dictionary");

	ClearLoadedDriverDictionaries(graphics.device);
	driver.ResetCounts();
	const auto restored_lib = CreateGraphicsPipelineLibrary(
	    graphics, lib_layout.pipeline_layout, true, key, stages, PipelineLibraryPart::FragmentShader, driver_cache,
	    vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired);
	Check(static_cast<bool>(restored_lib.pipeline) && restored_lib.restored,
	      "re-saved graphics_library binary failed to restore on warm lookup");
	Check(driver.binary_restores == 1u && driver.compiles == 0u && TakeLogs().empty(),
	      "re-saved graphics_library binary logged a refusal or compiled on warm lookup");
	MemoryTelemetry::Destroy(graphics.device, restored_lib.pipeline);
	DestroyPipeline(graphics, lib_layout);
	ClearLoadedDriverDictionaries(graphics.device);
}

}

int main() {
	const auto root = fs::temp_directory_path() /
	                  fmt::format("kyty-stale-dict-{}",
	                              std::chrono::steady_clock::now().time_since_epoch().count());
	std::error_code ec;
	fs::remove_all(root, ec);
	try {
		FakeVulkanDriver driver;
		TestComputeStaleDictionaryResave(driver, root);
		TestGraphicsStaleDictionaryResave(driver, root);
		Check(driver.live_binaries.empty(), "leaked VkPipelineBinaryKHR handles");
		Check(driver.live_pipelines.empty(), "leaked VkPipeline handles");
		Check(driver.live_pipeline_layouts.empty(), "leaked VkPipelineLayout handles");
		Check(driver.live_set_layouts.empty(), "leaked VkDescriptorSetLayout handles");
	} catch (const std::exception& error) {
		std::fprintf(stderr, "%s: FAILED: %s\n", Name, error.what());
		fs::remove_all(root, ec);
		return 1;
	}
	fs::remove_all(root, ec);
	if (g_failures != 0) return 1;
	std::printf("%s: ok\n", Name);
	return 0;
}
