#pragma once

#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <chrono>
#include <functional>
#include <mutex>
#include <optional>

namespace Libs::Graphics {

struct BoardMemory {
	uint64_t total;
	uint64_t used;
};

struct LocalMemorySample {
	uint64_t usage = 0;
	uint64_t budget = 0;
	uint64_t target = 0;
	uint64_t ceiling = 0;
	uint64_t limit = 0;
	int64_t taken = 0;
	std::optional<BoardMemory> board;
};

class LocalMemoryBudget {
public:
	static constexpr uint64_t CeilingMargin = uint64_t {256} << 20u;
	static constexpr uint64_t OvershootMargin = uint64_t {64} << 20u;

	void Initialize(vk::PhysicalDevice device, const vk::PhysicalDeviceProperties& properties, uint64_t cap);
	LocalMemorySample Read(vk::PhysicalDevice device, vk::PhysicalDeviceMemoryBudgetPropertiesEXT* heaps = nullptr) const;
	static uint64_t Target(uint64_t budget, uint64_t usage, uint64_t heap_size,
	                       std::optional<BoardMemory> board);
	[[nodiscard]] static constexpr uint64_t Ceiling(uint64_t budget, uint64_t target, uint64_t cap) noexcept {
		return std::max(target, std::min(cap, budget - std::min(budget, CeilingMargin)));
	}
	[[nodiscard]] static constexpr uint64_t Limit(uint64_t budget, uint64_t ceiling, uint64_t cap) noexcept {
		return std::max(ceiling, std::min(cap, budget - std::min(budget, OvershootMargin)));
	}

private:
	uint64_t m_cap = UINT64_MAX;
	bool m_discrete = false;
	std::function<std::optional<BoardMemory>()> m_read_board;
	mutable std::mutex m_mutex;
	mutable std::chrono::steady_clock::time_point m_next_sample {};
	mutable LocalMemorySample m_sample;
};

}
