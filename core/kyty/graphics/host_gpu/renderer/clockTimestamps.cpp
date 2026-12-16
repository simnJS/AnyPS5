#include "graphics/host_gpu/renderer/clockTimestamps.h"

#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/sync.h"

#include <algorithm>
#include <utility>

namespace Libs::Graphics {

ClockTimestamps::ClockTimestamps(RenderContext& context): m_device(context.GetGraphics().device) {
	const auto& graphics = context.GetGraphics();
	if (!graphics.occlusion_queries_enabled || !graphics.physical_device) {
		return;
	}
	uint32_t count = 0;
	graphics.physical_device.getQueueFamilyProperties(&count, nullptr);
	std::vector<vk::QueueFamilyProperties> families(count);
	graphics.physical_device.getQueueFamilyProperties(&count, families.data());
	const uint32_t bits = graphics.queue_family < count ? families[graphics.queue_family].timestampValidBits : 0;
	const double   period_ns = static_cast<double>(graphics.physical_device_properties.limits.timestampPeriod);
	if (bits != 0 && period_ns > 0.0) {
		m_timestamp_mask   = bits >= 64 ? std::numeric_limits<uint64_t>::max() : (uint64_t {1} << bits) - 1;
		m_gpu_to_ref_scale = period_ns / 10.0;
		m_enabled          = true;
	}
}

ClockTimestamps::~ClockTimestamps() {
	Common::ScopedLock lock(m_pool_mutex);
	for (const auto pool: m_pools) {
		m_device.destroyQueryPool(pool, nullptr);
	}
}

std::optional<uint32_t> ClockTimestamps::AllocateBlock() {
	Common::ScopedLock lock(m_pool_mutex);
	if (m_free_blocks.empty() && m_pools.size() < MaxPools) {
		vk::QueryPoolCreateInfo info {.queryType = vk::QueryType::eTimestamp, .queryCount = BlockQueries};
		vk::QueryPool           pool = nullptr;
		if (m_device.createQueryPool(&info, nullptr, &pool) == vk::Result::eSuccess) {
			m_device.resetQueryPool(pool, 0, BlockQueries);
			const auto index = static_cast<uint32_t>(m_pools.size());
			m_pools.push_back(pool);
			m_free_blocks.push_back(index);
		}
	}
	if (m_free_blocks.empty()) {
		return std::nullopt;
	}
	const auto block = m_free_blocks.back();
	m_free_blocks.pop_back();
	return block;
}

std::optional<ClockTimestamps::RecordHandle> ClockTimestamps::Record(const CommandRecorder& command) {
	if (!m_enabled) {
		return std::nullopt;
	}
	if (m_open_batch == nullptr) {
		const auto block = AllocateBlock();
		if (!block) {
			return std::nullopt;
		}
		m_open_batch = std::make_shared<Batch>();
		m_open_batch->blocks.push_back(*block);
	}
	auto           batch       = m_open_batch;
	const uint32_t global_slot = 1u + batch->count;
	const uint32_t block_pos   = global_slot / BlockQueries;
	const uint32_t query       = global_slot % BlockQueries;
	if (block_pos == batch->blocks.size()) {
		const auto block = AllocateBlock();
		if (!block) {
			return std::nullopt;
		}
		batch->blocks.push_back(*block);
	}
	vk::QueryPool pool = nullptr;
	{
		Common::ScopedLock lock(m_pool_mutex);
		pool = m_pools[batch->blocks[block_pos]];
	}
	command.Custom([pool, query](vk::CommandBuffer buffer) {
		buffer.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, pool, query);
	});
	const uint32_t index = batch->count++;
	return RecordHandle {std::move(batch), index};
}

void ClockTimestamps::FinishBatch(const CommandRecorder& command) {
	auto          batch = std::move(m_open_batch);
	vk::QueryPool pool  = nullptr;
	{
		Common::ScopedLock lock(m_pool_mutex);
		pool = m_pools[batch->blocks[0]];
	}
	command.Custom([pool](vk::CommandBuffer buffer) {
		buffer.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, pool, 0);
	});
	batch->submitted.store(true, std::memory_order_release);
}

uint64_t ClockTimestamps::UnwrapGpuTick(uint64_t raw) noexcept {
	raw &= m_timestamp_mask;
	if (!m_has_last_raw) {
		m_has_last_raw = true;
		m_last_raw     = raw;
		return m_accum_gpu_ticks;
	}
	const uint64_t delta = (raw - m_last_raw) & m_timestamp_mask;
	if (delta <= (m_timestamp_mask >> 1u)) {
		m_accum_gpu_ticks += delta;
		m_last_raw = raw;
	}
	return m_accum_gpu_ticks;
}

uint64_t ClockTimestamps::ScaleGpuToRef(uint64_t gpu_ticks) const noexcept {
	return static_cast<uint64_t>(static_cast<double>(gpu_ticks) * m_gpu_to_ref_scale);
}

uint64_t ClockTimestamps::FallbackNowLocked() {
	const uint64_t ref_now = Sync::ReadReferenceClock();
	const uint64_t value   = std::max<uint64_t>(std::max(ref_now, m_last_clock), 1u);
	m_last_clock           = value;
	return value;
}

uint64_t ClockTimestamps::FallbackNow() {
	Common::ScopedLock lock(m_clock_mutex);
	return FallbackNowLocked();
}

uint64_t ClockTimestamps::Resolve(Batch& batch, uint32_t index) {
	if (!batch.submitted.load(std::memory_order_acquire)) {
		return FallbackNow();
	}
	if (!batch.resolved) {
		batch.resolved             = true;
		const uint64_t ref_now     = Sync::ReadReferenceClock();
		const uint32_t total_slots = 1u + batch.count;
		std::vector<vk::QueryPool> pools;
		pools.reserve(batch.blocks.size());
		{
			Common::ScopedLock lock(m_pool_mutex);
			for (const auto block: batch.blocks) {
				pools.push_back(m_pools[block]);
			}
		}
		std::vector<uint64_t> raw(total_slots, 0);
		bool                  ok = true;
		for (size_t bi = 0; bi < pools.size(); ++bi) {
			const uint32_t first  = static_cast<uint32_t>(bi) * BlockQueries;
			const uint32_t count  = std::min(BlockQueries, total_slots - first);
			const auto     result = m_device.getQueryPoolResults(
                pools[bi], 0, count, static_cast<size_t>(count) * sizeof(uint64_t), raw.data() + first,
                sizeof(uint64_t), vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
			if (result != vk::Result::eSuccess) {
				ok = false;
			}
			m_device.resetQueryPool(pools[bi], 0, BlockQueries);
		}
		{
			Common::ScopedLock lock(m_pool_mutex);
			for (const auto block: batch.blocks) {
				m_free_blocks.push_back(block);
			}
			batch.blocks.clear();
		}
		batch.clocks.resize(batch.count);
		Common::ScopedLock clock_lock(m_clock_mutex);
		if (!ok || batch.count == 0) {
			const uint64_t fallback = FallbackNowLocked();
			std::fill(batch.clocks.begin(), batch.clocks.end(), fallback);
		} else {
			std::vector<uint64_t> gpu_refs(batch.count);
			for (uint32_t i = 0; i < batch.count; ++i) {
				gpu_refs[i] = ScaleGpuToRef(UnwrapGpuTick(raw[1u + i]));
			}
			const uint64_t gpu_ref_anchor = ScaleGpuToRef(UnwrapGpuTick(raw[0]));
			if (!m_calibrated) {
				m_calibrated   = true;
				m_base_gpu_ref = gpu_ref_anchor;
				m_base_ref     = ref_now;
				for (uint32_t i = 0; i < batch.count; ++i) {
					const uint64_t before = gpu_ref_anchor > gpu_refs[i] ? gpu_ref_anchor - gpu_refs[i] : 0;
					uint64_t       value  = ref_now > before ? ref_now - before : 1u;
					value                 = std::max<uint64_t>(std::max(value, m_last_clock), 1u);
					batch.clocks[i]       = value;
					m_last_clock          = value;
				}
			} else {
				const uint64_t pred_anchor = m_base_ref + (gpu_ref_anchor - m_base_gpu_ref);
				if (pred_anchor > ref_now) {
					const uint64_t excess     = pred_anchor - ref_now;
					const uint64_t pred_first = m_base_ref + (gpu_refs[0] - m_base_gpu_ref);
					const uint64_t headroom   = pred_first > m_last_clock ? pred_first - m_last_clock : 0;
					m_base_ref -= std::min(excess, std::min(headroom, m_base_ref));
					m_drift_samples = 0;
					m_drift_min_lag = std::numeric_limits<uint64_t>::max();
				} else {
					const uint64_t lag = ref_now - pred_anchor;
					m_drift_min_lag    = std::min(m_drift_min_lag, lag);
					if (++m_drift_samples >= 64u) {
						m_base_ref += m_drift_min_lag;
						m_drift_samples = 0;
						m_drift_min_lag = std::numeric_limits<uint64_t>::max();
					}
				}
				for (uint32_t i = 0; i < batch.count; ++i) {
					uint64_t value  = m_base_ref + (gpu_refs[i] - m_base_gpu_ref);
					value           = std::max<uint64_t>(std::max(value, m_last_clock), 1u);
					batch.clocks[i] = value;
					m_last_clock    = value;
				}
			}
		}
	}
	return batch.clocks[index];
}

}
