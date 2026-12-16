#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CLOCKTIMESTAMPS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CLOCKTIMESTAMPS_H_

#include "common/common.h"
#include "common/threadSafety.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace Libs::Graphics {

class CommandRecorder;
class RenderContext;

class ClockTimestamps {
public:
	static constexpr uint32_t BlockQueries = 512;
	static constexpr uint32_t MaxPools     = 64;

	struct Batch {
		std::vector<uint32_t> blocks;
		std::vector<uint64_t> clocks;
		uint32_t              count = 0;
		std::atomic<bool>     submitted {false};
		bool                  resolved = false;
	};

	struct RecordHandle {
		std::shared_ptr<Batch> batch;
		uint32_t               index = 0;
	};

	explicit ClockTimestamps(RenderContext& context);
	~ClockTimestamps();
	KYTY_CLASS_NO_COPY(ClockTimestamps);

	[[nodiscard]] bool                        Enabled() const noexcept { return m_enabled; }
	[[nodiscard]] std::optional<RecordHandle> Record(const CommandRecorder& command);
	void OnSubmit(const CommandRecorder& command) {
		if (m_open_batch != nullptr) [[unlikely]] {
			FinishBatch(command);
		}
	}
	[[nodiscard]] uint64_t Resolve(Batch& batch, uint32_t index);
	[[nodiscard]] uint64_t FallbackNow();

private:
	[[nodiscard]] std::optional<uint32_t> AllocateBlock();
	void                                  FinishBatch(const CommandRecorder& command);
	[[nodiscard]] uint64_t UnwrapGpuTick(uint64_t raw) noexcept KYTY_REQUIRES(m_clock_mutex);
	[[nodiscard]] uint64_t ScaleGpuToRef(uint64_t gpu_ticks) const noexcept;
	[[nodiscard]] uint64_t FallbackNowLocked() KYTY_REQUIRES(m_clock_mutex);

	vk::Device                 m_device;
	uint64_t                   m_timestamp_mask   = 0;
	double                     m_gpu_to_ref_scale = 0.0;
	bool                       m_enabled          = false;
	Common::AnnotatedMutex     m_pool_mutex;
	std::vector<vk::QueryPool> m_pools       KYTY_GUARDED_BY(m_pool_mutex);
	std::vector<uint32_t>      m_free_blocks KYTY_GUARDED_BY(m_pool_mutex);
	std::shared_ptr<Batch>     m_open_batch;
	Common::AnnotatedMutex     m_clock_mutex;
	bool                       m_has_last_raw    KYTY_GUARDED_BY(m_clock_mutex) = false;
	uint64_t                   m_last_raw        KYTY_GUARDED_BY(m_clock_mutex) = 0;
	uint64_t                   m_accum_gpu_ticks KYTY_GUARDED_BY(m_clock_mutex) = 0;
	bool                       m_calibrated      KYTY_GUARDED_BY(m_clock_mutex) = false;
	uint64_t                   m_base_gpu_ref    KYTY_GUARDED_BY(m_clock_mutex) = 0;
	uint64_t                   m_base_ref        KYTY_GUARDED_BY(m_clock_mutex) = 0;
	uint64_t                   m_last_clock      KYTY_GUARDED_BY(m_clock_mutex) = 0;
	uint32_t                   m_drift_samples   KYTY_GUARDED_BY(m_clock_mutex) = 0;
	uint64_t                   m_drift_min_lag   KYTY_GUARDED_BY(m_clock_mutex) = std::numeric_limits<uint64_t>::max();
};

}

#endif
