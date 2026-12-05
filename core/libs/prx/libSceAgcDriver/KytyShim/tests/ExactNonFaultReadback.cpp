#include "../src/Faults.hpp"
#include "TestVulkanDevice.h"
#include "common/emulatorConfig.h"
#include "common/threads.h"
#include "common/timer.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/urgentWait.h"
#include "kernel/memory.h"
#include "prx/libkernel/include/Api.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <semaphore>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace Libs::Graphics;

namespace {

constexpr uint32_t WriteDataOpcode    = 0x37u;
constexpr uint32_t WaitRegMem64Opcode = Pm4::IT_WAIT_REG_MEM_64;
constexpr uint32_t DmaDataOpcode      = 0x50u;
constexpr uint32_t PfpSyncMeOpcode    = 0x42u;
constexpr uint32_t IndirectBufOpcode  = 0x3fu;
constexpr uint64_t PageSize           = TRACKER_PAGE_SIZE;

void Require(bool passed, const char* description) {
	if (!passed) {
		throw std::runtime_error(description);
	}
}

template <typename Fn>
struct ScopeExit {
	Fn fn;
	~ScopeExit() { fn(); }
};

template <typename Pred>
bool WaitUntil(Pred&& pred, int timeout_ms) {
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	while (std::chrono::steady_clock::now() < deadline) {
		if (pred()) {
			return true;
		}
		std::this_thread::yield();
	}
	return pred();
}

void AppendWriteData32(std::vector<uint32_t>& cmd, uint64_t address, uint32_t value) {
	cmd.push_back(KYTY_PM4(5, WriteDataOpcode, 0));
	cmd.push_back((5u << 8u) | (1u << 20u));
	cmd.push_back(static_cast<uint32_t>(address & 0xfffffffcu));
	cmd.push_back(static_cast<uint32_t>(address >> 32u));
	cmd.push_back(value);
}

void AppendWaitRegMem64Equal(std::vector<uint32_t>& cmd, uint64_t address, uint64_t reference) {
	cmd.push_back(KYTY_PM4(9, WaitRegMem64Opcode, 0));
	cmd.push_back(0x13u);
	cmd.push_back(static_cast<uint32_t>(address & 0xfffffff8u));
	cmd.push_back(static_cast<uint32_t>(address >> 32u));
	cmd.push_back(static_cast<uint32_t>(reference));
	cmd.push_back(static_cast<uint32_t>(reference >> 32u));
	cmd.push_back(UINT32_MAX);
	cmd.push_back(UINT32_MAX);
	cmd.push_back(0u);
}

void AppendDmaFill(std::vector<uint32_t>& cmd, uint64_t dst, uint32_t pattern, uint32_t bytes) {
	cmd.push_back(KYTY_PM4(7, DmaDataOpcode, 0));
	cmd.push_back((2u << 29u) | (0u << 20u));
	cmd.push_back(pattern);
	cmd.push_back(0u);
	cmd.push_back(static_cast<uint32_t>(dst));
	cmd.push_back(static_cast<uint32_t>(dst >> 32u));
	cmd.push_back(bytes & 0x3ffffffu);
}

void AppendDmaCopy(std::vector<uint32_t>& cmd, uint64_t dst, uint64_t src, uint32_t bytes) {
	cmd.push_back(KYTY_PM4(7, DmaDataOpcode, 0));
	cmd.push_back((0u << 29u) | (0u << 20u));
	cmd.push_back(static_cast<uint32_t>(src));
	cmd.push_back(static_cast<uint32_t>(src >> 32u));
	cmd.push_back(static_cast<uint32_t>(dst));
	cmd.push_back(static_cast<uint32_t>(dst >> 32u));
	cmd.push_back(bytes & 0x3ffffffu);
}

void AppendPfpSyncMe(std::vector<uint32_t>& cmd) {
	cmd.push_back(KYTY_PM4(2, PfpSyncMeOpcode, 0));
	cmd.push_back(0u);
}

void AppendIndirectBuffer(std::vector<uint32_t>& cmd, uint64_t address, uint32_t dwords) {
	cmd.push_back(KYTY_PM4(4, IndirectBufOpcode, 0));
	cmd.push_back(static_cast<uint32_t>(address & 0xfffffffcu));
	cmd.push_back(static_cast<uint32_t>(address >> 32u));
	cmd.push_back(dwords & 0xfffffu);
}

bool HasBlockedAddress(GuestGpu& gpu, uint64_t target_address) {
	std::array<GuestGpu::BlockedWait, 8> waits {};
	const auto                           count = gpu.BlockedWaits(waits.data(), waits.size());
	for (size_t i = 0; i < count; i++) {
		if (waits[i].address == target_address) {
			return true;
		}
	}
	return false;
}

bool WaitForBlockedAddress(GuestGpu& gpu, uint64_t target_address, int timeout_ms) {
	return WaitUntil([&] { return HasBlockedAddress(gpu, target_address); }, timeout_ms);
}

uint32_t ReadGuestU32(uint64_t address) {
	uint32_t value = 0;
	std::memcpy(&value, reinterpret_cast<const void*>(address), sizeof(value));
	return value;
}

void WriteGuestU32(uint64_t address, uint32_t value) {
	std::memcpy(reinterpret_cast<void*>(address), &value, sizeof(value));
}

void WriteGuestU64(uint64_t address, uint64_t value) {
	std::memcpy(reinterpret_cast<void*>(address), &value, sizeof(value));
}

void StageIndirectBufferWithDma(RenderContext& renderer, uint64_t ib_src, uint64_t ib_dst,
                                const std::vector<uint32_t>& ib_words, bool with_pfp_sync) {
	auto&      gpu   = renderer.GetGpu();
	const auto bytes = static_cast<uint32_t>(ib_words.size() * sizeof(uint32_t));
	std::memcpy(reinterpret_cast<void*>(ib_src), ib_words.data(), bytes);
	gpu.SendCommandSync([&] {
		(void)renderer.GetBufferCache().ObtainRange(ib_dst, bytes, true);
	});
	std::vector<uint32_t> prep;
	AppendDmaCopy(prep, ib_dst, ib_src, bytes);
	if (with_pfp_sync) {
		AppendPfpSyncMe(prep);
	}
	gpu.Submit(prep);
	gpu.WaitForIdle();
	gpu.SendCommandSync([&] { renderer.GetCommandScheduler().Finish(); });
	Require(renderer.GetBufferCache().IsRegionGpuModified(ib_dst, bytes),
	        "staged IB page is not GPU-modified");
}

void TestAdjacentPendingDmaDoesNotDelayNonFaultRead(RenderContext& renderer, uint64_t base_addr) {
	auto&      gpu         = renderer.GetGpu();
	auto&      buffers     = renderer.GetBufferCache();
	const auto ib_src      = base_addr + 0x0000;
	const auto result_addr = base_addr + 0x0100;
	const auto probe_lbl   = base_addr + 0x0140;
	const auto ib_page     = base_addr + 0x10000;
	const auto adj_page    = ib_page + PageSize;

	WriteGuestU32(result_addr, 0u);
	WriteGuestU64(probe_lbl, 0ull);
	WriteGuestU32(adj_page, 0u);

	std::vector<uint32_t> ib_words;
	AppendWriteData32(ib_words, result_addr, 0xC3C31111u);
	StageIndirectBufferWithDma(renderer, ib_src, ib_page, ib_words, true);

	std::binary_semaphore entered {0};
	std::atomic<bool>     gate_open {false};
	std::atomic<bool>     gate_exited {false};

	ScopeExit cleanup {[&] {
		WriteGuestU64(probe_lbl, 1ull);
		gate_open.store(true, std::memory_order_release);
		gpu.WaitForIdle();
	}};

	gpu.SendCommand([&] {
		entered.release();
		while (!gate_open.load(std::memory_order_acquire)) {
			RunUrgentCommandsWhileWaiting();
			std::this_thread::yield();
		}
		gate_exited.store(true, std::memory_order_release);
	});
	Require(entered.try_acquire_for(std::chrono::seconds(5)), "executor did not enter gate");

	std::vector<uint32_t> cmd;
	AppendDmaFill(cmd, adj_page, 0xAD7ACE01u, 64u);
	AppendIndirectBuffer(cmd, ib_page, static_cast<uint32_t>(ib_words.size()));
	AppendWaitRegMem64Equal(cmd, probe_lbl, 1ull);
	gpu.Submit(cmd);

	const bool cp_reached_probe_while_gated = WaitForBlockedAddress(gpu, probe_lbl, 1500);
	const bool gate_still_held              = !gate_exited.load(std::memory_order_acquire);

	WriteGuestU64(probe_lbl, 1ull);
	gate_open.store(true, std::memory_order_release);
	gpu.WaitForIdle();

	buffers.ReadMemory(adj_page, 64u, false, false);

	Require(cp_reached_probe_while_gated && gate_still_held,
	        "explicit non-fault ordered readback stalled behind unrelated adjacent DMA write");
	Require(ReadGuestU32(result_addr) == 0xC3C31111u, "explicit non-fault IB result mismatch");
	Require(ReadGuestU32(adj_page) == 0xAD7ACE01u, "adjacent DMA write did not complete cleanly");
}

void TestOverlappingPendingDmaStillSynchronizes(RenderContext& renderer, uint64_t base_addr) {
	auto&      gpu         = renderer.GetGpu();
	const auto ib_src_old  = base_addr + 0x0200;
	const auto ib_src_new  = base_addr + 0x0300;
	const auto result_addr = base_addr + 0x0400;
	const auto probe_lbl   = base_addr + 0x0440;
	const auto ib_page     = base_addr + 0x20000;

	WriteGuestU32(result_addr, 0u);
	WriteGuestU64(probe_lbl, 0ull);

	std::vector<uint32_t> ib_old;
	AppendWriteData32(ib_old, result_addr, 0xDEAD0001u);
	std::vector<uint32_t> ib_new;
	AppendWriteData32(ib_new, result_addr, 0xBEEF0002u);
	const auto bytes = static_cast<uint32_t>(ib_new.size() * sizeof(uint32_t));
	std::memcpy(reinterpret_cast<void*>(ib_src_new), ib_new.data(), bytes);

	StageIndirectBufferWithDma(renderer, ib_src_old, ib_page, ib_old, true);

	std::binary_semaphore entered {0};
	std::atomic<bool>     gate_open {false};

	ScopeExit cleanup {[&] {
		WriteGuestU64(probe_lbl, 1ull);
		gate_open.store(true, std::memory_order_release);
		gpu.WaitForIdle();
	}};

	gpu.SendCommand([&] {
		entered.release();
		while (!gate_open.load(std::memory_order_acquire)) {
			RunUrgentCommandsWhileWaiting();
			std::this_thread::yield();
		}
	});
	Require(entered.try_acquire_for(std::chrono::seconds(5)), "overlap executor did not enter gate");

	std::vector<uint32_t> cmd;
	AppendDmaCopy(cmd, ib_page, ib_src_new, bytes);
	AppendIndirectBuffer(cmd, ib_page, static_cast<uint32_t>(ib_new.size()));
	AppendWaitRegMem64Equal(cmd, probe_lbl, 1ull);
	gpu.Submit(cmd);

	const bool bypassed_while_gated = WaitForBlockedAddress(gpu, probe_lbl, 150);
	gate_open.store(true, std::memory_order_release);
	const bool reached_after_release = WaitForBlockedAddress(gpu, probe_lbl, 5000);
	WriteGuestU64(probe_lbl, 1ull);
	gpu.WaitForIdle();

	Require(!bypassed_while_gated, "overlapping pending DMA write was bypassed");
	Require(reached_after_release, "overlapping pending DMA readback did not complete after release");
	Require(ReadGuestU32(result_addr) == 0xBEEF0002u,
	        "overlapping pending DMA readback returned stale IB bytes");
}

void TestCommandProcessorFaultDoesNotReadAhead(RenderContext& renderer, uint64_t base_addr) {
	auto&      gpu         = renderer.GetGpu();
	auto&      buffers     = renderer.GetBufferCache();
	const auto ib_src      = base_addr + 0x0500;
	const auto result_addr = base_addr + 0x0580;
	const auto probe_lbl   = base_addr + 0x05c0;
	const auto fault_page  = base_addr + 0x30000;
	const auto adj_page    = fault_page + PageSize;

	WriteGuestU32(result_addr, 0u);
	WriteGuestU64(probe_lbl, 0ull);
	WriteGuestU32(adj_page, 0u);

	std::vector<uint32_t> ib_words;
	AppendWriteData32(ib_words, result_addr, 0xFA017E77u);
	StageIndirectBufferWithDma(renderer, ib_src, fault_page, ib_words, false);

	std::binary_semaphore entered {0};
	std::atomic<bool>     gate_open {false};

	ScopeExit cleanup {[&] {
		WriteGuestU64(probe_lbl, 1ull);
		gate_open.store(true, std::memory_order_release);
		gpu.WaitForIdle();
	}};

	gpu.SendCommand([&] {
		entered.release();
		while (!gate_open.load(std::memory_order_acquire)) {
			RunUrgentCommandsWhileWaiting();
			std::this_thread::yield();
		}
	});
	Require(entered.try_acquire_for(std::chrono::seconds(5)), "fault executor did not enter gate");

	std::vector<uint32_t> cmd;
	AppendDmaFill(cmd, adj_page, 0xFA017AD7u, 64u);
	AppendIndirectBuffer(cmd, fault_page, static_cast<uint32_t>(ib_words.size()));
	AppendWaitRegMem64Equal(cmd, probe_lbl, 1ull);
	gpu.Submit(cmd);

	const bool reached_while_gated = WaitForBlockedAddress(gpu, probe_lbl, 1500);
	gate_open.store(true, std::memory_order_release);
	WriteGuestU64(probe_lbl, 1ull);
	gpu.WaitForIdle();

	buffers.ReadMemory(adj_page, 64u, false, false);

	Require(reached_while_gated, "command processor fault stalled behind an unrelated adjacent DMA write");
	Require(ReadGuestU32(result_addr) == 0xFA017E77u, "guest-fault IB result mismatch");
	Require(ReadGuestU32(adj_page) == 0xFA017AD7u, "guest-fault adjacent DMA write mismatch");
}

void TestCrossPageBoundaryRead(RenderContext& renderer, uint64_t base_addr) {
	auto&      gpu         = renderer.GetGpu();
	auto&      buffers     = renderer.GetBufferCache();
	const auto ib_src      = base_addr + 0x0600;
	const auto result_addr = base_addr + 0x0680;
	const auto probe_lbl   = base_addr + 0x06c0;
	const auto page_a      = base_addr + 0x50000;
	const auto cross_ib    = page_a + PageSize - 8u;
	const auto adj_after   = page_a + 2u * PageSize;

	WriteGuestU32(result_addr, 0u);
	WriteGuestU64(probe_lbl, 0ull);
	WriteGuestU32(adj_after, 0u);

	std::vector<uint32_t> ib_words;
	AppendWriteData32(ib_words, result_addr, 0xB00DA711u);
	StageIndirectBufferWithDma(renderer, ib_src, cross_ib, ib_words, true);

	std::binary_semaphore entered {0};
	std::atomic<bool>     gate_open {false};
	std::atomic<bool>     gate_exited {false};

	ScopeExit cleanup {[&] {
		WriteGuestU64(probe_lbl, 1ull);
		gate_open.store(true, std::memory_order_release);
		gpu.WaitForIdle();
	}};

	gpu.SendCommand([&] {
		entered.release();
		while (!gate_open.load(std::memory_order_acquire)) {
			RunUrgentCommandsWhileWaiting();
			std::this_thread::yield();
		}
		gate_exited.store(true, std::memory_order_release);
	});
	Require(entered.try_acquire_for(std::chrono::seconds(5)), "cross-page executor did not enter gate");

	std::vector<uint32_t> cmd;
	AppendDmaFill(cmd, adj_after, 0xC7055AD7u, 64u);
	AppendIndirectBuffer(cmd, cross_ib, static_cast<uint32_t>(ib_words.size()));
	AppendWaitRegMem64Equal(cmd, probe_lbl, 1ull);
	gpu.Submit(cmd);

	const bool cp_reached_probe_while_gated = WaitForBlockedAddress(gpu, probe_lbl, 1500);
	const bool gate_still_held              = !gate_exited.load(std::memory_order_acquire);

	WriteGuestU64(probe_lbl, 1ull);
	gate_open.store(true, std::memory_order_release);
	gpu.WaitForIdle();

	buffers.ReadMemory(adj_after, 64u, false, false);

	Require(cp_reached_probe_while_gated && gate_still_held,
	        "cross-page explicit read stalled behind adjacent post-boundary DMA write");
	Require(ReadGuestU32(result_addr) == 0xB00DA711u, "cross-page IB result mismatch");
	Require(ReadGuestU32(adj_after) == 0xC7055AD7u, "post-boundary DMA write mismatch");
}

void TestCrossQueueOverlappingProducerSynchronizes(RenderContext& renderer, uint64_t base_addr) {
	auto&      gpu         = renderer.GetGpu();
	const auto ib_src_old  = base_addr + 0x0700;
	const auto ib_src_new  = base_addr + 0x0780;
	const auto result_addr = base_addr + 0x0800;
	const auto stage_lbl   = base_addr + 0x0840;
	const auto probe_lbl   = base_addr + 0x0880;
	const auto ib_page     = base_addr + 0x60000;

	WriteGuestU32(result_addr, 0u);
	WriteGuestU64(stage_lbl, 0ull);
	WriteGuestU64(probe_lbl, 0ull);

	std::vector<uint32_t> ib_old;
	AppendWriteData32(ib_old, result_addr, 0x11110000u);
	std::vector<uint32_t> ib_new;
	AppendWriteData32(ib_new, result_addr, 0xC0C07777u);
	const auto bytes = static_cast<uint32_t>(ib_new.size() * sizeof(uint32_t));
	std::memcpy(reinterpret_cast<void*>(ib_src_new), ib_new.data(), bytes);

	StageIndirectBufferWithDma(renderer, ib_src_old, ib_page, ib_old, true);

	std::binary_semaphore entered {0};
	std::atomic<bool>     gate_open {false};

	ScopeExit cleanup {[&] {
		WriteGuestU64(stage_lbl, 1ull);
		WriteGuestU64(probe_lbl, 1ull);
		gate_open.store(true, std::memory_order_release);
		gpu.WaitForIdle();
	}};

	gpu.SendCommand([&] {
		entered.release();
		while (!gate_open.load(std::memory_order_acquire)) {
			RunUrgentCommandsWhileWaiting();
			std::this_thread::yield();
		}
	});
	Require(entered.try_acquire_for(std::chrono::seconds(5)), "cross-queue executor did not enter gate");

	std::vector<uint32_t> compute_cmd;
	AppendDmaCopy(compute_cmd, ib_page, ib_src_new, bytes);
	AppendWaitRegMem64Equal(compute_cmd, stage_lbl, 1ull);
	gpu.SubmitCompute(0x20, compute_cmd);

	Require(WaitForBlockedAddress(gpu, stage_lbl, 5000),
	        "compute queue did not emit overlapping DMA before staging wait");

	std::vector<uint32_t> gfx_cmd;
	AppendIndirectBuffer(gfx_cmd, ib_page, static_cast<uint32_t>(ib_new.size()));
	AppendWaitRegMem64Equal(gfx_cmd, probe_lbl, 1ull);
	gpu.Submit(gfx_cmd);

	const bool bypassed_while_gated = WaitForBlockedAddress(gpu, probe_lbl, 150);
	gate_open.store(true, std::memory_order_release);
	WriteGuestU64(stage_lbl, 1ull);
	const bool reached_after_release = WaitForBlockedAddress(gpu, probe_lbl, 5000);
	WriteGuestU64(probe_lbl, 1ull);
	gpu.WaitForIdle();

	Require(!bypassed_while_gated, "graphics readback bypassed cross-queue overlapping DMA producer");
	Require(reached_after_release, "cross-queue overlapping readback did not complete");
	Require(ReadGuestU32(result_addr) == 0xC0C07777u,
	        "cross-queue overlapping producer returned stale IB bytes");
}

void TestRemapAndPartialPageOverlap(RenderContext& renderer, uint64_t base_addr) {
	auto&      gpu         = renderer.GetGpu();
	const auto ib_src_a    = base_addr + 0x0900;
	const auto ib_src_b    = base_addr + 0x0980;
	const auto result_addr = base_addr + 0x0a00;
	const auto probe_lbl   = base_addr + 0x0a40;
	const auto remap_page  = base_addr + 0x70000;

	WriteGuestU32(result_addr, 0u);
	WriteGuestU64(probe_lbl, 0ull);

	std::vector<uint32_t> ib_a;
	AppendWriteData32(ib_a, result_addr, 0xAAAA1111u);
	StageIndirectBufferWithDma(renderer, ib_src_a, remap_page, ib_a, true);

	std::vector<uint32_t> run_a;
	AppendIndirectBuffer(run_a, remap_page, static_cast<uint32_t>(ib_a.size()));
	gpu.Submit(run_a);
	gpu.WaitForIdle();
	Require(ReadGuestU32(result_addr) == 0xAAAA1111u, "initial remappable IB result mismatch");

	renderer.UnmapMemory(remap_page, 2u * PageSize);

	std::vector<uint32_t> ib_b;
	AppendWriteData32(ib_b, result_addr, 0xBBBB2222u);
	StageIndirectBufferWithDma(renderer, ib_src_b, remap_page, ib_b, true);

	std::binary_semaphore entered {0};
	std::atomic<bool>     gate_open {false};

	ScopeExit cleanup {[&] {
		WriteGuestU64(probe_lbl, 1ull);
		gate_open.store(true, std::memory_order_release);
		gpu.WaitForIdle();
	}};

	gpu.SendCommand([&] {
		entered.release();
		while (!gate_open.load(std::memory_order_acquire)) {
			RunUrgentCommandsWhileWaiting();
			std::this_thread::yield();
		}
	});
	Require(entered.try_acquire_for(std::chrono::seconds(5)), "remap executor did not enter gate");

	std::vector<uint32_t> cmd;
	AppendDmaFill(cmd, remap_page + 0x080u, 0x5A5A5A5Au, 64u);
	AppendIndirectBuffer(cmd, remap_page, static_cast<uint32_t>(ib_b.size()));
	AppendWaitRegMem64Equal(cmd, probe_lbl, 1ull);
	gpu.Submit(cmd);

	const bool bypassed_same_page = WaitForBlockedAddress(gpu, probe_lbl, 150);
	gate_open.store(true, std::memory_order_release);
	const bool reached_after_release = WaitForBlockedAddress(gpu, probe_lbl, 5000);
	WriteGuestU64(probe_lbl, 1ull);
	gpu.WaitForIdle();

	Require(!bypassed_same_page, "same-page partial-overlap DMA write was bypassed");
	Require(reached_after_release, "remapped partial-overlap readback did not complete");
	Require(ReadGuestU32(result_addr) == 0xBBBB2222u, "remapped range returned stale IB bytes");
}

void TestCommandProcessorFaultCoalescesForwardPagesUntilPendingWrite(RenderContext& renderer, uint64_t base_addr) {
	auto&      gpu         = renderer.GetGpu();
	auto&      buffers     = renderer.GetBufferCache();
	const auto ib_src      = base_addr + 0x0b00;
	const auto result_addr = base_addr + 0x0b80;
	const auto probe_lbl   = base_addr + 0x0bc0;
	const auto p0          = base_addr + 0x80000;
	const auto p1          = p0 + PageSize;
	const auto p2          = p0 + 2u * PageSize;
	const auto p3          = p0 + 3u * PageSize;

	WriteGuestU32(result_addr, 0u);
	WriteGuestU64(probe_lbl, 0ull);
	for (const auto page: {p0, p1, p2, p3}) {
		WriteGuestU32(page, 0u);
	}

	std::vector<uint32_t> ib_words;
	AppendWriteData32(ib_words, result_addr, 0xC0A1E5C0u);
	const auto bytes = static_cast<uint32_t>(ib_words.size() * sizeof(uint32_t));
	std::memcpy(reinterpret_cast<void*>(ib_src), ib_words.data(), bytes);

	gpu.SendCommandSync([&] {
		(void)buffers.ObtainRange(p0, 4u * PageSize, true);
	});
	std::vector<uint32_t> prep;
	AppendDmaCopy(prep, p0, ib_src, bytes);
	AppendDmaFill(prep, p1, 0x11223344u, 64u);
	AppendDmaFill(prep, p2, 0x55667788u, 64u);
	AppendDmaFill(prep, p3, 0xDDEEFF00u, 64u);
	gpu.Submit(prep);
	gpu.WaitForIdle();
	gpu.SendCommandSync([&] { renderer.GetCommandScheduler().Finish(); });
	for (const auto page: {p0, p1, p2, p3}) {
		Require(buffers.IsRegionGpuModified(page, PageSize), "staged forward page is not GPU-modified");
	}

	std::binary_semaphore entered {0};
	std::atomic<bool>     gate_open {false};
	std::atomic<bool>     gate_exited {false};

	ScopeExit cleanup {[&] {
		WriteGuestU64(probe_lbl, 1ull);
		gate_open.store(true, std::memory_order_release);
		gpu.WaitForIdle();
	}};

	gpu.SendCommand([&] {
		entered.release();
		while (!gate_open.load(std::memory_order_acquire)) {
			RunUrgentCommandsWhileWaiting();
			std::this_thread::yield();
		}
		gate_exited.store(true, std::memory_order_release);
	});
	Require(entered.try_acquire_for(std::chrono::seconds(5)), "coalesce executor did not enter gate");

	std::vector<uint32_t> cmd;
	AppendDmaFill(cmd, p2, 0x99AABBCCu, 64u);
	AppendIndirectBuffer(cmd, p0, static_cast<uint32_t>(ib_words.size()));
	AppendWaitRegMem64Equal(cmd, probe_lbl, 1ull);
	gpu.Submit(cmd);

	const bool reached_while_gated = WaitForBlockedAddress(gpu, probe_lbl, 1500);
	const bool gate_still_held     = !gate_exited.load(std::memory_order_acquire);
	Require(reached_while_gated && gate_still_held,
	        "CP fault stalled or gate did not hold before verifying forward coalescing");
	gpu.SendUrgentCommandSync([] {}, false);

	const bool p0_dirty = buffers.IsRegionGpuModified(p0, PageSize);
	const bool p1_dirty = buffers.IsRegionGpuModified(p1, PageSize);
	const bool p2_dirty = buffers.IsRegionGpuModified(p2, PageSize);
	const bool p3_dirty = buffers.IsRegionGpuModified(p3, PageSize);
	Require(!p0_dirty, "faulting page p0 remained GPU-dirty after CP readback");
	Require(!p1_dirty, "adjacent submitted page p1 was not coalesced by CP read-ahead");
	Require(p2_dirty, "pending-write page p2 was unexpectedly read ahead across UnorderedForwardLimit");
	Require(p3_dirty, "page p3 beyond pending-write limit was unexpectedly read ahead");
	Require(ReadGuestU32(p1) == 0x11223344u, "coalesced page p1 did not publish exact GPU data");

	gate_open.store(true, std::memory_order_release);
	WriteGuestU64(probe_lbl, 1ull);
	gpu.WaitForIdle();

	Require(ReadGuestU32(result_addr) == 0xC0A1E5C0u, "coalesced IB execution result mismatch");
	buffers.ReadMemory(p2, 64u, false, false);
	buffers.ReadMemory(p3, 64u, false, false);
	Require(ReadGuestU32(p2) == 0x99AABBCCu, "pending-write page p2 did not retain newer DMA fill");
	Require(ReadGuestU32(p3) == 0xDDEEFF00u, "trailing page p3 data mismatch");
}

void PrintStats(const char* name, std::vector<double> samples, int ok, int extra_a, int extra_b) {
	double total = 0.0;
	for (double v : samples) {
		total += v;
	}
	std::sort(samples.begin(), samples.end());
	auto pct = [&](double p) {
		return samples[static_cast<size_t>(p * static_cast<double>(samples.size() - 1))];
	};
	std::printf(
	    "BENCH %s count=%zu ok=%d avoided=%d retained=%d total_ms=%.3f median_ms=%.3f p95_ms=%.3f p99_ms=%.3f max_ms=%.3f\n",
	    name, samples.size(), ok, extra_a, extra_b, total, pct(0.50), pct(0.95), pct(0.99), samples.back());
}

void RunBench(GraphicContext& graphics) {
	constexpr uint64_t GuestBytes = 0x100000;
	void*              guest      = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, GuestBytes, 0x03, 0) == 0 && guest != nullptr,
	        "could not map guest memory for benchmark");
	std::memset(guest, 0, GuestBytes);
	const auto base_addr = reinterpret_cast<uint64_t>(guest);

	RenderContext renderer(graphics);
	renderer.InitializeGpu(nullptr);
	Libs::LibKernel::Memory::InstallGpuResources(&renderer);
	KytyShim::InstallFaultChain();
	ScopeExit cleanup {[&] {
		renderer.GetGpu().WaitForIdle();
		renderer.UnmapMemory(base_addr, GuestBytes);
		KytyShim::RemoveFaultChain();
		Libs::LibKernel::Memory::InstallGpuResources(nullptr);
		renderer.ShutdownGpu();
		(void)sceKernelMunmap(base_addr, GuestBytes);
	}};

	auto& gpu = renderer.GetGpu();
	Require(gpu.Pipelined(), "benchmark requires KYTY_GPU_PIPELINE=1");

	constexpr int Iterations = 100;
	constexpr int SlowMs     = 10;

	{
		const auto ib_src      = base_addr + 0x0000;
		const auto result_addr = base_addr + 0x0100;
		const auto probe_lbl   = base_addr + 0x0140;
		const auto ib_page     = base_addr + 0x10000;
		const auto adj_page    = ib_page + PageSize;

		std::vector<double> samples;
		samples.reserve(Iterations);
		int ok      = 0;
		int avoided = 0;

		for (int it = 0; it < Iterations; it++) {
			const uint32_t expected = 0xC3000000u + static_cast<uint32_t>(it);
			WriteGuestU32(result_addr, 0u);
			WriteGuestU64(probe_lbl, 0ull);

			std::vector<uint32_t> ib_words;
			AppendWriteData32(ib_words, result_addr, expected);
			StageIndirectBufferWithDma(renderer, ib_src, ib_page, ib_words, true);

			std::binary_semaphore entered {0};
			std::atomic<bool>     slow_done {false};

			gpu.SendCommand([&] {
				entered.release();
				const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(SlowMs);
				while (std::chrono::steady_clock::now() < end) {
					RunUrgentCommandsWhileWaiting();
					std::this_thread::yield();
				}
				slow_done.store(true, std::memory_order_release);
			});
			Require(entered.try_acquire_for(std::chrono::seconds(5)), "bench executor did not enter slow op");

			std::vector<uint32_t> cmd;
			AppendDmaFill(cmd, adj_page, 0xAD000000u + static_cast<uint32_t>(it), 64u);
			AppendIndirectBuffer(cmd, ib_page, static_cast<uint32_t>(ib_words.size()));
			AppendWaitRegMem64Equal(cmd, probe_lbl, 1ull);

			const auto t0 = Common::SteadyNs();
			gpu.Submit(cmd);
			const bool reached = WaitForBlockedAddress(gpu, probe_lbl, 2000);
			const auto t1      = Common::SteadyNs();
			const bool before  = !slow_done.load(std::memory_order_acquire);

			WriteGuestU64(probe_lbl, 1ull);
			gpu.WaitForIdle();

			if (reached && ReadGuestU32(result_addr) == expected) {
				ok++;
			}
			if (before) {
				avoided++;
			}
			samples.push_back(static_cast<double>(t1 - t0) / 1e6);
		}
		PrintStats("adj_dma_nonfault", samples, ok, avoided, 0);
	}

	{
		const auto ib_src_old  = base_addr + 0x0200;
		const auto ib_src_new  = base_addr + 0x0300;
		const auto result_addr = base_addr + 0x0400;
		const auto probe_lbl   = base_addr + 0x0440;
		const auto ib_page     = base_addr + 0x20000;

		constexpr int       OverlapIters = 20;
		std::vector<double> samples;
		samples.reserve(OverlapIters);
		int ok       = 0;
		int retained = 0;

		for (int it = 0; it < OverlapIters; it++) {
			const uint32_t old_val = 0x10000000u + static_cast<uint32_t>(it);
			const uint32_t new_val = 0x20000000u + static_cast<uint32_t>(it);
			WriteGuestU32(result_addr, 0u);
			WriteGuestU64(probe_lbl, 0ull);

			std::vector<uint32_t> ib_old;
			AppendWriteData32(ib_old, result_addr, old_val);
			std::vector<uint32_t> ib_new;
			AppendWriteData32(ib_new, result_addr, new_val);
			const auto bytes = static_cast<uint32_t>(ib_new.size() * sizeof(uint32_t));
			std::memcpy(reinterpret_cast<void*>(ib_src_new), ib_new.data(), bytes);

			StageIndirectBufferWithDma(renderer, ib_src_old, ib_page, ib_old, true);

			std::binary_semaphore entered {0};
			std::atomic<bool>     slow_done {false};

			gpu.SendCommand([&] {
				entered.release();
				const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(SlowMs);
				while (std::chrono::steady_clock::now() < end) {
					RunUrgentCommandsWhileWaiting();
					std::this_thread::yield();
				}
				slow_done.store(true, std::memory_order_release);
			});
			Require(entered.try_acquire_for(std::chrono::seconds(5)), "overlap bench did not enter slow op");

			std::vector<uint32_t> cmd;
			AppendDmaCopy(cmd, ib_page, ib_src_new, bytes);
			AppendIndirectBuffer(cmd, ib_page, static_cast<uint32_t>(ib_new.size()));
			AppendWaitRegMem64Equal(cmd, probe_lbl, 1ull);

			const auto t0 = Common::SteadyNs();
			gpu.Submit(cmd);
			const bool reached = WaitForBlockedAddress(gpu, probe_lbl, 2000);
			const auto t1      = Common::SteadyNs();
			const bool waited  = slow_done.load(std::memory_order_acquire);

			WriteGuestU64(probe_lbl, 1ull);
			gpu.WaitForIdle();

			if (reached && ReadGuestU32(result_addr) == new_val) {
				ok++;
			}
			if (waited) {
				retained++;
			}
			samples.push_back(static_cast<double>(t1 - t0) / 1e6);
		}
		PrintStats("overlap_dma_retained", samples, ok, 0, retained);
	}

	{
		const auto ib_src      = base_addr + 0x0500;
		const auto result_addr = base_addr + 0x0580;
		const auto probe_lbl   = base_addr + 0x05c0;
		const auto ib_page     = base_addr + 0x30000;

		std::vector<double> samples;
		samples.reserve(Iterations);
		int ok = 0;

		for (int it = 0; it < Iterations; it++) {
			const uint32_t expected = 0x55000000u + static_cast<uint32_t>(it);
			WriteGuestU32(result_addr, 0u);
			WriteGuestU64(probe_lbl, 0ull);

			std::vector<uint32_t> ib_words;
			AppendWriteData32(ib_words, result_addr, expected);
			StageIndirectBufferWithDma(renderer, ib_src, ib_page, ib_words, true);

			std::vector<uint32_t> cmd;
			AppendIndirectBuffer(cmd, ib_page, static_cast<uint32_t>(ib_words.size()));
			AppendWaitRegMem64Equal(cmd, probe_lbl, 1ull);

			const auto t0 = Common::SteadyNs();
			gpu.Submit(cmd);
			const bool reached = WaitForBlockedAddress(gpu, probe_lbl, 2000);
			const auto t1      = Common::SteadyNs();

			WriteGuestU64(probe_lbl, 1ull);
			gpu.WaitForIdle();

			if (reached && ReadGuestU32(result_addr) == expected) {
				ok++;
			}
			samples.push_back(static_cast<double>(t1 - t0) / 1e6);
		}
		PrintStats("no_contention", samples, ok, 0, 0);
	}
}

void RunRegressionTests(GraphicContext& graphics) {
	constexpr uint64_t GuestBytes = 0x100000;
	void*              guest      = nullptr;
	Require(sceKernelMapFlexibleMemory(&guest, GuestBytes, 0x03, 0) == 0 && guest != nullptr,
	        "could not map guest memory for exact non-fault readback test");
	std::memset(guest, 0, GuestBytes);
	const auto base_addr = reinterpret_cast<uint64_t>(guest);

	RenderContext renderer(graphics);
	renderer.InitializeGpu(nullptr);
	Libs::LibKernel::Memory::InstallGpuResources(&renderer);
	KytyShim::InstallFaultChain();
	ScopeExit cleanup {[&] {
		renderer.GetGpu().WaitForIdle();
		renderer.UnmapMemory(base_addr, GuestBytes);
		KytyShim::RemoveFaultChain();
		Libs::LibKernel::Memory::InstallGpuResources(nullptr);
		renderer.ShutdownGpu();
		(void)sceKernelMunmap(base_addr, GuestBytes);
	}};

	Require(renderer.GetGpu().Pipelined(), "exact non-fault readback test requires KYTY_GPU_PIPELINE=1");

	TestAdjacentPendingDmaDoesNotDelayNonFaultRead(renderer, base_addr);
	TestOverlappingPendingDmaStillSynchronizes(renderer, base_addr);
	TestCommandProcessorFaultDoesNotReadAhead(renderer, base_addr);
	TestCrossPageBoundaryRead(renderer, base_addr);
	TestCrossQueueOverlappingProducerSynchronizes(renderer, base_addr);
	TestRemapAndPartialPageOverlap(renderer, base_addr);
	TestCommandProcessorFaultCoalescesForwardPagesUntilPendingWrite(renderer, base_addr);
}

}

extern "C" int RunKytyExactNonFaultReadbackTest(bool bench) {
	try {
		Common::InitializeThreads();
		Config::Initialize();
		Config::Load(Config::ConfigOptions {});
		KytyShimTests::TestVulkanDevice gpu;
		if (const auto* unavailable = gpu.Initialize(false, true)) {
			const bool required = std::getenv("ANYPS5_REQUIRE_VULKAN") != nullptr;
			std::fprintf(stderr, "kyty_shim_exact_nonfault_readback: %s, no usable Vulkan device (%s)\n",
			             required ? "FAILED" : "skipped", unavailable);
			return required ? 1 : 77;
		}
		Require(gpu.graphics.CreateAllocator(), "could not create the Vulkan allocator");
		if (bench) {
			RunBench(gpu.graphics);
			return 0;
		}
		RunRegressionTests(gpu.graphics);
		std::printf("kyty_shim_exact_nonfault_readback: ok\n");
		return 0;
	} catch (const std::exception& e) {
		std::fprintf(stderr, "kyty_shim_exact_nonfault_readback: FAILED: %s\n", e.what());
		return 1;
	}
}
