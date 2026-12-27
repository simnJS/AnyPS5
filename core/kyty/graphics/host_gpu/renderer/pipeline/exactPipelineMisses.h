#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <unordered_map>
#include <unordered_set>

namespace Libs::Graphics {

class ExactPipelineMisses {
public:
	[[nodiscard]] static uint64_t Key(uint64_t pixel_hash, std::span<const uint64_t> vertex_hashes) noexcept {
		uint64_t key = Mix(0x9e3779b97f4a7c15ull ^ vertex_hashes.size(), pixel_hash);
		for (const auto hash: vertex_hashes) {
			key = Mix(key, hash);
		}
		return key;
	}

	[[nodiscard]] uint64_t Generation() const noexcept { return m_generation.load(std::memory_order_acquire); }

	[[nodiscard]] bool Empty() const noexcept { return m_count.load(std::memory_order_acquire) == 0; }

	[[nodiscard]] size_t Size() const noexcept { return m_count.load(std::memory_order_acquire); }

	[[nodiscard]] bool Known(uint64_t key) const {
		if (Empty()) {
			return false;
		}
		const auto           generation = Generation();
		const std::lock_guard lock(m_mutex);
		const auto           found = m_misses.find(key);
		return found != m_misses.end() && found->second == generation;
	}

	void NoteExactPair(uint64_t key) {
		const std::lock_guard lock(m_mutex);
		m_exact_pairs.insert(key);
		if (m_misses.erase(key) != 0) {
			m_count.store(m_misses.size(), std::memory_order_release);
		}
	}

	void Record(uint64_t key, uint64_t generation) {
		const std::lock_guard lock(m_mutex);
		if (m_exact_pairs.contains(key)) {
			return;
		}
		m_misses.insert_or_assign(key, generation);
		m_count.store(m_misses.size(), std::memory_order_release);
	}

	void Invalidate() noexcept { m_generation.fetch_add(1, std::memory_order_acq_rel); }

	void Clear() {
		const std::lock_guard lock(m_mutex);
		m_misses.clear();
		m_exact_pairs.clear();
		m_count.store(0, std::memory_order_release);
		m_generation.fetch_add(1, std::memory_order_acq_rel);
	}

private:
	[[nodiscard]] static uint64_t Mix(uint64_t seed, uint64_t value) noexcept {
		uint64_t mixed = (seed ^ value) * 0xff51afd7ed558ccdull;
		mixed ^= mixed >> 33u;
		mixed *= 0xc4ceb9fe1a85ec53ull;
		return mixed ^ (mixed >> 29u);
	}

	mutable std::mutex                     m_mutex;
	std::unordered_map<uint64_t, uint64_t> m_misses;
	std::unordered_set<uint64_t>           m_exact_pairs;
	std::atomic<size_t>                    m_count {0};
	std::atomic<uint64_t>                  m_generation {0};
};

}
