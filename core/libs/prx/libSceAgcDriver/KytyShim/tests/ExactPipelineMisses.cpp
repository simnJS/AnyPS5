#include "graphics/host_gpu/renderer/pipeline/exactPipelineMisses.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <thread>
#include <vector>

namespace {

using Libs::Graphics::ExactPipelineMisses;

int g_failures = 0;

void Check(bool value, const char* what) {
	if (value) return;
	std::fprintf(stderr, "kyty_shim_exact_pipeline_misses: FAILED: %s\n", what);
	g_failures++;
}

struct Draws {
	ExactPipelineMisses& misses;
	bool                 exact_pipeline_ready = false;
	uint32_t             exact_resolves       = 0;
	uint32_t             probes               = 0;
	uint32_t             exact_served         = 0;
	uint32_t             generic_served       = 0;

	void Draw(uint64_t key) {
		if (misses.Known(key)) {
			generic_served++;
			return;
		}
		exact_resolves++;
		const auto generation = misses.Generation();
		probes++;
		if (exact_pipeline_ready) {
			exact_served++;
			return;
		}
		misses.Record(key, generation);
		generic_served++;
	}
};

void SecondDrawSkipsTheExactProbe() {
	ExactPipelineMisses misses;
	const std::array<uint64_t, 1> vertex {0x1111};
	const auto key = ExactPipelineMisses::Key(0x2222, vertex);
	Draws draws {misses};
	Check(!misses.Known(key), "an empty cache must not report a miss");
	for (int i = 0; i < 100; i++) draws.Draw(key);
	Check(draws.exact_resolves == 1 && draws.probes == 1,
	      "only the first draw of a key may resolve the exact stages and probe the exact pipeline");
	Check(draws.generic_served == 100 && draws.exact_served == 0, "every draw of a missed key must be served generic");
	Check(misses.Size() == 1, "one key must be recorded once");
}

void InsertedExactPipelineFlipsTheDecision() {
	ExactPipelineMisses misses;
	const std::array<uint64_t, 1> vertex {0x3333};
	const auto key = ExactPipelineMisses::Key(0x4444, vertex);
	Draws draws {misses};
	draws.Draw(key);
	draws.Draw(key);
	Check(misses.Known(key), "a recorded miss must be known before any exact pipeline enters the cache");
	draws.exact_pipeline_ready = true;
	misses.Invalidate();
	Check(!misses.Known(key), "an exact pipeline entering the cache must drop the recorded miss");
	for (int i = 0; i < 10; i++) draws.Draw(key);
	Check(draws.probes == 11 && draws.exact_resolves == 11,
	      "after an exact pipeline enters the cache, draws must probe the exact pipeline again");
	Check(draws.exact_served == 10, "once the exact pipeline is ready, the draws must be served exact");
}

void StaleRecordDoesNotHideANewPipeline() {
	ExactPipelineMisses misses;
	const std::array<uint64_t, 1> vertex {0x5555};
	const auto key        = ExactPipelineMisses::Key(0, vertex);
	const auto generation = misses.Generation();
	misses.Invalidate();
	misses.Record(key, generation);
	Check(!misses.Known(key),
	      "a miss observed before an exact pipeline entered the cache must not be trusted after it");
	misses.Record(key, misses.Generation());
	Check(misses.Known(key), "a miss recorded at the current generation must be known");
	misses.Clear();
	Check(misses.Empty() && !misses.Known(key), "a cleared cache must forget every miss");
}

void KeysFollowTheShaderCombination() {
	const std::array<uint64_t, 1> one {0x10};
	const std::array<uint64_t, 3> three {0x10, 0x20, 0x30};
	const std::array<uint64_t, 3> swapped {0x20, 0x10, 0x30};
	const std::array<uint64_t, 1> other {0x11};
	const auto base = ExactPipelineMisses::Key(0x99, one);
	Check(base == ExactPipelineMisses::Key(0x99, one), "the same shader combination must give the same key");
	Check(base != ExactPipelineMisses::Key(0x98, one), "another pixel shader must give another key");
	Check(base != ExactPipelineMisses::Key(0, one), "a draw without a pixel shader must give another key");
	Check(base != ExactPipelineMisses::Key(0x99, other), "another vertex shader must give another key");
	Check(ExactPipelineMisses::Key(0x99, three) != ExactPipelineMisses::Key(0x99, swapped),
	      "the stage order must be part of the key");
	Check(ExactPipelineMisses::Key(0x99, std::span(three).first(1)) != ExactPipelineMisses::Key(0x99, three),
	      "the number of vertex stages must be part of the key");
}

void ConcurrentLookupsStayConsistent() {
	ExactPipelineMisses misses;
	constexpr uint64_t Keys = 512;
	for (uint64_t i = 0; i < Keys; i++) misses.Record(i * 0x9e3779b97f4a7c15ull, misses.Generation());
	std::atomic_bool         stop {false};
	std::atomic<uint64_t>    wrong {0};
	std::vector<std::thread> readers;
	for (int t = 0; t < 6; t++) {
		readers.emplace_back([&] {
			uint64_t i = 0;
			while (!stop.load(std::memory_order_relaxed)) {
				if (misses.Known(0x5bd1e995u + (i++ % Keys) * 2)) wrong.fetch_add(1, std::memory_order_relaxed);
			}
		});
	}
	for (int round = 0; round < 2000; round++) {
		misses.Record(round * 0x9e3779b97f4a7c15ull, misses.Generation());
		if (round % 64 == 0) misses.Invalidate();
	}
	stop.store(true, std::memory_order_relaxed);
	for (auto& reader: readers) reader.join();
	Check(wrong.load() == 0, "a key that was never recorded must never be reported as a miss");
}

void KnownExactPairIsNotPoisonedByOneMiss() {
	ExactPipelineMisses misses;
	const std::array<uint64_t, 1> vertex {0x7777};
	const std::array<uint64_t, 1> other_vertex {0x8888};
	const auto                    exact_key = ExactPipelineMisses::Key(0x6666, vertex);
	const auto                    miss_key  = ExactPipelineMisses::Key(0x6666, other_vertex);
	misses.Record(exact_key, misses.Generation());
	Check(misses.Known(exact_key), "a pair without an exact pipeline must record its miss");
	misses.NoteExactPair(exact_key);
	Check(!misses.Known(exact_key), "noting an exact pipeline must clear any prior miss for that pair");
	misses.Record(exact_key, misses.Generation());
	Check(!misses.Known(exact_key), "a single variant miss must not poison a pair that has an exact pipeline");
	misses.Record(miss_key, misses.Generation());
	Check(misses.Known(miss_key), "a distinct pair without an exact pipeline must still record its miss");
	misses.Clear();
	misses.Record(exact_key, misses.Generation());
	Check(misses.Known(exact_key), "clearing the cache must also clear known exact pairs");
}

}

int main() {
	SecondDrawSkipsTheExactProbe();
	InsertedExactPipelineFlipsTheDecision();
	StaleRecordDoesNotHideANewPipeline();
	KeysFollowTheShaderCombination();
	ConcurrentLookupsStayConsistent();
	KnownExactPairIsNotPoisonedByOneMiss();
	if (g_failures != 0) return 1;
	std::printf("kyty_shim_exact_pipeline_misses: ok\n");
	return 0;
}
