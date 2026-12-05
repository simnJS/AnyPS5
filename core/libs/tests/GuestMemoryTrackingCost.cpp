#include "prx/libc/include/GuestArena.hpp"
#include "prx/libc/include/General.hpp"
#include "prx/libkernel/include/Api.hpp"
#include "SceTypes.hpp"
#include <windows.h>
#include <psapi.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr std::uint64_t Seed = 0x9e3779b97f4a7c15ULL;
constexpr std::size_t HostPage = 0x1000;
constexpr std::size_t GuestPage = 0x4000;
constexpr std::size_t TrackedPages = 2048;
constexpr std::size_t TrackedBytes = TrackedPages * HostPage;
constexpr std::size_t RunPages = 64;
constexpr std::size_t HostWriteBytes = 256;
constexpr std::size_t DirectBytes = 16 * 1024 * 1024;
constexpr std::size_t DirectAlignment = 2 * 1024 * 1024;
constexpr int CpuRead = 0x1;
constexpr int CpuReadWrite = 0x3;
constexpr int GpuReadWrite = 0x30;

long g_scale = 1;
std::string g_filter;

void Require(bool value, const char* message) {
    if (value) return;
    std::fprintf(stderr, "guest_memory_tracking_cost: FAILED %s\n", message);
    std::fflush(stderr);
    std::abort();
}

std::uint64_t WallNanos() {
    static const std::uint64_t frequency = [] {
        LARGE_INTEGER value{};
        QueryPerformanceFrequency(&value);
        return static_cast<std::uint64_t>(value.QuadPart);
    }();
    LARGE_INTEGER counter{};
    QueryPerformanceCounter(&counter);
    const auto ticks = static_cast<std::uint64_t>(counter.QuadPart);
    return ticks / frequency * 1000000000ULL + ticks % frequency * 1000000000ULL / frequency;
}

std::uint64_t ThreadCycles() {
    ULONG64 cycles = 0;
    QueryThreadCycleTime(GetCurrentThread(), &cycles);
    return cycles;
}

class Meter {
public:
    void Start() {
        wall = WallNanos();
        cycles = ThreadCycles();
    }

    void Stop(std::uint64_t count) {
        used += ThreadCycles() - cycles;
        elapsed += WallNanos() - wall;
        ops += count;
    }

    void Print(const char* name, const char* extra = "") const {
        Require(ops != 0, "a scenario ran no operation");
        std::printf("%-26s wall_ns=%.1f cpu_cyc=%.1f ops=%llu%s\n", name, static_cast<double>(elapsed) / static_cast<double>(ops), static_cast<double>(used) / static_cast<double>(ops), static_cast<unsigned long long>(ops), extra);
        std::fflush(stdout);
    }

private:
    std::uint64_t wall = 0;
    std::uint64_t cycles = 0;
    std::uint64_t elapsed = 0;
    std::uint64_t used = 0;
    std::uint64_t ops = 0;
};

bool Selected(const char* name) {
    return g_filter.empty() || std::strstr(name, g_filter.c_str()) != nullptr;
}

std::uint64_t NextRandom(std::uint64_t& state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

std::vector<std::size_t> ShuffledPages(std::size_t count) {
    std::vector<std::size_t> order(count);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::uint64_t state = Seed;
    for (std::size_t index = count; index > 1; --index) std::swap(order[index - 1], order[NextRandom(state) % index]);
    return order;
}

struct Watch {
    std::uintptr_t begin = 0;
    std::uintptr_t end = 0;
    std::vector<std::uint8_t> written;
    std::uint64_t opened = 0;
};

Watch g_watch;

bool Record(std::uintptr_t address) {
    if (address < g_watch.begin || address >= g_watch.end) return false;
    const auto page = address & ~(HostPage - 1);
    const DWORD lastError = GetLastError();
    DWORD previous = 0;
    const bool opened = VirtualProtect(reinterpret_cast<void*>(page), HostPage, PAGE_READWRITE, &previous) != 0;
    if (opened) {
        GuestArena::GuestArenaNoteHostProtection_nid_no_patch(page, HostPage, true);
        g_watch.written[(page - g_watch.begin) / HostPage] = 1;
        ++g_watch.opened;
    }
    SetLastError(lastError);
    return opened;
}

bool WriteFault(const EXCEPTION_POINTERS* info) {
    const auto* record = info->ExceptionRecord;
    return record->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && record->NumberParameters >= 2 && record->ExceptionInformation[0] == 1 && Record(static_cast<std::uintptr_t>(record->ExceptionInformation[1]));
}

bool ChainedFault(void* pointers) {
    return WriteFault(static_cast<const EXCEPTION_POINTERS*>(pointers));
}

LONG CALLBACK FirstFault(EXCEPTION_POINTERS* info) {
    return WriteFault(info) ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
}

bool PrepareWrite(std::uintptr_t address, std::size_t bytes) {
    const auto first = address & ~(HostPage - 1);
    for (auto page = first; page < address + bytes; page += HostPage) {
        if (!Record(page)) return false;
    }
    return true;
}

void Arm(std::uintptr_t address, std::size_t bytes) {
    GuestArena::GuestArenaNoteHostProtection_nid_no_patch(address, bytes, false);
    DWORD previous = 0;
    Require(VirtualProtect(reinterpret_cast<void*>(address), bytes, PAGE_READONLY, &previous) != 0, "arm a watched range");
}

void Disarm(std::uintptr_t address, std::size_t bytes) {
    DWORD previous = 0;
    Require(VirtualProtect(reinterpret_cast<void*>(address), bytes, PAGE_READWRITE, &previous) != 0, "disarm a watched range");
    GuestArena::GuestArenaNoteHostProtection_nid_no_patch(address, bytes, true);
}

DWORD ProtectionAt(std::uintptr_t address) {
    MEMORY_BASIC_INFORMATION memory{};
    Require(VirtualQuery(reinterpret_cast<const void*>(address), &memory, sizeof(memory)) == sizeof(memory), "query a watched page");
    return memory.Protect & 0xffu;
}

void ResetWatch() {
    std::fill(g_watch.written.begin(), g_watch.written.end(), std::uint8_t{0});
    g_watch.opened = 0;
}

void* MapDirect(std::size_t bytes, int prot, std::int64_t phys, std::size_t alignment) {
    void* address = nullptr;
    Require(sceKernelMapDirectMemory(&address, bytes, prot, 0, phys, alignment) == 0 && address != nullptr, "map direct memory");
    return address;
}

void Unmap(void* address, std::size_t bytes) {
    Require(sceKernelMunmap(reinterpret_cast<std::uint64_t>(address), bytes) == 0, "unmap direct memory");
}

void ProtectToggle(std::uintptr_t base) {
    constexpr const char* name = "protect.page_toggle";
    if (!Selected(name)) return;
    Meter meter;
    for (long round = 0; round < 2 * g_scale; ++round) {
        meter.Start();
        for (std::size_t page = 0; page < TrackedPages; ++page) {
            DWORD previous = 0;
            const auto address = reinterpret_cast<void*>(base + page * HostPage);
            Require(VirtualProtect(address, HostPage, PAGE_READONLY, &previous) != 0 && VirtualProtect(address, HostPage, PAGE_READWRITE, &previous) != 0, "toggle a page");
        }
        meter.Stop(2 * TrackedPages);
    }
    meter.Print(name);
}

void ArmPages(std::uintptr_t base) {
    constexpr const char* name = "watch.arm_page";
    if (!Selected(name)) return;
    Meter meter;
    for (long round = 0; round < 2 * g_scale; ++round) {
        meter.Start();
        for (std::size_t page = 0; page < TrackedPages; ++page) Arm(base + page * HostPage, HostPage);
        meter.Stop(TrackedPages);
        Require(ProtectionAt(base + (TrackedPages - 1) * HostPage) == PAGE_READONLY, "arm every page");
        Disarm(base, TrackedBytes);
    }
    meter.Print(name);
}

void ArmRuns(std::uintptr_t base) {
    constexpr const char* name = "watch.arm_run64";
    if (!Selected(name)) return;
    Meter meter;
    for (long round = 0; round < 8 * g_scale; ++round) {
        meter.Start();
        for (std::size_t page = 0; page < TrackedPages; page += RunPages) Arm(base + page * HostPage, RunPages * HostPage);
        meter.Stop(TrackedPages / RunPages);
        Disarm(base, TrackedBytes);
    }
    meter.Print(name);
}

void Faults(std::uintptr_t base, const char* name, bool first) {
    if (!Selected(name)) return;
    PVOID handler = nullptr;
    if (first) handler = AddVectoredExceptionHandler(1, FirstFault);
    else GuestArena::GuestArenaSetGpuFaultHandler_nid_no_patch(&ChainedFault);
    Require(!first || handler != nullptr, "add the first fault handler");
    const auto order = ShuffledPages(TrackedPages);
    auto* bytes = reinterpret_cast<volatile std::uint8_t*>(base);
    Meter meter;
    for (long round = 0; round < 2 * g_scale; ++round) {
        ResetWatch();
        Arm(base, TrackedBytes);
        const auto value = static_cast<std::uint8_t>(round + 1);
        meter.Start();
        for (const auto page : order) bytes[page * HostPage + (page % 64) * 8] = value;
        meter.Stop(TrackedPages);
        Require(g_watch.opened == TrackedPages, "one fault per watched page");
        for (std::size_t page = 0; page < TrackedPages; ++page) Require(g_watch.written[page] == 1 && bytes[page * HostPage + (page % 64) * 8] == value, "record every written page");
        Require(ProtectionAt(base + order.back() * HostPage) == PAGE_READWRITE, "open a written page");
    }
    if (first) RemoveVectoredExceptionHandler(handler);
    else GuestArena::GuestArenaSetGpuFaultHandler_nid_no_patch(nullptr);
    meter.Print(name);
}

enum class HostWriteCall { Bare, BeginEnd, OpenClose, CopyOut };

void HostWriteOnce(void* target, const std::uint8_t* source, HostWriteCall call) {
    if (call == HostWriteCall::Bare) {
        std::memcpy(target, source, HostWriteBytes);
        return;
    }
    if (call == HostWriteCall::CopyOut) {
        Require(GuestCopyOut_nid_no_patch(target, source, HostWriteBytes), "copy out to guest memory");
        return;
    }
    if (call == HostWriteCall::OpenClose) {
        const GuestArena::HostWrite write(target, HostWriteBytes);
        Require(write.Open(), "open a host write");
        std::memcpy(target, source, HostWriteBytes);
        return;
    }
    Require(GuestArena::GuestArenaBeginHostWrite_nid_postfix(target, HostWriteBytes), "begin a host write");
    std::memcpy(target, source, HostWriteBytes);
    GuestArena::GuestArenaEndHostWrite_nid_postfix(target, HostWriteBytes);
}

void HostWrites(std::uintptr_t base, const char* name, bool watched, HostWriteCall call = HostWriteCall::BeginEnd) {
    if (!Selected(name)) return;
    GuestArena::GuestArenaSetHostWritePreparer_nid_no_patch(&PrepareWrite);
    const auto order = ShuffledPages(TrackedPages);
    std::vector<std::uint8_t> source(HostWriteBytes, 0x5a);
    Meter meter;
    std::uint64_t unlocked = 0;
    for (long round = 0; round < 2 * g_scale; ++round) {
        ResetWatch();
        if (watched) Arm(base, TrackedBytes);
        else Arm(base, HostPage);
        GuestArena::MappingLockCounts before;
        GuestArena::GuestArenaMappingLockCounts_nid_no_patch(&before);
        meter.Start();
        for (const auto page : order) {
            auto* target = reinterpret_cast<void*>(base + page * HostPage + HostPage - HostWriteBytes);
            if (!watched && page == 0) target = reinterpret_cast<void*>(base + TrackedBytes - HostWriteBytes);
            HostWriteOnce(target, source.data(), call);
        }
        meter.Stop(TrackedPages);
        GuestArena::MappingLockCounts after;
        GuestArena::GuestArenaMappingLockCounts_nid_no_patch(&after);
        unlocked += after.unlockedHostWrites - before.unlockedHostWrites;
        Require(g_watch.opened == (watched ? TrackedPages : 0), "prepare exactly the watched host writes");
        Disarm(base, watched ? TrackedBytes : HostPage);
    }
    GuestArena::GuestArenaSetHostWritePreparer_nid_no_patch(nullptr);
    char extra[48];
    std::snprintf(extra, sizeof(extra), " unlocked_pct=%.1f", 100.0 * static_cast<double>(unlocked) / static_cast<double>(2 * g_scale * TrackedPages));
    meter.Print(name, extra);
}

double ResidentPercent(void* address, std::size_t bytes) {
    std::vector<PSAPI_WORKING_SET_EX_INFORMATION> pages(bytes / HostPage);
    for (std::size_t index = 0; index < pages.size(); ++index) pages[index].VirtualAddress = static_cast<std::uint8_t*>(address) + index * HostPage;
    Require(K32QueryWorkingSetEx(GetCurrentProcess(), pages.data(), static_cast<DWORD>(pages.size() * sizeof(pages[0]))) != 0, "query the working set");
    std::size_t valid = 0;
    for (const auto& page : pages) valid += page.VirtualAttributes.Valid;
    return 100.0 * static_cast<double>(valid) / static_cast<double>(pages.size());
}

void MapUnmap(std::int64_t phys, std::size_t bytes, const char* name, long rounds, bool touch) {
    if (!Selected(name)) return;
    const auto alignment = bytes < DirectAlignment ? GuestPage : DirectAlignment;
    auto* probe = MapDirect(bytes, CpuReadWrite | GpuReadWrite, phys, alignment);
    char resident[48];
    std::snprintf(resident, sizeof(resident), " resident_pct=%.1f", ResidentPercent(probe, bytes));
    Unmap(probe, bytes);
    Meter meter;
    for (long round = 0; round < rounds * g_scale; ++round) {
        meter.Start();
        auto* mapped = static_cast<volatile std::uint8_t*>(MapDirect(bytes, CpuReadWrite | GpuReadWrite, phys, alignment));
        if (touch) {
            for (std::size_t offset = 0; offset < bytes; offset += GuestPage) mapped[offset] = static_cast<std::uint8_t>(round);
        }
        Unmap(const_cast<std::uint8_t*>(mapped), bytes);
        meter.Stop(1);
    }
    meter.Print(name, resident);
}

void Mprotect(std::int64_t phys, std::size_t bytes, const char* name, long rounds) {
    if (!Selected(name)) return;
    const auto alignment = bytes < DirectAlignment ? GuestPage : DirectAlignment;
    auto* mapped = static_cast<std::uint8_t*>(MapDirect(bytes, CpuReadWrite | GpuReadWrite, phys, alignment));
    Meter meter;
    for (long round = 0; round < rounds * g_scale; ++round) {
        meter.Start();
        Require(sceKernelMprotect(mapped, bytes, CpuRead | GpuReadWrite) == 0, "protect direct memory read-only");
        Require(sceKernelMprotect(mapped, bytes, CpuReadWrite | GpuReadWrite) == 0, "protect direct memory read-write");
        meter.Stop(2);
    }
    mapped[bytes - 1] = 1;
    Require(mapped[bytes - 1] == 1, "write after mprotect");
    Unmap(mapped, bytes);
    meter.Print(name);
}

void AllocateRelease(std::size_t bytes, const char* name, long rounds) {
    if (!Selected(name)) return;
    const auto size = static_cast<std::int64_t>(sceKernelGetDirectMemorySize());
    Meter meter;
    for (long round = 0; round < rounds * g_scale; ++round) {
        std::int64_t phys = 0;
        meter.Start();
        Require(sceKernelAllocateDirectMemory(0, size, bytes, GuestPage, 0, &phys) == 0, "allocate direct memory");
        Require(sceKernelReleaseDirectMemory(phys, bytes) == 0, "release direct memory");
        meter.Stop(1);
    }
    meter.Print(name);
}

}

int main(int argc, char** argv) {
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--bench") continue;
        if (argument.rfind("--scale=", 0) == 0) g_scale = std::strtol(argument.c_str() + 8, nullptr, 10);
        else if (argument.rfind("--filter=", 0) == 0) g_filter = argument.substr(9);
        else if (argument.rfind("--affinity=", 0) == 0) Require(SetProcessAffinityMask(GetCurrentProcess(), static_cast<DWORD_PTR>(std::strtoull(argument.c_str() + 11, nullptr, 0))) != 0, "set the process affinity");
        else {
            std::fprintf(stderr, "usage: %s [--bench] [--scale=N] [--filter=TEXT] [--affinity=MASK]\n", argv[0]);
            return 2;
        }
    }
    Require(g_scale > 0, "scale must be positive");
    const auto size = static_cast<std::int64_t>(sceKernelGetDirectMemorySize());
    std::int64_t phys = 0;
    Require(sceKernelAllocateDirectMemory(0, size, DirectBytes, DirectAlignment, 0, &phys) == 0, "allocate the direct memory pool");
    auto* tracked = static_cast<std::uint8_t*>(MapDirect(TrackedBytes, CpuReadWrite | GpuReadWrite, phys, DirectAlignment));
    std::memset(tracked, 0, TrackedBytes);
    const auto base = reinterpret_cast<std::uintptr_t>(tracked);
    g_watch.begin = base;
    g_watch.end = base + TrackedBytes;
    g_watch.written.assign(TrackedPages, 0);

    ProtectToggle(base);
    ArmPages(base);
    ArmRuns(base);
    Faults(base, "watch.fault_first", true);
    Faults(base, "watch.fault_chain", false);
    HostWrites(base, "hostwrite.bare", false, HostWriteCall::Bare);
    HostWrites(base, "hostwrite.clean", false);
    HostWrites(base, "hostwrite.open_clean", false, HostWriteCall::OpenClose);
    HostWrites(base, "hostwrite.copy_out_clean", false, HostWriteCall::CopyOut);
    HostWrites(base, "hostwrite.watched", true);
    Unmap(tracked, TrackedBytes);

    MapUnmap(phys, GuestPage, "direct.map_unmap_16k", 256, false);
    MapUnmap(phys, 0x10000, "direct.map_unmap_64k", 256, false);
    MapUnmap(phys, DirectAlignment, "direct.map_unmap_2m", 128, false);
    MapUnmap(phys, DirectBytes, "direct.map_unmap_16m", 32, false);
    MapUnmap(phys, DirectAlignment, "direct.map_touch_2m", 64, true);
    Mprotect(phys, GuestPage, "direct.mprotect_16k", 256);
    Mprotect(phys, DirectAlignment, "direct.mprotect_2m", 128);
    Mprotect(phys, DirectBytes, "direct.mprotect_16m", 32);
    Require(sceKernelReleaseDirectMemory(phys, DirectBytes) == 0, "release the direct memory pool");
    AllocateRelease(0x10000, "direct.alloc_release_64k", 256);

    std::printf("guest_memory_tracking_cost: ok\n");
    return 0;
}
