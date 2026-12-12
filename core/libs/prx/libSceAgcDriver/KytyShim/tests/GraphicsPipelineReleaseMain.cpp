#include "prx/libSceAgcDriver/Execution/include/FrameCapture.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <regex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#endif

extern "C" int RunKytyGraphicsPipelineReleaseChild(const char* mode, const char* dir);

namespace {

namespace fs = std::filesystem;

constexpr std::uint64_t GuestBase    = 0x200800000;
constexpr std::uint64_t Block        = 0x10000;
constexpr std::uint64_t VertexHeader = GuestBase + 0x100;
constexpr std::uint64_t PixelHeader  = GuestBase + 0x300;
constexpr std::uint64_t VertexCode   = GuestBase + 0x800;
constexpr std::uint64_t PixelCode    = GuestBase + 0x900;
constexpr std::uint64_t Commands     = GuestBase + 0x1000;
constexpr std::uint64_t Depth        = GuestBase + Block;
constexpr std::uint64_t Color        = GuestBase + 6 * Block;
constexpr std::uint64_t Records      = GuestBase + 12 * Block;
constexpr std::uint64_t GuestBytes   = 14 * Block;
constexpr std::uint32_t Width        = 64;
constexpr std::uint32_t Height       = 4;
constexpr std::uint32_t RecordBytes  = 16;
constexpr std::uint32_t RecordCount  = 4;
constexpr std::uint32_t Format32UInt = 20;
constexpr std::uint32_t SwizzleXyzw  = 0xfac;
constexpr std::uint32_t EndProgram   = 0xbf810000;

constexpr std::array<std::uint32_t, 16> VertexWords {
    0x7e000d05, 0x080200f4, 0x10020300, 0x100202f4, 0x060202f3, 0x060400f3, 0x10040500, 0x060404f3,
    0x7e060280, 0x7e0802f2, 0xf80008cf, 0x04030201, EndProgram, EndProgram, EndProgram, EndProgram,
};

constexpr std::array<std::uint32_t, 16> PixelWords {
    0x7e020290, 0xe0301000, 0x80000201, 0xbf8c0000, 0xf800180f, 0x02020202, EndProgram, EndProgram,
    EndProgram, EndProgram, EndProgram, EndProgram, EndProgram, EndProgram, EndProgram, EndProgram,
};

std::uint32_t low(std::uint64_t address) { return static_cast<std::uint32_t>(address >> 8u); }
std::uint32_t high(std::uint64_t address) { return static_cast<std::uint32_t>(address >> 40u); }
std::uint32_t bits(float value) { return std::bit_cast<std::uint32_t>(value); }

void append(std::vector<std::uint32_t>& words, std::uint32_t opcode, std::initializer_list<std::uint32_t> payload) {
    words.push_back(0xc0000000u | (static_cast<std::uint32_t>(payload.size() - 1) << 16u) | (opcode << 8u));
    words.insert(words.end(), payload);
}

std::vector<std::uint32_t> drawWords() {
    std::vector<std::uint32_t> words;
    const std::pair<std::uint32_t, std::uint32_t> context[] {
        {0x2d5, 0x2000},
        {0x1b3, 0x2}, {0x1b4, 0x2}, {0x1b6, 0}, {0x207, 0}, {0x200, 0x72}, {0x203, 0},
        {0x2dc, 0xaa00}, {0x2f8, 0}, {0x293, 0},
        {0x80, 0}, {0x8d, 0}, {0x83, 0xffff},
        {0x2f9, 0x2d}, {0x313, 0x6000}, {0x30e, 0xffffffff}, {0x30f, 0xffffffff},
        {0x206, 0x43f}, {0x204, 0x80000}, {0x205, 0x240},
        {0x8e, 0xf}, {0x8f, 0xf}, {0x202, 0xcc0010},
        {0x1c4, 0}, {0x1c5, 9}, {0x1c3, 4}, {0x31c, 0x28628},
        {0x31b, 0}, {0x31d, 0}, {0x3b0, ((Width - 1u) << 14u) | (Height - 1u)},
        {0x3b8, 0x906c000}, {0x1e0, 0},
        {0xc, 0}, {0xd, (Height << 16u) | Width},
        {0x81, 0x80000000}, {0x82, (Height << 16u) | Width},
        {0x90, 0x80000000}, {0x91, (Height << 16u) | Width},
        {0x94, 0x80000000}, {0x95, (Height << 16u) | Width},
        {0x10f, bits(Width / 2.0f)}, {0x110, bits(Width / 2.0f)},
        {0x111, bits(-(Height / 2.0f))}, {0x112, bits(Height / 2.0f)},
        {0x113, bits(0.5f)}, {0x114, bits(0.25f)},
        {0xb4, 0}, {0xb5, bits(1.0f)},
        {0x2fe, 0}, {0x302, 0}, {0x306, 0}, {0x30a, 0},
        {0x318, low(Color)}, {0x390, high(Color)}, {0x292, 2},
        {0x000, 0}, {0x002, 0}, {0x007, ((Height - 1u) << 16u) | (Width - 1u)},
        {0x008, 0}, {0x009, bits(1.0f)}, {0x00a, 0}, {0x00b, 0},
        {0x010, 3}, {0x011, 0},
        {0x012, low(Depth)}, {0x014, low(Depth)}, {0x01a, high(Depth)}, {0x01c, high(Depth)},
        {0x013, 0}, {0x015, 0}, {0x01b, 0}, {0x01d, 0},
    };
    const std::pair<std::uint32_t, std::uint32_t> shader[] {
        {0xc8, low(VertexCode)}, {0xc9, high(VertexCode)}, {0x8b, 1u << 1u}, {0x8c, 0},
        {0x008, low(PixelCode)}, {0x009, high(PixelCode)}, {0x00a, 0}, {0x00b, 16u << 1u},
    };
    std::array<std::uint32_t, 16> user {};
    user[0] = static_cast<std::uint32_t>(Records);
    user[1] = static_cast<std::uint32_t>((Records >> 32u) & 0xffffu) | (RecordBytes << 16u);
    user[2] = RecordCount;
    user[3] = SwizzleXyzw | (Format32UInt << 12u) | (1u << 24u) | (1u << 28u);
    append(words, 0x79, {0x242, 4u});
    for (const auto& [offset, value]: context) append(words, 0x69, {offset, value});
    for (const auto& [offset, value]: shader) append(words, 0x76, {offset, value});
    for (std::uint32_t i = 0; i < user.size(); ++i) append(words, 0x76, {0x00c + i, user[i]});
    append(words, 0x2d, {3, 2});
    return words;
}

template <typename T, std::size_t Extent>
void write(std::span<std::byte> memory, std::uint64_t address, std::span<const T, Extent> items) {
    const auto offset = address - GuestBase;
    if (offset > memory.size() || items.size_bytes() > memory.size() - offset) {
        throw std::runtime_error("fixture memory write past the guest mapping");
    }
    std::memcpy(memory.data() + offset, items.data(), items.size_bytes());
}

void writeShader(std::span<std::byte> memory, std::uint64_t address, std::uint64_t code, std::uint8_t type,
                 std::span<const std::uint32_t> words) {
    struct Header {
        Shader                         shader {};
        ShaderUserData                 user {};
        std::array<ShaderRegister, 4>  registers {};
    };
    Header header {};
    header.shader.file_header = 0x34333231;
    header.shader.version     = 0x18;
    header.shader.header_size = sizeof(Header);
    header.shader.shader_size = static_cast<std::uint32_t>(words.size_bytes());
    header.shader.code        = reinterpret_cast<const void*>(code);
    header.shader.type        = type;
    header.shader.user_data   = reinterpret_cast<ShaderUserData*>(address + offsetof(Header, user));
    header.shader.registers   = reinterpret_cast<ShaderRegister*>(address + offsetof(Header, registers));
    header.shader.num_registers = static_cast<std::uint32_t>(header.registers.size());
    write(memory, address, std::span<const Header>(&header, 1));
    write(memory, code, words);
}

void makeCapture(const fs::path& path) {
    using AgcDriver::FrameCallKind;
    auto memory = std::vector<std::byte>(GuestBytes);
    writeShader(memory, VertexHeader, VertexCode, 1, std::span<const std::uint32_t>(VertexWords));
    writeShader(memory, PixelHeader, PixelCode, 2, std::span<const std::uint32_t>(PixelWords));
    const std::array<std::uint32_t, 4> record {0x3f800000u, 0x3e800000u, 0x3f000000u, 0x3f800000u};
    for (std::uint32_t i = 0; i < RecordCount; ++i) {
        write(memory, Records + i * RecordBytes, std::span<const std::uint32_t>(record));
    }
    const auto commands = drawWords();
    write(memory, Commands, std::span(commands));

    AgcDriver::FrameCaptureWriter writer(path);
    writer.WriteRange(GuestBase, memory.size(), AgcDriver::FrameRangeKind::Watched, 0, 7);
    const auto    snapshot = writer.WriteSnapshot(GuestBase, memory);
    std::uint64_t ordinal  = 0;
    const auto    emit     = [&](AgcDriver::FrameCall call) {
        call.ordinal = ++ordinal;
        call.timeNs  = ordinal * 1000u;
        call.thread  = 1;
        writer.WriteCall(call);
    };
    emit({.kind = FrameCallKind::RegisterShader, .address = VertexHeader});
    emit({.kind = FrameCallKind::RegisterShader, .address = PixelHeader});
    emit({.kind = FrameCallKind::RegisterVideoOutput, .values = {7}});
    emit({.kind = FrameCallKind::DisplayBuffer,
          .address = Color,
          .values  = {0, 0x8000000022000000ull, Width, Height, 0, 0, 0, 0, 0}});
    emit({.kind = FrameCallKind::FrameStart, .values = {1}});
    emit({.kind = FrameCallKind::Submit, .address = Commands, .size = commands.size()});
    emit({.kind = FrameCallKind::Flip, .accepted = 1, .cpuFlip = true, .values = {7, UINT64_MAX, 1, 0}});
    emit({.kind = FrameCallKind::End, .accepted = 2});
    writer.Finish("{\"magic\":\"aps5-frame-capture 1\",\"arena_base\":65536,\"arena_bytes\":1082331693056,"
                  "\"start_boundary\":1,\"frames\":1,\"calls\":2,\"prologue_calls\":4,\"ranges\":1,"
                  "\"snapshot_bytes\":" +
                  std::to_string(snapshot) + ",\"unreadable_bytes\":0,\"host_only_sample_bytes\":0,\"warnings\":[]}\n");
}

std::string readFile(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

std::string quote(const fs::path& path) { return "\"" + path.string() + "\""; }

void setVariable(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

int runCmd(const std::string& cmd) {
#ifdef _WIN32
    return std::system(('"' + cmd + '"').c_str());
#else
    const int status = std::system(cmd.c_str());
    return status != -1 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

struct Replay {
    bool        completed = false;
    std::string log;
    std::string frame;
};

Replay replay(const fs::path& tool, const fs::path& directory, const char* phase, bool wait_manifest) {
    const auto run = directory / phase;
    fs::create_directories(directory / "app0" / "sce_sys");
    fs::create_directories(run);
    {
        std::ofstream param(directory / "app0" / "sce_sys" / "param.json", std::ios::binary | std::ios::trunc);
        param << "{\"titleId\":\"GPR000001\",\"appVersion\":\"01.00\"}\n";
        if (!param) throw std::runtime_error("could not write param.json");
    }
    makeCapture(run / "capture");
    const auto log     = run / "replay.log";
    const auto frames  = run / "frames";
    const auto command = quote(tool) + " " + quote(run / "capture") + " --strict --no-synthesize --repeat 1" +
                         (wait_manifest ? " --wait-manifest" : "") + " --frames " + quote(frames) + " > " + quote(log) +
                         " 2>&1";
    const auto previous = fs::current_path();
    fs::current_path(directory);
    std::fflush(nullptr);
    const int status = runCmd(command);
    fs::current_path(previous);
    Replay result;
    result.log       = readFile(log);
    result.frame     = readFile(frames / "replay-0.bmp");
    result.completed = status == 0 && !result.frame.empty();
    return result;
}

struct Sample {
    std::uint64_t live_pipelines  = 0;
    std::uint64_t driver_pipeline = 0;
    std::uint64_t driver_other    = 0;
    std::uint64_t rss             = 0;
    std::uint64_t private_bytes   = 0;
};

Sample readSample(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    Sample        s {};
    if (!(in >> s.live_pipelines >> s.driver_pipeline >> s.driver_other >> s.rss >> s.private_bytes)) {
        throw std::runtime_error("missing or malformed sample file: " + path.string());
    }
    return s;
}

struct ReleaseLine {
    bool          found              = false;
    int           setting            = 0;
    std::uint64_t released           = 0;
    std::uint64_t on_disk            = 0;
    std::uint64_t libraries_released = 0;
    std::uint64_t recreated          = 0;
    std::uint64_t failed             = 0;
};

ReleaseLine lastSessionReleaseLine(const std::string& log) {
    const std::regex re(
        R"(\[kyty-pipeline-release\] when=session setting=(\d+) released=(\d+) on_disk=(\d+) libraries_released=(\d+) recreated=(\d+) failed=(\d+))");
    ReleaseLine out {};
    for (std::sregex_iterator it(log.begin(), log.end(), re), end; it != end; ++it) {
        out.found              = true;
        out.setting            = std::stoi((*it)[1].str());
        out.released           = std::stoull((*it)[2].str());
        out.on_disk            = std::stoull((*it)[3].str());
        out.libraries_released = std::stoull((*it)[4].str());
        out.recreated          = std::stoull((*it)[5].str());
        out.failed             = std::stoull((*it)[6].str());
    }
    return out;
}

std::size_t countMatches(std::string_view text, std::string_view needle) {
    std::size_t n = 0;
    for (auto pos = text.find(needle); pos != std::string_view::npos; pos = text.find(needle, pos + needle.size())) ++n;
    return n;
}

}

int main(int argc, char** argv) {
    try {
        if (argc >= 4 && std::string_view(argv[1]) == "--child") {
            return RunKytyGraphicsPipelineReleaseChild(argv[2], argv[3]);
        }
        if (argc != 2) {
            throw std::runtime_error("usage: kyty_shim_graphics_pipeline_release_tests <agc_frame_replay>");
        }
        const auto self = fs::absolute(argv[0]);
        const auto tool = fs::absolute(argv[1]);
        const auto root = fs::temp_directory_path() /
                          ("kyty-gpr-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(root);

        const auto sub_dir = root / "sub";
        fs::create_directories(sub_dir);
        const int kept_rc = runCmd(quote(self) + " --child measure-kept " + quote(sub_dir));
        if (kept_rc == 77) {
            std::cout << "kyty_shim_graphics_pipeline_release: skipped (no suitable Vulkan device)\n";
            fs::remove_all(root);
            return 77;
        }
        if (kept_rc != 0) throw std::runtime_error("child measure-kept failed");
        const int released_rc = runCmd(quote(self) + " --child measure-released " + quote(sub_dir));
        if (released_rc != 0) throw std::runtime_error("child measure-released failed");

        const auto kept_sample     = readSample(sub_dir / "sample-kept.txt");
        const auto released_sample = readSample(sub_dir / "sample-released.txt");
        std::printf("[ram-ab] live_pipelines: kept=%llu released=%llu | driver_pipeline_bytes: kept=%llu released=%llu | "
                    "rss_bytes: kept=%llu released=%llu | private_bytes: kept=%llu released=%llu\n",
                    static_cast<unsigned long long>(kept_sample.live_pipelines),
                    static_cast<unsigned long long>(released_sample.live_pipelines),
                    static_cast<unsigned long long>(kept_sample.driver_pipeline),
                    static_cast<unsigned long long>(released_sample.driver_pipeline),
                    static_cast<unsigned long long>(kept_sample.rss),
                    static_cast<unsigned long long>(released_sample.rss),
                    static_cast<unsigned long long>(kept_sample.private_bytes),
                    static_cast<unsigned long long>(released_sample.private_bytes));
        if (released_sample.live_pipelines >= kept_sample.live_pipelines) {
            throw std::runtime_error("releasing ahead graphics pipelines did not reduce live VkPipeline count");
        }
        if (kept_sample.driver_pipeline > 0 && released_sample.driver_pipeline >= kept_sample.driver_pipeline) {
            throw std::runtime_error("releasing ahead graphics pipelines did not reduce driver_pipeline memory");
        }

        const auto driver_cache = root / "driver-cache";
        fs::create_directories(driver_cache);
        setVariable("__GL_SHADER_DISK_CACHE_PATH", driver_cache.string().c_str());
        setVariable("MESA_SHADER_CACHE_DIR", driver_cache.string().c_str());
        setVariable("KYTY_PIPELINE_MANIFEST", "1");
        setVariable("KYTY_RECORD_PIPELINE_MANIFEST", "0");
        setVariable("KYTY_PIPELINE_LIBRARIES", "1");
        setVariable("KYTY_ASYNC_PIPELINES", "0");
        setVariable("KYTY_GPU_PIPELINE", "0");
        setVariable("KYTY_PIPELINE_STALL_LOG_MS", "0");
        setVariable("ANYPS5_NO_SHADER_CACHE", "0");
        setVariable("KYTY_PIPELINE_COMPILE_AUDIT", "1");

        const auto run_dir = root / "replay";
        setVariable("KYTY_PIPELINE_RELEASE_GRAPHICS", "0");
        const auto seed = replay(tool, run_dir, "seed", true);
        if (!seed.completed) {
            std::cerr << seed.log << '\n';
            throw std::runtime_error("agc_frame_replay seed failed");
        }

        const auto bin_dir = run_dir / "_PipelineCache" / "GPR000001_01.00.compute-v1";
        if (fs::exists(bin_dir)) {
            for (const auto& entry: fs::directory_iterator(bin_dir)) {
                if (entry.path().extension() == ".bin" || entry.path().extension() == ".rec") {
                    fs::remove(entry.path());
                }
            }
        }

        setVariable("KYTY_PIPELINE_RELEASE_GRAPHICS", "1");
        const auto released_cold = replay(tool, run_dir, "released-cold", true);
        if (!released_cold.completed || released_cold.frame != seed.frame) {
            std::cerr << released_cold.log << '\n';
            throw std::runtime_error("agc_frame_replay released-cold failed or frame differed");
        }
        const auto cold_stats = lastSessionReleaseLine(released_cold.log);
        if (!cold_stats.found || cold_stats.setting != 1 || cold_stats.released == 0 ||
            cold_stats.recreated == 0 || cold_stats.failed != 0) {
            std::cerr << released_cold.log << '\n';
            throw std::runtime_error("released-cold did not release and recreate graphics pipeline from binary");
        }

        const auto released_warm = replay(tool, run_dir, "released-warm", true);
        if (!released_warm.completed || released_warm.frame != seed.frame) {
            std::cerr << released_warm.log << '\n';
            throw std::runtime_error("agc_frame_replay released-warm failed or frame differed");
        }
        const auto warm_stats = lastSessionReleaseLine(released_warm.log);
        const auto warm_whole_compiles = countMatches(released_warm.log, "[kyty-pipeline-compile] kind=graphics ");
        const auto warm_gpl_compiles   = countMatches(released_warm.log, "[kyty-pipeline-compile] kind=graphics_library ");
        if (!warm_stats.found || warm_stats.setting != 1 || (warm_stats.on_disk + warm_stats.released) == 0 ||
            warm_stats.recreated == 0 || warm_stats.failed != 0 ||
            warm_whole_compiles != 0 || warm_gpl_compiles != 0) {
            std::cerr << released_warm.log << '\n';
            throw std::runtime_error("released-warm compiled or failed to restore from cached binary");
        }

        fs::remove_all(root);
        std::cout << "kyty_shim_graphics_pipeline_release: ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
