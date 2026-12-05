#include <cstdio>
#include <cstring>
#include <io.h>
#include <string>
#include <windows.h>

namespace {

std::string Quote(const char* value) {
    return "\"" + std::string(value) + "\"";
}

int RunParent(const char* executable, const char* libcPath) {
    std::string command = Quote(executable) + " " + Quote(libcPath) + " trigger";
    STARTUPINFOA startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION child{};
    if (!CreateProcessA(executable, command.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &startup, &child)) return 1;
    CloseHandle(child.hThread);
    if (WaitForSingleObject(child.hProcess, 15000) != WAIT_OBJECT_0) {
        std::fputs("the process is still running 15 s after its fatal report\n", stderr);
        TerminateProcess(child.hProcess, 1);
        CloseHandle(child.hProcess);
        return 1;
    }
    DWORD code = 0;
    GetExitCodeProcess(child.hProcess, &code);
    CloseHandle(child.hProcess);
    std::fprintf(stderr, "the process ended with 0x%08lx\n", static_cast<unsigned long>(code));
    return code == STATUS_STACK_BUFFER_OVERRUN ? 0 : 1;
}

}

int main(int argc, char** argv) {
    if (argc == 2) return RunParent(argv[0], argv[1]);
    if (argc == 3 && std::strcmp(argv[2], "trigger") == 0) {
        if (LoadLibraryExA(argv[1], nullptr, LOAD_WITH_ALTERED_SEARCH_PATH) == nullptr) {
            std::fprintf(stderr, "LoadLibraryExA failed with error %lu\n", GetLastError());
            return 1;
        }
        std::fputs("triggering invalid parameter\n", stderr);
        std::fflush(stderr);
        _close(-1);
        std::fputs("_close(-1) returned without ending the process\n", stderr);
        return 0;
    }
    return 2;
}
