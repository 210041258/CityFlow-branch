// cityflow_run.cpp -- command-line runner for a CityFlow simulation.
//
// Usage:
//     cityflow_run -c config.json [-s N] [-t K] [-v]
//
// The config file is resolved as follows:
//   1. If -c is an absolute path, it is used verbatim.
//   2. Else if $DATADIR is set, <DATADIR>/<configFile> is used.
//   3. Else <configFile> is used relative to the current working directory.
//
// Exit codes:
//   0  success
//   1  argument error, config missing, or simulation threw

#include "engine/engine.h"
#include "utility/optionparser.h"

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace CityFlow;

namespace {

// Join $DATADIR and configFile, tolerating:
//   - unset / empty $DATADIR   (falls back to CWD)
//   - a missing trailing slash in $DATADIR
//   - an absolute configFile   (bypasses $DATADIR)
std::string resolveConfigPath(const std::string &configFile) {
    // Absolute-ish path? (POSIX "/", Windows "\\" or "C:\ ..." / "C:/ ...")
    if (!configFile.empty()) {
        const char c0 = configFile[0];
        if (c0 == '/' || c0 == '\\') {
            return configFile;
        }
        if (configFile.size() >= 2 && configFile[1] == ':') {
            return configFile;
        }
    }

    const char *env = std::getenv("DATADIR");
    if (env == nullptr || *env == '\0') {
        return configFile;                       // CWD-relative
    }

    std::string base(env);
    const char last = base.back();
    if (last != '/' && last != '\\') {
        base += '/';
    }
    return base + configFile;
}

}  // namespace

int main(int argc, char const *argv[]) {
    optionparser::OptionParser parser;

    parser.add_option("--configFile", "-c")
            .help("config file (relative to $DATADIR when set, else CWD)")
            .mode(optionparser::StorageMode::STORE_VALUE)
            .required(true);

    parser.add_option("--totalStep", "-s")
            .help("simulation steps (>= 0)")
            .default_value(1000)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--threadNum", "-t")
            .help("worker threads (>= 1)")
            .default_value(1)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--verbose", "-v")
            .help("print per-step vehicle count")
            .mode(optionparser::StorageMode::STORE_TRUE);

    parser.eat_arguments(argc, argv);

    const std::string configFile = parser.get_value<std::string>("configFile");
    const bool        verbose    = parser.get_value("verbose");
    const int         totalStepI = parser.get_value<int>("totalStep");
    const int         threadNumI = parser.get_value<int>("threadNum");

    // ---- Argument validation (before touching the filesystem) -----------
    if (totalStepI < 0) {
        std::cerr << "error: --totalStep must be >= 0 (got "
                  << totalStepI << ")\n";
        return EXIT_FAILURE;
    }
    if (threadNumI < 1) {
        std::cerr << "error: --threadNum must be >= 1 (got "
                  << threadNumI << ")\n";
        return EXIT_FAILURE;
    }

    const std::size_t totalStep =
        static_cast<std::size_t>(totalStepI);
    const std::size_t threadNum =
        static_cast<std::size_t>(threadNumI);

    const std::string configPath = resolveConfigPath(configFile);

    // Fast I/O for verbose mode.
    std::ios_base::sync_with_stdio(false);

    // ---- Run the simulation ---------------------------------------------
    try {
        Engine engine(configPath, threadNum);

        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();

        for (std::size_t i = 0; i < totalStep; ++i) {
            if (verbose) {
                std::cout << i << ' '
                          << engine.getVehicleCount() << '\n';
            }
            engine.nextStep();
        }

        const auto t1 = Clock::now();
        const double elapsed =
            std::chrono::duration<double>(t1 - t0).count();

        std::cout << "Total Step: " << totalStep << '\n';
        std::cout << "Total Time: " << elapsed << "s\n";
        if (elapsed > 0.0 && totalStep > 0) {
            const double sps =
                static_cast<double>(totalStep) / elapsed;
            std::cout << "Steps/sec : " << sps << '\n';
        }
        std::cout << "Final Veh.: "
                  << engine.getVehicleCount() << '\n';
        std::cout << "Sim Time  : "
                  << engine.getCurrentTime() << "s\n";
    } catch (const std::exception &e) {
        std::cerr << "error: simulation failed: " << e.what() << '\n';
        return EXIT_FAILURE;
    } catch (...) {
        std::cerr << "error: simulation failed with an unknown exception\n";
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
