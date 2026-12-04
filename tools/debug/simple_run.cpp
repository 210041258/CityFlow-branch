#include "engine/engine.h"
#include "utility/optionparser.h"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace CityFlow;

namespace {

std::string getEnv(const char* name) {
    if (const char* val = std::getenv(name)) {
        return std::string(val);
    }
    return std::string();
}

// The original code did `dataDir + configFile`, which silently produced

std::string joinPath(const std::string& dir, const std::string& file) {
    if (dir.empty()) return file;
    if (dir.back() == '/' || dir.back() == '\\') return dir + file;
    return dir + '/' + file;
}

}

int main(int argc, char const* argv[]) {
    optionparser::OptionParser parser;

    parser.add_option("--configFile", "-c")
            .help("config file")
            .mode(optionparser::StorageMode::STORE_VALUE)
            .required(true);

    parser.add_option("--totalStep", "-s")
            .help("simulation steps")
            .default_value(1000)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--threadNum", "-t")
            .help("number of threads")
            .default_value(1)
            .mode(optionparser::StorageMode::STORE_VALUE);

    parser.add_option("--verbose", "-v")
            .help("be verbose")
            .mode(optionparser::StorageMode::STORE_TRUE);

    parser.eat_arguments(argc, argv);

    const std::string configFile = parser.get_value<std::string>("configFile");
    const bool verbose = parser.get_value("verbose");

    const int totalStepRaw = parser.get_value<int>("totalStep");
    const int threadNum    = parser.get_value<int>("threadNum");
    if (totalStepRaw < 0) {
        std::cerr << "error: --totalStep must be non-negative, got "
                  << totalStepRaw << std::endl;
        return 2;
    }
    if (threadNum < 1) {
        std::cerr << "error: --threadNum must be >= 1, got "
                  << threadNum << std::endl;
        return 2;
    }
    const size_t totalStep = static_cast<size_t>(totalStepRaw);

    const std::string dataDir = getEnv("DATADIR");
    if (dataDir.empty()) {
        std::cerr << "error: environment variable DATADIR is not set; cannot "
                     "locate config file '" << configFile << "'." << std::endl;
        return 2;
    }
    const std::string configPath = joinPath(dataDir, configFile);

    // Decouple the C++ streams from C stdio for faster verbose output. This is
    std::ios::sync_with_stdio(false);

    try {
        Engine engine(configPath, threadNum);

        const auto startTime = std::chrono::steady_clock::now();
        for (size_t i = 0; i < totalStep; ++i) {
            if (verbose) {

                std::cout << i << ' ' << engine.getVehicleCount() << '\n';
            }
            engine.nextStep();
        }
        const auto endTime = std::chrono::steady_clock::now();
        const double elapsed =
            std::chrono::duration<double>(endTime - startTime).count();

        std::cout << "Total Step: " << totalStep << '\n';
        std::cout.setf(std::ios::fixed);
        std::cout.precision(3);
        std::cout << "Total Time: " << elapsed << "s" << '\n';
        if (elapsed > 0.0) {

            std::cout << "Throughput:  " << (totalStep / elapsed)
                      << " steps/s" << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 3;
    } catch (...) {
        std::cerr << "error: unknown exception during simulation." << std::endl;
        return 3;
    }

    return 0;
}
