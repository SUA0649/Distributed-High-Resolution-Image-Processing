#include "image_handler.hpp"
#include "Parallel/algorithms_image.hpp"
#include "Sequential/algorithms_image.hpp"

#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

enum class FilterType : int {
    GAUSSIAN = 0,
    SHARPEN = 1,
    SOBEL = 2
};

struct SequentialTiming {
    bool ok = false;
    uint32_t width = 0;
    uint32_t height = 0;
    double ioLoad = 0.0;
    double compute = 0.0;
    double ioSave = 0.0;
    double total = 0.0;
};

struct HybridTiming {
    bool ok = false;
    uint32_t width = 0;
    uint32_t height = 0;
    double ioLoad = 0.0;
    double scatter = 0.0;
    double maxComp = 0.0;
    double avgComp = 0.0;
    double gather = 0.0;
    double ioSave = 0.0;
    double total = 0.0;
};

bool parseFilter(const std::string& name, FilterType& outFilter) {
    if (name == "gaussian") {
        outFilter = FilterType::GAUSSIAN;
        return true;
    }
    if (name == "sharpen") {
        outFilter = FilterType::SHARPEN;
        return true;
    }
    if (name == "sobel") {
        outFilter = FilterType::SOBEL;
        return true;
    }
    return false;
}

std::string filterDisplayName(FilterType filter) {
    switch (filter) {
        case FilterType::GAUSSIAN:
            return "Gaussian Blur";
        case FilterType::SHARPEN:
            return "Image Sharpening";
        case FilterType::SOBEL:
            return "Edge Detection";
    }
    return "Unknown";
}

int computeHaloRadius(FilterType filter, float param) {
    switch (filter) {
        case FilterType::GAUSSIAN:
            return static_cast<int>(std::ceil(3.0f * param));
        case FilterType::SHARPEN:
            return 1;
        case FilterType::SOBEL:
            // applySobelEdgeDetection chains Gaussian(sigma=3.0 -> radius 9) + 3x3 Sobel (radius 1)
            return 10;
    }
    return 0;
}

SequentialTiming runSequential(const fs::path& inputPath,
                               FilterType filter,
                               float param,
                               const fs::path& outputPath) {
    SequentialTiming timing;
    double tTotalStart = MPI_Wtime();

    double tLoadStart = MPI_Wtime();
    common::ImageHandler seqHandler;
    if (!seqHandler.loadFromPath(inputPath)) {
        return timing;
    }
    timing.ioLoad = MPI_Wtime() - tLoadStart;
    timing.width = seqHandler.getImageWidth();
    timing.height = seqHandler.getImageHeight();

    double tCompStart = MPI_Wtime();
    switch (filter) {
        case FilterType::GAUSSIAN:
            sequential::applyGuassianBlur(seqHandler, param, false);
            break;
        case FilterType::SHARPEN:
            sequential::applyImageSharpening(seqHandler, param, false);
            break;
        case FilterType::SOBEL:
            sequential::applySobelEdgeDetection(seqHandler, false);
            break;
    }
    timing.compute = MPI_Wtime() - tCompStart;

    double tSaveStart = MPI_Wtime();
    bool saved = seqHandler.saveToPath(outputPath, seqHandler.getImagePixelData());
    timing.ioSave = MPI_Wtime() - tSaveStart;
    timing.total = MPI_Wtime() - tTotalStart;
    timing.ok = saved;
    return timing;
}

HybridTiming runHybrid(int rank,
                       int commSize,
                       const fs::path& inputPath,
                       FilterType filter,
                       float param,
                       const fs::path& outputPath) {
    HybridTiming timing;
    const int haloRadius = computeHaloRadius(filter, param);

    double tTotalStart = MPI_Wtime();
    double tIoLoad = 0.0;

    common::ImageHandler masterHandler;
    int loadOk = 1;
    uint32_t width = 0;
    uint32_t height = 0;

    if (rank == 0) {
        double t0 = MPI_Wtime();
        if (!masterHandler.loadFromPath(inputPath)) {
            loadOk = 0;
        } else {
            width = masterHandler.getImageWidth();
            height = masterHandler.getImageHeight();
        }
        tIoLoad = MPI_Wtime() - t0;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double tScatterStart = MPI_Wtime();

    int filterId = static_cast<int>(filter);
    MPI_Bcast(&loadOk, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!loadOk) {
        return timing;
    }

    MPI_Bcast(&width, 1, MPI_UINT32_T, 0, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_UINT32_T, 0, MPI_COMM_WORLD);
    MPI_Bcast(&filterId, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&param, 1, MPI_FLOAT, 0, MPI_COMM_WORLD);

    const int numWorkers = commSize - 1;
    const size_t rowBytes = static_cast<size_t>(width) * 3;

    std::vector<int> sendcounts(commSize, 0);
    std::vector<int> senddispls(commSize, 0);
    std::vector<int> recvcounts(commSize, 0);
    std::vector<int> recvdispls(commSize, 0);

    int myOwnedRows = 0;
    int myTopHalo = 0;
    int myTotalRows = 0;

    for (int r = 1; r < commSize; ++r) {
        const int w = r - 1;
        const int base = static_cast<int>(height) / numWorkers;
        const int rem = static_cast<int>(height) % numWorkers;
        const int owned = base + (w < rem ? 1 : 0);
        const int startRow = w * base + std::min(w, rem);

        const int topHalo = (owned > 0) ? std::min(haloRadius, startRow) : 0;
        const int bottomHalo = (owned > 0) ? std::min(haloRadius, static_cast<int>(height) - (startRow + owned)) : 0;
        const int sendStartRow = startRow - topHalo;
        const int totalRows = topHalo + owned + bottomHalo;

        sendcounts[r] = static_cast<int>(static_cast<size_t>(totalRows) * rowBytes);
        senddispls[r] = static_cast<int>(static_cast<size_t>(sendStartRow) * rowBytes);
        recvcounts[r] = static_cast<int>(static_cast<size_t>(owned) * rowBytes);
        recvdispls[r] = static_cast<int>(static_cast<size_t>(startRow) * rowBytes);

        if (r == rank) {
            myOwnedRows = owned;
            myTopHalo = topHalo;
            myTotalRows = totalRows;
        }
    }

    std::vector<uint8_t> localBuf;
    uint8_t* workerRecvPtr = nullptr;
    if (rank > 0) {
        localBuf.resize(BMP_HEADER_SIZE + static_cast<size_t>(sendcounts[rank]), 0);
        workerRecvPtr = localBuf.data() + BMP_HEADER_SIZE;
    }

    const uint8_t* masterSendPtr = (rank == 0)
        ? (masterHandler.getOriginalPixelData().data() + BMP_HEADER_SIZE)
        : nullptr;

    MPI_Scatterv(
        masterSendPtr, sendcounts.data(), senddispls.data(), MPI_UNSIGNED_CHAR,
        workerRecvPtr, sendcounts[rank], MPI_UNSIGNED_CHAR,
        0, MPI_COMM_WORLD
    );

    double tScatter = MPI_Wtime() - tScatterStart;

    // --- OpenMP Compute Phase (Workers only) ---
    double tCompStart = MPI_Wtime();
    common::ImageHandler chunkHandler;
    if (rank > 0 && myOwnedRows > 0) {
        chunkHandler.setChunkData(width, static_cast<uint32_t>(myTotalRows), std::move(localBuf));
        switch (static_cast<FilterType>(filterId)) {
            case FilterType::GAUSSIAN:
                parallel::applyGuassianBlur(chunkHandler, param, false);
                break;
            case FilterType::SHARPEN:
                parallel::applyImageSharpening(chunkHandler, param, false);
                break;
            case FilterType::SOBEL:
                parallel::applySobelEdgeDetection(chunkHandler, false);
                break;
        }
    }
    double localCompTime = (rank > 0) ? (MPI_Wtime() - tCompStart) : 0.0;

    // --- Gather Phase ---
    MPI_Barrier(MPI_COMM_WORLD);
    double tGatherStart = MPI_Wtime();

    std::vector<uint8_t> outputBuf;
    uint8_t* masterRecvPtr = nullptr;
    if (rank == 0) {
        const auto& orig = masterHandler.getOriginalPixelData();
        outputBuf.resize(orig.size());
        std::copy(orig.begin(), orig.begin() + BMP_HEADER_SIZE, outputBuf.begin());
        masterRecvPtr = outputBuf.data() + BMP_HEADER_SIZE;
    }

    const uint8_t* workerSendPtr = nullptr;
    if (rank > 0 && myOwnedRows > 0) {
        workerSendPtr = chunkHandler.getImagePixelData().data()
                      + BMP_HEADER_SIZE
                      + (static_cast<size_t>(myTopHalo) * rowBytes);
    }

    MPI_Gatherv(
        workerSendPtr, recvcounts[rank], MPI_UNSIGNED_CHAR,
        masterRecvPtr, recvcounts.data(), recvdispls.data(), MPI_UNSIGNED_CHAR,
        0, MPI_COMM_WORLD
    );

    double tGather = MPI_Wtime() - tGatherStart;

    double maxCompTime = 0.0;
    double sumCompTime = 0.0;
    MPI_Reduce(&localCompTime, &maxCompTime, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localCompTime, &sumCompTime, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double tSaveStart = MPI_Wtime();
        bool saved = masterHandler.saveToPath(outputPath, outputBuf);
        double tIoSave = MPI_Wtime() - tSaveStart;
        double tTotal = MPI_Wtime() - tTotalStart;

        timing.ok = saved;
        timing.width = width;
        timing.height = height;
        timing.ioLoad = tIoLoad;
        timing.scatter = tScatter;
        timing.maxComp = maxCompTime;
        timing.avgComp = sumCompTime / numWorkers;
        timing.gather = tGather;
        timing.ioSave = tIoSave;
        timing.total = tTotal;
    } else {
        timing.ok = true;
    }

    return timing;
}

class CoutSilencer {
public:
    explicit CoutSilencer(bool enabled) : enabled_(enabled) {
        if (enabled_) {
            oldBuf_ = std::cout.rdbuf(nullStream_.rdbuf());
        }
    }
    ~CoutSilencer() {
        restore();
    }
    void restore() {
        if (enabled_ && oldBuf_ != nullptr) {
            std::cout.rdbuf(oldBuf_);
            oldBuf_ = nullptr;
        }
    }
private:
    bool enabled_ = false;
    std::streambuf* oldBuf_ = nullptr;
    std::ostream nullStream_{nullptr};
};

void printComparison(const std::string& opName,
                     const SequentialTiming& seq,
                     const HybridTiming& hyb) {
    const double hybPipeline = hyb.scatter + hyb.maxComp + hyb.gather;
    const double compDiff = seq.compute - hybPipeline;
    const double compPct = (seq.compute > 0.0) ? ((compDiff / seq.compute) * 100.0) : 0.0;
    const double compSpeedup = (hybPipeline > 0.0) ? (seq.compute / hybPipeline) : 0.0;

    std::cout << std::fixed << std::setprecision(4)
              << "\n=== Comparison: " << opName << " (Sequential vs Hybrid) ===\n"
              << "Time taken of " << opName << " (Sequential): " << seq.compute << " s\n"
              << "Time taken of " << opName << " (Parallel):   " << hybPipeline << " s\n"
              << "Time difference: " << compDiff << " s\n"
              << std::setprecision(2)
              << "Total increase with parallel: " << compPct << "% (" << compSpeedup << "x speedup)\n"
              << "=========================================================\n";
}

} // namespace

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0;
    int commSize = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &commSize);

    bool isSequential = false;
    bool isCompare = false;
    std::vector<std::string> positionalArgs;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seq" || arg == "--sequential") {
            isSequential = true;
        } else if (arg == "--compare" || arg == "compare") {
            isCompare = true;
        } else {
            positionalArgs.push_back(arg);
        }
    }

    if (positionalArgs.size() < 3) {
        if (rank == 0) {
            std::cerr << "Usage:\n"
                      << "  Hybrid (MPI+OpenMP): mpirun -np <P>=2+ " << argv[0]
                      << " <input_image_path> <filter: gaussian|sharpen|sobel> <output_path> [param]\n"
                      << "  Sequential Baseline: " << argv[0]
                      << " <input_image_path> <filter: gaussian|sharpen|sobel> <output_path> [param] --seq\n"
                      << "  Compare Both:        mpirun -np <P>=2+ " << argv[0]
                      << " <input_image_path> <filter: gaussian|sharpen|sobel> <output_path> [param] --compare\n";
        }
        MPI_Finalize();
        return 1;
    }

    if (isSequential && isCompare) {
        if (rank == 0) {
            std::cerr << "Error: Cannot combine --seq and --compare.\n";
        }
        MPI_Finalize();
        return 1;
    }

    if (isSequential && commSize > 1) {
        if (rank == 0) {
            std::cerr << "Error: --seq mode must be run as a single process (do not pass -np > 1).\n";
        }
        MPI_Finalize();
        return 1;
    }

    if (!isSequential && commSize < 2) {
        if (rank == 0) {
            std::cerr << "Error: " << (isCompare ? "Compare" : "Hybrid")
                      << " mode requires at least 2 MPI processes (e.g., mpirun -np 2 ...).\n"
                      << "For sequential execution, pass --seq explicitly.\n";
        }
        MPI_Finalize();
        return 1;
    }

    FilterType filter{};
    fs::path inputPath;
    std::string filterName;
    fs::path outputPath;

    // Support both `<input> <filter> <output>` and `compare <filter> <input> <output>`
    FilterType firstArgFilter{};
    FilterType secondArgFilter{};
    if (isCompare && parseFilter(positionalArgs[0], firstArgFilter) &&
        !parseFilter(positionalArgs[1], secondArgFilter)) {
        filterName = positionalArgs[0];
        filter = firstArgFilter;
        inputPath = positionalArgs[1];
        outputPath = positionalArgs[2];
    } else {
        inputPath = positionalArgs[0];
        filterName = positionalArgs[1];
        outputPath = positionalArgs[2];
        if (!parseFilter(filterName, filter)) {
            if (rank == 0) {
                std::cerr << "Error: Unknown filter '" << filterName
                          << "'. Valid options: gaussian, sharpen, sobel.\n";
            }
            MPI_Finalize();
            return 1;
        }
    }

    float param = (filter == FilterType::GAUSSIAN) ? 2.0f : 1.0f;
    if (positionalArgs.size() >= 4) {
        param = std::stof(positionalArgs[3]);
    }

    if (isSequential) {
        SequentialTiming seq = runSequential(inputPath, filter, param, outputPath);
        if (!seq.ok) {
            MPI_Finalize();
            return 1;
        }

        std::cout << "\n=== Sequential Timing Breakdown ===\n"
                  << "Mode:               Sequential (1 Process, 1 Thread)\n"
                  << "Image:              " << seq.width << "x" << seq.height
                  << " | Filter: " << filterName << "\n"
                  << "I/O Load:           " << seq.ioLoad << " s\n"
                  << "Sequential Compute: " << seq.compute << " s\n"
                  << "I/O Save:           " << seq.ioSave << " s\n"
                  << "Total Time:         " << seq.total << " s\n"
                  << "===================================\n";

        MPI_Finalize();
        return 0;
    }

    CoutSilencer silencer(isCompare);
    HybridTiming hyb = runHybrid(rank, commSize, inputPath, filter, param, outputPath);
    if (!hyb.ok) {
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        if (isCompare) {
            SequentialTiming seq = runSequential(inputPath, filter, param, outputPath);
            silencer.restore();
            if (!seq.ok) {
                MPI_Finalize();
                return 1;
            }
            printComparison(filterDisplayName(filter), seq, hyb);
        } else {
            const int numWorkers = commSize - 1;
            std::cout << "\n=== Hybrid MPI+OpenMP Timing Breakdown ===\n"
                      << "Processes (1 Master + " << numWorkers << " Workers): " << commSize << "\n"
                      << "Image: " << hyb.width << "x" << hyb.height << " | Filter: " << filterName << "\n"
                      << "I/O Load:          " << hyb.ioLoad << " s\n"
                      << "MPI Bcast+Scatter: " << hyb.scatter << " s\n"
                      << "OpenMP Compute:    max=" << hyb.maxComp << " s, avg=" << hyb.avgComp << " s\n"
                      << "MPI Gather:        " << hyb.gather << " s\n"
                      << "I/O Save:          " << hyb.ioSave << " s\n"
                      << "Total Time:        " << hyb.total << " s\n"
                      << "==========================================\n";
        }
    }

    MPI_Finalize();
    return 0;
}
