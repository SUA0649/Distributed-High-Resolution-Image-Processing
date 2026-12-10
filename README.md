# Distributed High-Resolution Image Processing (Hybrid MPI + OpenMP)

A C++17 high-performance image processing engine that accelerates spatial convolution and filtering workloads on high-resolution 24-bit BMP images using **two-level Hybrid MPI + OpenMP parallelism**.

> **Full Project Report:** See [PDC Project Report.pdf](PDC%20Project%20Report.pdf) (complete report with visual ensembles, architecture diagram, and scaling plots) or [PDC Project Report.md](PDC%20Project%20Report.md).

---

## Team Members

| Role / Focus | Name | Roll Number |
| :--- | :--- | :--- |
| Module Unification, MPI + OpenMP Framework & Sobel Edge Detection | Shaheer Uddin Ahmed | 23K-0649 |
| Gaussian Blur (Sequential & Separable Parallel) | M. Faizan Jawaid | 23K-0688 |
| Image Sharpening (5-Point Laplacian Stencil) | M. Yahya Shaikh | 23K-0718 |

---

## 1. Problem Statement & Motivation

Spatial image filters—such as large-radius Gaussian blurring, Laplacian sharpening, and multi-stage Sobel edge detection—apply neighborhood stencils to every pixel across all RGB channels. On a single-threaded CPU, runtime scales linearly with image resolution ($W \times H$) and quadratically with 2D kernel diameter ($(2r + 1)^2$). For high-resolution images (Full HD, 2K, 4K) and multi-image batches, sequential execution quickly becomes a bottleneck.

This project addresses that bottleneck by combining:
- **Distributed-memory parallelism (MPI):** Partitions images into horizontal strips with ghost/halo rows across worker processes (`MPI_Bcast`, `MPI_Scatterv`, `MPI_Gatherv`, `MPI_Reduce`).
- **Shared-memory parallelism (OpenMP):** Parallelizes row and pixel loops inside each MPI worker over a contiguous 1D BMP pixel buffer (`std::vector<uint8_t>`) for high cache locality and race-free double buffering.

---

## 2. Implemented Methods

All operators process canonical **24-bit uncompressed Windows BMP** images (54-byte header, bottom-up row order, width divisible by 4) managed by `common::ImageHandler`:

1. **Gaussian Blur (`gaussian`):**
   - Sequential: Direct 2D $(2r+1) \times (2r+1)$ convolution with $r = \lceil 3\sigma \rceil$.
   - Parallel: Exploits 2D Gaussian **separability** into two 1D passes (horizontal + vertical), reducing work from $O((2r+1)^2)$ to $O(2(2r+1))$ per pixel before applying `#pragma omp parallel for schedule(static)`.
   - MPI halo radius: $\lceil 3\sigma \rceil$ rows.
2. **Image Sharpening (`sharpen`):**
   - $3 \times 3$ 4-neighbor (5-point) Laplacian stencil controlled by `strength` ($s$), skipping zero-weight corners and hoisting row/column clamping outside the RGB channel loop.
   - MPI halo radius: `1` row.
3. **Sobel Edge Detection (`sobel`):**
   - 3-stage pipeline: Gaussian pre-smoothing ($\sigma = 3.0$, $19 \times 19$ kernel) → luminance grayscale conversion → $3 \times 3$ Sobel horizontal/vertical gradient magnitude ($M = \sqrt{G_x^2 + G_y^2}$), parallelized with `#pragma omp parallel for collapse(2)`.
   - MPI halo radius: `10` rows (`9` for $\sigma=3.0$ Gaussian + `1` for $3 \times 3$ Sobel).

---

## 3. Repository Structure

```text
.
├── PDC Project Report.pdf          # Complete project report (with figures & analysis)
├── PDC Project Report.md           # Markdown version of the project report
├── README.md                       # Setup, build, and reproduction guide
├── raw_data/                       # Included sample 24-bit BMP images
│   ├── Nature.bmp                  # 1600x1068 natural scene
│   └── building_gen.bmp            # 1280x844 architectural scene
├── src/
│   ├── CMakeLists.txt              # CMake build configuration (C++17, MPI, OpenMP)
│   ├── mpi_main.cpp                # Unified Hybrid MPI+OpenMP / --seq / --compare driver
│   ├── main.cpp                    # Local OpenMP/Sequential test driver
│   ├── common/
│   │   ├── image_handler.hpp       # Contiguous 1D BMP loader/writer & MPI chunk wrapper
│   │   └── image_handler.cpp
│   ├── Sequential/                 # Single-threaded baseline implementations
│   │   ├── algorithms_image.hpp
│   │   ├── gaussian_blur.cpp
│   │   ├── image_sharpening.cpp
│   │   └── edge_detection_sobel.cpp
│   └── Parallel/                   # OpenMP-accelerated implementations
│       ├── algorithms_image.hpp
│       ├── gaussian_blur.cpp
│       ├── image_sharpening.cpp
│       └── edge_detection_sobel.cpp
├── scripts/
│   ├── prepare_dataset.py          # Converts & validates images as canonical 24-bit BMPs
│   └── benchmark_dataset.py        # Batch Sequential vs. Hybrid benchmark runner
└── transformed_data/               # Sample operator outputs
```

---

## 4. Prerequisites & Setup

### Required Tools
- **C++17 compiler** (`clang++` or `g++`)
- **CMake** $\ge 3.15$
- **OpenMP** (`libomp` on macOS, built into GCC on Linux)
- **MPI** (`OpenMPI` or `MPICH`)
- **Python 3.10+** (only required for the optional dataset preparation and batch benchmarking scripts)

### Installing Dependencies

**macOS (Homebrew):**
```bash
brew install cmake open-mpi libomp
```

**Ubuntu / Debian:**
```bash
sudo apt update
sudo apt install -y build-essential cmake openmpi-bin libopenmpi-dev python3
```

---

## 5. Building the Project

Clone the repository and compile in **Release (`-O3`)** mode (important for accurate performance benchmarking):

```bash
git clone https://github.com/SUA0649/Distributed-High-Resolution-Image-Processing.git
cd Distributed-High-Resolution-Image-Processing

cmake -S src -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

> **macOS note:** If CMake cannot locate Homebrew's `libomp`, pass its prefix explicitly:
> ```bash
> cmake -S src -B build -DCMAKE_BUILD_TYPE=Release \
>   -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I$(brew --prefix libomp)/include" \
>   -DOpenMP_CXX_LIB_NAMES="omp" \
>   -DOpenMP_omp_LIBRARY="$(brew --prefix libomp)/lib/libomp.dylib"
> cmake --build build -j
> ```

This produces the primary executable `build/hybrid` (plus the local test executable `build/testing`).

---

## 6. Running & Reproducing Results

### A. Single-Image Execution (Quick Verification)

`build/hybrid` supports three execution modes using the included sample images in `raw_data/`:

1. **Compare Mode (Sequential vs. Hybrid MPI + OpenMP side-by-side):**
   ```bash
   # Gaussian Blur (sigma = 2.0)
   mpirun -np 4 ./build/hybrid raw_data/Nature.bmp gaussian out_gaussian.bmp 2.0 --compare

   # Image Sharpening (strength = 1.0)
   mpirun -np 4 ./build/hybrid raw_data/Nature.bmp sharpen out_sharpen.bmp 1.0 --compare

   # Sobel Edge Detection
   mpirun -np 4 ./build/hybrid raw_data/Nature.bmp sobel out_sobel.bmp --compare
   ```

2. **Hybrid MPI + OpenMP Mode Only** (requires `-np >= 2`: 1 Master + `P - 1` Workers):
   ```bash
   mpirun -np 4 ./build/hybrid raw_data/Nature.bmp sobel out_sobel.bmp
   ```

3. **Sequential Baseline Mode Only** (single process, single thread):
   ```bash
   ./build/hybrid raw_data/Nature.bmp sobel out_sobel_seq.bmp --seq
   ```

*(Optional)* Control the number of OpenMP threads per MPI worker using `OMP_NUM_THREADS`:
```bash
OMP_NUM_THREADS=4 mpirun -np 4 ./build/hybrid raw_data/Nature.bmp gaussian out.bmp 2.0 --compare
```

---

### B. Reproducing Full Multi-Resolution Dataset Benchmarks

Because the 250-image benchmark dataset is ~2.1 GB, `dataset/` and `benchmark_results/` are excluded from Git via `.gitignore`. You can reproduce the full dataset benchmark on your own image collection (or any multi-resolution set of JPG/PNG/BMP images):

1. **Prepare canonical 24-bit BMPs** (places validated BMPs in `dataset/`):
   ```bash
   # Put raw images in dataset_raw/ (or pass --input /path/to/images)
   python3 scripts/prepare_dataset.py --input dataset_raw --output dataset
   ```
   *(On macOS, `prepare_dataset.py` uses `/usr/bin/sips` for non-BMP formats; canonical 24/32-bit BMPs are normalized directly in pure Python on any OS.)*

2. **Run the automated batch benchmark** (runs `mpirun -np 4 ./build/hybrid compare ...` across every image and operator):
   ```bash
   python3 scripts/benchmark_dataset.py \
     --dataset dataset \
     --binary build/hybrid \
     --np 4 \
     --filters gaussian sharpen sobel \
     --gaussian-sigma 2.0 \
     --sharpen-strength 1.0 \
     --out-dir benchmark_results
   ```

3. **Inspect generated results** in `benchmark_results/`:
   - `per_image_results.csv` — per-image Sequential vs. Hybrid timings and speedup
   - `summary.csv` & `summary.md` — collective totals per operator
   - `summary_by_resolution.csv` — breakdown stratified by image resolution

---

## 7. Summary of Benchmark Results & Conclusion

Evaluated across **250 canonical 24-bit BMP images** stratified across 5 resolution tiers (`800x600`, `1024x768`, `1920x1080`, `2560x1440`, `3840x2160` — 50 images per tier, **750 total paired runs**, `mpirun -np 4`, Release `-O3`):

| Operator | Images | Total Seq. Time (s) | Total Parallel Time (s) | Time Saved (s) | Collective Improvement | Collective Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gaussian Blur** (`sigma=2.0`) | 250 | 434.3562 | 13.2498 | 421.1064 | 96.95% | **32.78x** |
| **Image Sharpening** (`strength=1.0`) | 250 | 3.2515 | 3.0466 | 0.2049 | 6.30% | **1.07x** |
| **Sobel Edge Detection** | 250 | 1032.2399 | 21.0779 | 1011.1620 | 97.96% | **48.97x** |
| **Overall (All Operators)** | **250** | **1469.8476** | **37.3743** | **1432.4733** | **97.46%** | **39.33x** |

### Key Takeaways
- **Massive acceleration on compute-dense kernels:** Sobel Edge Detection reaches **48.97x** collective speedup (peaking at **54.09x** on 4K `3840x2160` images) and Separable Gaussian Blur achieves **32.78x** (peaking at **35.45x** on 4K).
- **Communication-vs-computation crossover:** Lightweight 5-point Laplacian sharpening takes only ~1.8–3.0 ms sequentially at low resolutions, where MPI scatter/gather overhead dominates (`0.27x`–`0.47x`), reaches break-even around Full HD/2K (`0.95x`–`0.97x`), and delivers a clear **1.60x speedup (37.51% faster)** at **4K (`3840x2160`)**.
- **Conclusion:** Combining MPI horizontal halo-row decomposition with cache-friendly OpenMP multithreading reduces the 250-image benchmark from **~24.5 minutes** sequentially to **37.37 seconds** (**39.33x overall speedup**).
