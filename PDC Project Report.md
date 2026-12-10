# Distributed High-Resolution Image Processing
### Using Hybrid MPI + OpenMP Parallelism
**Course:** Parallel and Distributed Computing (PDC)  
**Project Repository:** `Distributed-High-Resolution-Image-Processing`  
**Date:** November 2026
### Group Members
| Role / Focus                                                    | Name                  | Roll Number |
| :-------------------------------------------------------------- | :-------------------- | :---------- |
| Module Unification, MPI+OpenMP Framework & Sobel Edge Detection | `Shaheer Uddin Ahmed` | `23K-0649`  |
| Gaussian Blur (Sequential & Separable Parallel)                 | `M. Faizan Jawaid`    | `23K-0688`  |
| Image Sharpening (5-Point Laplacian Stencil)                    | `M. Yahya Shaikh`     | `23K-0718`  |

---

## Section 01 — Introduction

### 1.1 Problem Statement
Modern imaging pipelines—spanning medical imaging, satellite telemetry, autonomous perception, and digital media—routinely process high-resolution raster images containing millions of pixels across multiple color channels. Applying neighborhood-based spatial filters (such as large-radius Gaussian blurring, image sharpening, and multi-stage edge detection) requires performing dozens to hundreds of floating-point operations per pixel per channel.

On a single-threaded sequential CPU, these convolution workloads scale linearly with pixel count ($W \times H$) and quadratically with kernel size ($(2r + 1)^2$). For example, a 2D Gaussian blur with $\sigma = 3.0$ requires a $19 \times 19$ kernel (361 multiply-accumulate operations per channel per pixel), taking tens of seconds sequentially on even a single mid-to-high-resolution BMP image—and becoming prohibitive when processing large multi-image datasets.

### 1.2 Motivation & Need for the Product
This project builds a **Distributed High-Resolution Image Processing** engine in C++17 that accelerates spatial image filtering by combining **distributed-memory parallelism (MPI)** with **shared-memory multithreading (OpenMP)**:
- **Scalability beyond a single node:** MPI partitions large images across multiple processes so memory and compute load can be distributed across cores or cluster nodes.
- **Fine-grained intra-node acceleration:** OpenMP saturates all CPU threads within each MPI worker process over contiguous memory rows.
- **Unified benchmarking & reproducibility:** A single executable (`hybrid`) supports sequential execution (`--seq`), distributed hybrid execution (`mpirun`), and automated side-by-side performance comparison (`--compare`), enabling rigorous evaluation across individual images and full datasets.

---

## Section 02 — Methodologies Used

All image operators operate on **24-bit uncompressed Windows BMP** images managed by `common::ImageHandler` (`src/common/image_handler.hpp`, `src/common/image_handler.cpp`). Rather than storing pixels in a fragmented 2D vector, pixel buffers are stored in a **contiguous 1D `std::vector<uint8_t>`** preceded by the 54-byte BMP header (`BMP_HEADER_SIZE = 54`), mapping any coordinate $(x, y, c)$ to:

$$\text{index}(x, y, c) = 54 + (y \cdot W + x) \cdot 3 + c, \quad c \in \{0, 1, 2\}$$

This layout maximizes spatial cache locality during row-wise traversal and enables zero-copy pointer offsets during MPI communication.

### 2.1 Gaussian Blur (`gaussian_blur.cpp`)
Gaussian blur smooths high-frequency noise by convolving each pixel with weights sampled from a 2D Gaussian distribution controlled by $\sigma$:
- **Kernel sizing:** Radius $r = \lceil 3\sigma \rceil$, kernel dimension $k = 2r + 1$.
- **Boundary handling:** Out-of-bounds neighbor coordinates are clamped to $[0, W - 1]$ and $[0, H - 1]$ via `std::clamp`.
- **Sequential implementation (`sequential::applyGuassianBlur`):** Constructs a normalized $(2r+1) \times (2r+1)$ 2D kernel and performs direct 2D convolution per pixel and channel, resulting in $O(W \cdot H \cdot (2r + 1)^2)$ work.
- **Parallel algorithmic optimization (`parallel::applyGuassianBlur`):** Exploits the **mathematical separability** of the 2D Gaussian kernel—factoring the $(2r+1) \times (2r+1)$ convolution into two consecutive 1D passes (a horizontal pass into an intermediate `temp` buffer followed by a vertical pass into `toBeModified`):

$$G(x, y) = G_1(x) \cdot G_1(y), \quad G_1(k) = \frac{e^{-k^2 / (2\sigma^2)}}{\sum_{i=-r}^{r} e^{-i^2 / (2\sigma^2)}}$$

This reduces per-pixel operations from $(2r + 1)^2$ to $2(2r + 1)$ (e.g., for $\sigma = 2.0, k = 13$, from 169 down to 26 multiply-accumulates per channel), before applying OpenMP row parallelism.

### 2.2 Image Sharpening (`image_sharpening.cpp`)
Image sharpening enhances fine edges and local contrast using a **$3 \times 3$ 4-neighbor (5-point) Laplacian stencil** parameterized by sharpening `strength` ($s$):

$$K_{\text{sharpen}} = \begin{bmatrix} 0 & -s & 0 \\ -s & 1 + 4s & -s \\ 0 & -s & 0 \end{bmatrix}$$

- The weights sum to $1$, preserving the image's overall brightness.
- **Stencil optimization:** Because the four corner weights are always zero, both sequential and parallel implementations skip corner reads entirely and evaluate only the 5 non-zero stencil positions:
  $$\text{out}(x, y, c) = \text{clamp}\!\left(\text{round}\big((1 + 4s) \cdot I(x, y, c) - s \cdot [I_{\text{up}} + I_{\text{down}} + I_{\text{left}} + I_{\text{right}}]\big),\, 0,\, 255\right)$$
- Vertical neighbor clamping (`yUp`, `yDown`) is hoisted to the row loop, horizontal clamping (`xLeft`, `xRight`) to the pixel loop, and the 5 base byte offsets are computed once and reused across all 3 RGB channels.

### 2.3 Sobel Edge Detection (`edge_detection_sobel.cpp`)
Edge detection is implemented as a three-stage pipeline in `applySobelEdgeDetection`:
1. **Gaussian Pre-Smoothing:** Calls `applyGuassianBlur(imageHandler, 3.0f, false)` ($\sigma = 3.0 \Rightarrow r = 9$, $19 \times 19$ kernel) to suppress pixel-level noise that would otherwise trigger false edges.
2. **Luminance Grayscale Conversion (`getGrayScale`):** Reduces color channels to intensity using weighted luminance coefficients:
   $$Y = 0.2999 \cdot R + 0.587 \cdot G + 0.144 \cdot B$$
   storing the grayscale value uniformly across the pixel's RGB bytes.
3. **Sobel Gradient Operator:** Convolves the smoothed grayscale buffer with horizontal ($G_x$) and vertical ($G_y$) $3 \times 3$ Sobel derivative masks (omitting zero-weight terms to avoid redundant arithmetic):

$$G_x = \begin{bmatrix} -1 & 0 & +1 \\ -2 & 0 & +2 \\ -1 & 0 & +1 \end{bmatrix}, \qquad G_y = \begin{bmatrix} +1 & +2 & +1 \\ 0 & 0 & 0 \\ -1 & -2 & -1 \end{bmatrix}$$

The edge strength at each interior pixel is computed as gradient magnitude $M = \text{clamp}(\sqrt{G_x^2 + G_y^2},\, 0,\, 255)$ and written back to all 3 channels.

---

## Section 03 — OpenMP and MPI Concepts & Integration

The unified driver (`src/mpi_main.cpp`) implements a **two-level Hybrid MPI + OpenMP** execution model that combines coarse-grained distributed-memory parallelism with fine-grained shared-memory parallelism.

```text
+-----------------------------------------------------------------------+
|                         Rank 0 (Master Process)                       |
|  1. Load 24-bit BMP from disk (ImageHandler::loadFromPath)            |
|  2. MPI_Bcast metadata (width, height, filterId, param)               |
|  3. Compute row partitions + halo overlap -> MPI_Scatterv strips      |
+-----------------------------------------------------------------------+
         |                         |                         |
         v (Strip + Halo)          v (Strip + Halo)          v (Strip + Halo)
+-----------------+       +-----------------+       +-----------------+
| Rank 1 (Worker) |       | Rank 2 (Worker) |       | Rank k (Worker) |
| OpenMP threads  |       | OpenMP threads  |       | OpenMP threads  |
| process rows    |       | process rows    |       | process rows    |
+-----------------+       +-----------------+       +-----------------+
         |                         |                         |
         +------------ MPI_Gatherv (owned rows only) --------+
                                   |
                                   v
+-----------------------------------------------------------------------+
|                   Rank 0: Assemble & Save Output BMP                  |
|                   MPI_Reduce timing stats & Comparison                |
+-----------------------------------------------------------------------+
```

### 3.1 MPI Concepts Used (Distributed Memory)
- **Thread-Safe Initialization (`MPI_Init_thread`):** Initialized with `MPI_THREAD_FUNNELED` so that only the main thread of each rank invokes MPI routines while OpenMP threads accelerate local computation.
- **Master–Worker Architecture:** Rank `0` handles disk I/O (`loadFromPath`, `saveToPath`) and coordination, while ranks `1 .. P-1` (`numWorkers = commSize - 1`) perform parallel image processing.
- **Metadata Synchronization (`MPI_Bcast`):** Rank `0` broadcasts load status, `width`, `height`, `filterId`, and filter `param` to all worker ranks.
- **1D Horizontal Domain Decomposition with Ghost/Halo Rows:**
  - Image rows are partitioned evenly across `numWorkers`, assigning `base + (w < rem ? 1 : 0)` owned rows per worker.
  - Because stencil/convolution kernels read neighboring rows above and below each pixel, each worker is also sent **halo (ghost) rows** computed by `computeHaloRadius`:
    - Gaussian Blur: $\lceil 3\sigma \rceil$ rows
    - Image Sharpening: $1$ row
    - Sobel Edge Detection: $10$ rows ($9$ rows for the $\sigma=3.0$ Gaussian pre-blur $+ 1$ row for the $3 \times 3$ Sobel pass)
- **Variable-Size Scatter & Gather (`MPI_Scatterv` / `MPI_Gatherv`):**
  - `MPI_Scatterv` sends `topHalo + owned + bottomHalo` rows to each worker, wrapped via `ImageHandler::setChunkData`.
  - After processing, workers skip `myTopHalo * rowBytes` and return **only their `owned` rows** via `MPI_Gatherv`, ensuring exact stitching without boundary artifacts.
- **Performance Reduction (`MPI_Reduce`):** Aggregates per-worker OpenMP compute times (`MPI_MAX` and `MPI_SUM`) to Rank `0` for accurate parallel profiling using `MPI_Wtime()`.

### 3.2 OpenMP Concepts Used (Shared Memory)
- **Row-Wise Loop Parallelism (`#pragma omp parallel for schedule(static)`):** Applied to the outer `y` loop in both passes of `parallel::applyGuassianBlur` and in `parallel::applyImageSharpening`. Static scheduling assigns contiguous blocks of rows to each thread, maximizing L1/L2 cache hit rates and avoiding false sharing.
- **2D Loop Collapse (`#pragma omp parallel for collapse(2)`):** Used in `parallel::applySobelEdgeDetection` over `(y, x)` to expose finer-grained parallelism across interior pixels, alongside `#pragma omp parallel for` in `parallel::getGrayScale`.
- **Race-Free Double Buffering:** All parallel operators read exclusively from a read-only source buffer (`src` / `Original_Grey_Scaled`) and write to disjoint locations in a separate output buffer (`toBeModified` or `temp`), eliminating mutex locks and race conditions.
- **High-Resolution Timing (`omp_get_wtime`):** Used inside algorithm modules for thread-level kernel benchmarking.

---

## Section 04 — Individual Work Distribution

| Team Member | Assigned Modules & Files | Key Contributions |
| :--- | :--- | :--- |
| **`Shaheer Uddin Ahmed`** (`23K-0649`) | **Module Unification & Sobel Edge Detection**<br>• `src/common/image_handler.hpp` / `.cpp`<br>• `src/mpi_main.cpp`, `src/main.cpp`, `src/CMakeLists.txt`<br>• `src/Sequential/edge_detection_sobel.cpp`<br>• `src/Parallel/edge_detection_sobel.cpp` |<br>• Built the hybrid MPI + OpenMP driver (`mpi_main.cpp`) with halo-aware `MPI_Scatterv`/`MPI_Gatherv`, `--seq`, and `--compare` modes.<br>• Implemented sequential and OpenMP-parallel Sobel Edge Detection (Gaussian pre-blur, luminance grayscale, $G_x$/$G_y$ gradient magnitude). |
| **`M. Faizan Jawaid`** (`23K-0688`) | **Gaussian Blur**<br>• `src/Sequential/gaussian_blur.cpp`<br>• `src/Parallel/gaussian_blur.cpp` | • Designed the unified `common::ImageHandler` 1D BMP pipeline and `setChunkData` chunk wrapper.<br> • Implemented dynamic $\sigma$-driven 2D Gaussian kernel generation and edge clamping.<br>• Optimized the parallel implementation using **kernel separability** (two 1D horizontal/vertical passes) with `#pragma omp parallel for schedule(static)`. |
| **`M. Yahya Shaikh`** (`23K-0718`) | **Image Sharpening**<br>• `src/Sequential/image_sharpening.cpp`<br>• `src/Parallel/image_sharpening.cpp` | • Implemented 3×3 4-neighbor (5-point) Laplacian stencil sharpening with configurable `strength`.<br>• Optimized coordinate clamping, zero-corner skipping, shared RGB base-offset lookup, and static OpenMP row scheduling. |

---

## Section 05 — Results & Conclusion

### 5.1 Experimental Setup
- **Hardware / Runtime:** Local multi-core macOS environment, compiled in **Release (`-O3`)** mode via CMake (`CMAKE_BUILD_TYPE=Release`), executed with `mpirun -np 4` (**1 Master + 3 Workers**, each running OpenMP worker threads).
- **Dataset Mounted:** **250 canonical 24-bit uncompressed BMP images** extracted and normalized via `scripts/prepare_dataset.py` (`dataset/`, 2.1 GB total) evenly stratified across **5 resolution tiers** (50 images per tier):
  - `800x600` (0.48 MP)
  - `1024x768` (0.79 MP)
  - `1920x1080` (2.07 MP, Full HD)
  - `2560x1440` (3.69 MP, 2K)
  - `3840x2160` (8.29 MP, 4K UHD)
- **Benchmark Methodology:** Executed `scripts/benchmark_dataset.py` running `mpirun -np 4 ./build/hybrid compare ...` across all 250 images × 3 operators (**750 total paired Sequential vs. Hybrid runs**):
  - **Gaussian Blur:** `sigma = 2.0` (13×13 kernel, halo = 6 rows)
  - **Image Sharpening:** `strength = 1.0` (3×3 5-point Laplacian stencil, halo = 1 row)
  - **Sobel Edge Detection:** `sigma = 3.0` Gaussian pre-blur + Grayscale + 3×3 Sobel (halo = 10 rows)

### 5.2 Collective Dataset Results (250 Images, 750 Paired Runs)

| Operator | Images | Total Seq. Time (s) | Total Parallel Time (s) | Time Saved (s) | Collective Improvement | Collective Speedup | Mean Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gaussian Blur** (`sigma=2.0`) | 250 | `434.3562` | `13.2498` | `421.1064` | `96.95%` | `32.78x` | `29.19x` |
| **Image Sharpening** (`strength=1.0`) | 250 | `3.2515` | `3.0466` | `0.2049` | `6.30%` | `1.07x` | `0.96x` |
| **Sobel Edge Detection** | 250 | `1032.2399` | `21.0779` | `1011.1620` | `97.96%` | `48.97x` | `45.53x` |
| **Overall (All Operators)** | **250** | **`1469.8476`** | **`37.3743`** | **`1432.4733`** | **`97.46%`** | **`39.33x`** | **—** |

Across the full 250-image workload, total compute time dropped from **1,469.85 seconds (~24.5 minutes)** sequentially to **37.37 seconds** using the Hybrid MPI+OpenMP pipeline—saving **1,432.47 seconds** (**97.46% reduction / 39.33× collective speedup**).

### 5.3 Scaling Breakdown by Resolution Tier (50 Images per Tier)

| Resolution  | Operator             | Images | Total Seq. Time (s) | Total Parallel Time (s) | Time Saved (s) | Collective Improvement | Collective Speedup |
| :---------- | :------------------- | :----: | :-----------------: | :---------------------: | :------------: | :--------------------: | :----------------: |
| `800x600`   | Gaussian Blur        |   50   |      `13.4521`      |        `0.7069`         |   `12.7452`    |        `94.75%`        |      `19.03x`      |
| `800x600`   | Image Sharpening     |   50   |      `0.0928`       |        `0.3387`         |   `-0.2459`    |       `-264.98%`       |      `0.27x`       |
| `800x600`   | Sobel Edge Detection |   50   |      `32.4084`      |        `0.9527`         |   `31.4557`    |        `97.06%`        |      `34.02x`      |
| `1024x768`  | Gaussian Blur        |   50   |      `22.1744`      |        `0.9053`         |   `21.2691`    |        `95.92%`        |      `24.49x`      |
| `1024x768`  | Image Sharpening     |   50   |      `0.1530`       |        `0.3255`         |   `-0.1725`    |       `-112.75%`       |      `0.47x`       |
| `1024x768`  | Sobel Edge Detection |   50   |      `53.3512`      |        `1.3281`         |   `52.0231`    |        `97.51%`        |      `40.17x`      |
| `1920x1080` | Gaussian Blur        |   50   |      `59.0284`      |        `1.9009`         |   `57.1275`    |        `96.78%`        |      `31.05x`      |
| `1920x1080` | Image Sharpening     |   50   |      `0.4319`       |        `0.4565`         |   `-0.0246`    |        `-5.70%`        |      `0.95x`       |
| `1920x1080` | Sobel Edge Detection |   50   |     `139.8086`      |        `3.4547`         |   `136.3539`   |        `97.53%`        |      `40.47x`      |
| `2560x1440` | Gaussian Blur        |   50   |     `104.6872`      |        `3.1076`         |   `101.5796`   |        `97.03%`        |      `33.69x`      |
| `2560x1440` | Image Sharpening     |   50   |      `0.7755`       |        `0.8022`         |   `-0.0267`    |        `-3.44%`        |      `0.97x`       |
| `2560x1440` | Sobel Edge Detection |   50   |     `248.3747`      |        `5.0209`         |   `243.3538`   |        `97.98%`        |      `49.47x`      |
| `3840x2160` | Gaussian Blur        |   50   |     `235.0141`      |        `6.6291`         |   `228.3850`   |        `97.18%`        |      `35.45x`      |
| `3840x2160` | Image Sharpening     |   50   |      `1.7983`       |        `1.1237`         |    `0.6746`    |        `37.51%`        |      `1.60x`       |
| `3840x2160` | Sobel Edge Detection |   50   |     `558.2970`      |        `10.3215`        |   `547.9755`   |        `98.15%`        |      `54.09x`      |

### 5.4 Key Observations & Conclusion
1. **Compute-Intensive Kernels Achieve Massive Gains:** Gaussian Blur (`32.78x` collective) and Sobel Edge Detection (`48.97x` collective, peaking at **`54.09x` on 4K images**) benefit both from hybrid MPI+OpenMP parallelism and the 2D-to-1D separable Gaussian decomposition, turning multi-minute sequential batches into sub-minute runs.
2. **Amdahl's Law & Communication-to-Computation Crossover (Image Sharpening):** Because the 5-point Laplacian stencil requires only 5 reads per pixel, sequential processing takes just `~1.8–3.0 ms` on `800x600` and `1024x768` images. At low resolutions, `MPI_Scatterv` and `MPI_Gatherv` serialization/IPC overhead exceeds the compute savings (`0.27x`–`0.47x`). Around `1920x1080`–`2560x1440` (`0.95x`–`0.97x`), computation balances communication, and at **4K (`3840x2160`)**, hybrid parallelism achieves a clear **`37.51%` speedup (`1.60x`)**—directly validating why distributed hybrid processing targets **high-resolution** imagery.
3. **Scaling Trend with Resolution:** Every operator improves monotonically in parallel efficiency as resolution increases from `800x600` to `3840x2160`, confirming that larger pixel workloads amortize MPI halo distribution and thread-fork overhead.

In conclusion, combining MPI horizontal domain decomposition (with halo-row exchange) and OpenMP cache-friendly row-level multithreading over a contiguous 1D BMP representation delivers a **39.33× collective speedup (97.46% time reduction)** across 250 multi-resolution images while highlighting the exact computational-density thresholds where distributed processing excels.
