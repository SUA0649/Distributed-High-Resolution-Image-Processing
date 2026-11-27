#include "image_handler.hpp"
#include "algorithms_image.hpp"
#include <vector>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>

namespace parallel {

    void applyImageSharpening(common::ImageHandler& imageHandler, float strength, bool toSave) {
        const uint32_t width = imageHandler.getImageWidth();
        const uint32_t height = imageHandler.getImageHeight();
        const int maxX = static_cast<int>(width) - 1;
        const int maxY = static_cast<int>(height) - 1;

        // Read directly via const reference instead of copying the entire image buffer.
        // We only need one writable copy to preserve the 54-byte BMP header
        // and store the sharpened output safely while threads read from src.
        const std::vector<uint8_t>& src = imageHandler.getImagePixelData();
        std::vector<uint8_t> toBeModified = src;

        // Helper to find the starting byte index of pixel (x, y) in the 1D BMP buffer
        auto getPixelBaseIndex = [width](int x, int y) -> size_t {
            return BMP_HEADER_SIZE + (static_cast<size_t>(y) * width + x) * 3;
        };

        std::cout << "Applying Parallel Image Sharpening with OpenMP (5-Point Laplacian Stencil)..." << '\n';

        // 3x3 Sharpening kernel (4-neighbor Laplacian):
        //   [  0,       -strength,         0       ]
        //   [ -strength, 1 + 4*strength,  -strength]
        //   [  0,       -strength,         0       ]
        // Sum of weights = 1.0f, which preserves overall image brightness.
        // Because the 4 corners are always 0, we skip them and only sample the 5 non-zero pixels
        const float centerWeight = 1.0f + 4.0f * strength;

        double t0 = omp_get_wtime();

        // Each thread writes to disjoint contiguous blocks of rows in toBeModified
        // and only reads from src, so there are no race conditions.
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < static_cast<int>(height); ++y) {
            // Clamp vertical neighbors once per row
            const int yUp = std::max(y - 1, 0);
            const int yDown = std::min(y + 1, maxY);

            for (int x = 0; x < static_cast<int>(width); ++x) {
                // Clamp horizontal neighbors once per pixel
                const int xLeft = std::max(x - 1, 0);
                const int xRight = std::min(x + 1, maxX);

                // Compute base byte offsets for the 5 stencil positions once for all 3 channels
                const size_t centerBase = getPixelBaseIndex(x, y);
                const size_t upBase     = getPixelBaseIndex(x, yUp);
                const size_t downBase   = getPixelBaseIndex(x, yDown);
                const size_t leftBase   = getPixelBaseIndex(xLeft, y);
                const size_t rightBase  = getPixelBaseIndex(xRight, y);

                for (int channel = 0; channel < 3; ++channel) {
                    const float center = static_cast<float>(src[centerBase + channel]);
                    const float neighborsSum = static_cast<float>(src[upBase + channel])
                                             + static_cast<float>(src[downBase + channel])
                                             + static_cast<float>(src[leftBase + channel])
                                             + static_cast<float>(src[rightBase + channel]);

                    // Equivalent to: (1 + 4*s)*center - s*up - s*down - s*left - s*right
                    const float sharpenedValue = centerWeight * center - strength * neighborsSum;

                    const int clamped = std::clamp(static_cast<int>(std::round(sharpenedValue)), 0, 255);
                    toBeModified[centerBase + channel] = static_cast<uint8_t>(clamped);
                }
            }
        }

        double t1 = omp_get_wtime();

        std::cout << "Parallel Sharpening Time: " << (t1 - t0) << " s"
                  << " (strength=" << strength << ")\n";

        if (toSave) {
            imageHandler.saveImage("sharpened_par_" + imageHandler.getImageFileName(), "Sharpened", toBeModified);
            return;
        }
        imageHandler.keepModified(toBeModified);
    }
}
