#include "image_handler.hpp"
#include <vector>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>

namespace parallel {
    
    void applyImageSharpening(common::ImageHandler& imageHandler, float strength = 1.0f, bool toSave = true) {
        const uint32_t width = imageHandler.getImageWidth();
        const uint32_t height = imageHandler.getImageHeight();                      
        
        std::vector<uint8_t> src = imageHandler.getImagePixelData();
        std::vector<uint8_t> toBeModified = src;
        
        auto getByteIndex = [width](int x, int y, int channelOffset) -> size_t {
            size_t headerOffset = BMP_HEADER_SIZE;
            size_t pixelIndex = (static_cast<size_t>(y) * width + x) * 3;
            return headerOffset + pixelIndex + channelOffset;
        };

        std::cout << "Applying Parallel Image Sharpening with OpenMP (3x3 Kernel)..." << '\n';

        // 3x3 Sharpening kernel
        // Center weight: 1.0f + 4.0f * strength
        // Adjacent neighbors: -strength
        // Sum of all weights = 1.0f (preserves overall image brightness)
        const float kernel[3][3] = {
            {  0.0f,     -strength,                 0.0f     },
            { -strength,  1.0f + 4.0f * strength, -strength },
            {  0.0f,     -strength,                 0.0f     }
        };

        double t0 = omp_get_wtime();

        // Parallelize across rows using OpenMP.
        // Each thread works on independent contiguous blocks of rows, ensuring no race conditions.
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < static_cast<int>(height); ++y) {
            for (int x = 0; x < static_cast<int>(width); ++x) {
                for (int channel = 0; channel < 3; ++channel) {
                    float sharpenedValue = 0.0f;

                    for (int ky = -1; ky <= 1; ++ky) {
                        int neighborY = std::clamp(y + ky, 0, static_cast<int>(height) - 1);
                        
                        for (int kx = -1; kx <= 1; ++kx) {
                            int neighborX = std::clamp(x + kx, 0, static_cast<int>(width) - 1);
                            size_t actualIndex = getByteIndex(neighborX, neighborY, channel);
                            uint8_t originalValue = src[actualIndex];

                            sharpenedValue += originalValue * kernel[ky + 1][kx + 1];
                        }
                    }

                    int clamped = std::clamp(static_cast<int>(std::round(sharpenedValue)), 0, 255);
                    size_t dst = getByteIndex(x, y, channel);
                    toBeModified[dst] = static_cast<uint8_t>(clamped);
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
