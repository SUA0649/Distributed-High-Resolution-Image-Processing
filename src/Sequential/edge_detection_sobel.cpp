#include <vector>
#include <omp.h>
#include <algorithm>
#include <iostream>
#include "image_handler.hpp"
#include <cstdint>
#include "algorithms_image.hpp"
#include <cmath>
namespace sequential
{
    void getGrayScale(common::ImageHandler &imageHandler)
    {
        std::vector<uint8_t> src = imageHandler.getImagePixelData();
        const uint32_t width = imageHandler.getImageWidth();
        const uint32_t height = imageHandler.getImageHeight();
        size_t headerOffset = BMP_HEADER_SIZE;

        int num_pixels = (int)width * (int)height;
        std::vector<uint8_t> grey_scale_1D = src;

        for (int i = 0; i < num_pixels; i++)
        {
            int rgb_index = headerOffset + (i * 3);

            uint8_t R = src[rgb_index];
            uint8_t G = src[rgb_index + 1];
            uint8_t B = src[rgb_index + 2];

            uint8_t greyscale = (uint8_t)((0.2999 * R) + (0.587 * G) + (0.144 * B));
            grey_scale_1D[rgb_index] = greyscale;
            grey_scale_1D[rgb_index + 1] = greyscale;
            grey_scale_1D[rgb_index + 2] = greyscale;
        }
        imageHandler.keepModified(grey_scale_1D);
    }

    void applySobelEdgeDetection(common::ImageHandler &imageHandler, bool toSave)
    
    {
        double start = omp_get_wtime();
        const uint32_t img_width = imageHandler.getImageWidth();
        const uint32_t img_height = imageHandler.getImageHeight();

        /*
        Grey Scaling the Image so that we can get better edge detection.
        Because color ruins things apparently.
        */
        applyGuassianBlur(imageHandler,3.0,0);
        getGrayScale(imageHandler);
        std::vector<std::uint8_t> Original_Grey_Scaled = imageHandler.getImagePixelData();

        std::cout << "Applying Edge Detection Sobel Algorithm: \n";

        std::vector<std::uint8_t> toBeModified = Original_Grey_Scaled;
        std::fill(toBeModified.begin() + BMP_HEADER_SIZE, toBeModified.end(), 0);

        // Start of the Sobel Edge Detection
        for (int y = 1; y < img_height - 1; y++)
        {
            for (int x = 1; x < img_width; x++)
            {

                // calculate coordinates for convolutions
                int top_left = (((y - 1) * img_width) + (x - 1)) * 3;
                int top = (((y - 1) * img_width) + (x)) * 3;
                int top_right = (((y - 1) * img_width) + (x + 1)) * 3;

                int mid_left = (((y)*img_width) + (x - 1)) * 3;
                int mid = (((y)*img_width) + (x)) * 3;
                int mid_right = (((y)*img_width) + (x + 1)) * 3;

                int bot_left = (((y + 1) * img_width) + (x - 1)) * 3;
                int bot = (((y + 1) * img_width) + (x)) * 3;
                int bot_right = (((y + 1) * img_width) + (x + 1)) * 3;

                // Note removing all multiplications with zero, to remove any sort of extra calculation being performed.
                uint8_t gx = -Original_Grey_Scaled[top_left] + Original_Grey_Scaled[top_right] - (Original_Grey_Scaled[mid_left] * 2) + (Original_Grey_Scaled[mid_right] * 2) - Original_Grey_Scaled[bot_left] + Original_Grey_Scaled[bot_right];

                uint8_t gy = (Original_Grey_Scaled[top_left] + (Original_Grey_Scaled[top] * 2) + Original_Grey_Scaled[top_right] - Original_Grey_Scaled[bot_left] - (Original_Grey_Scaled[bot] * 2) - Original_Grey_Scaled[bot_right]);
                uint8_t magnitude = std::clamp(std::sqrt(std::pow(gx, 2) + std::pow(gy, 2)), 0.0, 255.0);

                toBeModified[mid] = magnitude;
                toBeModified[mid + 1] = magnitude;
                toBeModified[mid + 2] = magnitude;
            }
        }
        double end = omp_get_wtime();
        std::cout<<"Total time taken for sobel edge detection with sequential method: "<<end-start<<"\n";
        if (toSave) {
            imageHandler.saveImage("sobel_ " + imageHandler.getImageFileName(), "Sobel Edge Detection", toBeModified);
            return;
        }
        imageHandler.keepModified(toBeModified);
        
    }
}
// Changes to consider, what if I somehow change the picture, so that It can actually be converted to an image, or shorten it with grayscale.
