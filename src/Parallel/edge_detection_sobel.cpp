#include "image_handler.hpp"
#include <vector>
#include <algorithm>
#include "gaussian_blur.hpp"
#include <iostream>
#include <cstdint>
#include <cmath>
namespace sequential
{
    void applySobelEdgeDetection(common::ImageHandler &imageHandler)
    {
        const uint32_t img_width = imageHandler.getImageWidth();
        const uint32_t img_height = imageHandler.getImageHeight();

        /*
        Grey Scaling the Image so that we can get better edge detection.
        Because color ruins things apparently.
        */
        imageHandler.makeGrayScale();
        std::cout << "Applying Edge Detection Sobel Algorithm: \n";


        sequential::applyGaussianBlur(imageHandler,10.00);
        std::vector<std::uint8_t> Original_Grey_Scaled = imageHandler.getImagePixelData();
        std::vector<std::uint8_t> toBeModified = imageHandler.getImagePixelData();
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


        imageHandler.saveImage("sobel_" + imageHandler.getImageFileName(), "Sobel Edge Detection", toBeModified);
    }
}

// Changes to consider, what if I somehow change the picture, so that It can actually be converted to an image, or shorten it with grayscale.
