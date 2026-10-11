#ifndef GAUSSIAN_BLUR_H
#define GAUSSIAN_BLUR_H

#include "image_handler.hpp" // Include whatever header your ImageHandler uses

// Declare the function inside the namespace
namespace sequential {
    void applyGaussianBlur(common::ImageHandler& imageHandler, float sigma);
}

#endif