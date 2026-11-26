#include "image_handler.hpp"

namespace sequential{
        void getGrayScale(common::ImageHandler &imageHandler);
        void applySobelEdgeDetection(common::ImageHandler &imageHandler, bool toSave = true);
        void applyGuassianBlur(common::ImageHandler& imageHandler, float sigma = 1.18f, bool toSave = true);
        void applyImageSharpening(common::ImageHandler& imageHandler, float strength = 1.0f, bool toSave = true);
}