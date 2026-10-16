#include "image_handler.hpp"

namespace sequential{
        void getGrayScale(common::ImageHandler &imageHandler);
        void applySobelEdgeDetection(common::ImageHandler &imageHandler);
         void applyGuassianBlur(common::ImageHandler& imageHandler, float sigma, bool toSave);
         void applyImageSharpening(common::ImageHandler& imageHandler, float strength);
}