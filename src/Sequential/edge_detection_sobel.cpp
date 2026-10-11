#include "image_handler.hpp"
#include<vector>
#include<iostream>
#include<cstdint>
#include<cmath>

namespace sequential{
    void applySobelEdgeDetection(common::ImageHandler& imageHandler){
        const uint32_t img_width =  imageHandler.getImageWidth();
        const uint32_t img_height = imageHandler.getImageHeight();
        
        std::vector<std::uint8_t> src = imageHandler.getImagePixelData();
        std::vector<std::uint8_t> toBeModified = imageHandler.getGrayScale();

        imageHandler.saveImage("grey_scale_"+imageHandler.getImageFileName(),"Grey Scaled",toBeModified);
    } 
}
