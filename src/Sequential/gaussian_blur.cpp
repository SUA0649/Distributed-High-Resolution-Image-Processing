#include "image_handler.hpp"
#include <vector>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include "algorithms_image.hpp"
#include <omp.h>

namespace sequential{
    
    void applyGuassianBlur(common::ImageHandler& imageHandler, float sigma, bool toSave){
        const uint32_t width = imageHandler.getImageWidth();
        const uint32_t height = imageHandler.getImageHeight();                      
        //Copy 
        std::vector<uint8_t> src = imageHandler.getOriginalPixelData();
        //both src and modified will be used
        std::vector<uint8_t> toBeModified = src;
        
        

        //simple lambda function to get pixel index based on x and y coordinates
        //if you forgot how a lambda function works the first paramter in [] are to use the variables
        //from the outerscope of the function, the ones in () are its local variables, -> defines the return type
        auto getByteIndex = [width](int x,int y, int channelOffset) -> size_t {
            //To skip the first header
            size_t headerOffset = BMP_HEADER_SIZE;
            //Intuitive as (x*3 since each pixel has 3 values and in 1D, if y = 0 for each x increment skip multiples of 3 for the rgb to get the pixel index)
            //if y = 1, just offset via width but width doesnt account for rgb value so just multiply it by that
            //easier formula to understand (x*3 + y*width*3)
            size_t pixelIndex = (static_cast<size_t>(y)*width + x)*3;
            return headerOffset + pixelIndex + channelOffset;
        };

        std::cout<<"Applyinng GaussianBlur"<<'\n';

        //-----------
        // const float kernel[7][7] = {
        //     {0.0f/457.0f,  1.0f/457.0f,  2.0f/457.0f,  2.0f/457.0f,  2.0f/457.0f,  1.0f/457.0f, 0.0f/457.0f},
        //     {1.0f/457.0f,  3.0f/457.0f,  8.0f/457.0f, 11.0f/457.0f,  8.0f/457.0f,  3.0f/457.0f, 1.0f/457.0f},
        //     {2.0f/457.0f,  8.0f/457.0f, 25.0f/457.0f, 37.0f/457.0f, 25.0f/457.0f,  8.0f/457.0f, 2.0f/457.0f},
        //     {2.0f/457.0f, 11.0f/457.0f, 37.0f/457.0f, 56.0f/457.0f, 37.0f/457.0f, 11.0f/457.0f, 2.0f/457.0f},
        //     {2.0f/457.0f,  8.0f/457.0f, 25.0f/457.0f, 37.0f/457.0f, 25.0f/457.0f,  8.0f/457.0f, 2.0f/457.0f},
        //     {1.0f/457.0f,  3.0f/457.0f,  8.0f/457.0f, 11.0f/457.0f,  8.0f/457.0f,  3.0f/457.0f, 1.0f/457.0f},
        //     {0.0f/457.0f,  1.0f/457.0f,  2.0f/457.0f,  2.0f/457.0f,  2.0f/457.0f,  1.0f/457.0f, 0.0f/457.0f}
        // };

        // --- Build Gaussian kernel from sigma ---
        double t0 = omp_get_wtime();
        const int radius = static_cast<int>(std::ceil(3.0f * sigma));
        const int ksize  = 2 * radius + 1;
        const float twoSigmaSq = 2.0f * sigma * sigma;

        std::vector<std::vector<float>> kernel(ksize, std::vector<float>(ksize));
        float sum = 0.0f;

        for (int ky = -radius; ky <= radius; ++ky) {
            for (int kx = -radius; kx <= radius; ++kx) {
                float value = std::exp(-(kx*kx + ky*ky) / twoSigmaSq);
                kernel[ky + radius][kx + radius] = value;
                sum += value;
            }
        }
        for (int ky = 0; ky < ksize; ++ky)
            for (int kx = 0; kx < ksize; ++kx)
                kernel[ky][kx] /= sum;

        //now just going to each pixel apply changes via the kernel weights and lets goo
        //Skip the first and bottom, and leftmost and rightmost since look at kernel bruh
        //Apply the filter multiple times for better bluring

        for(int y = 0; y < (int)height ; ++y){
            for(int x = 0; x < (int)width ; ++x){
                for(int channel = 0 ; channel < 3 ; ++channel){
                    float blurredValue = 0.0f;
                    //Now for the 3x3 kernel around that pixel for each channel to aggreagate and 
                    //find the bluured value with the kernel weights

                    for(int ky = -radius; ky <= radius ; ky++){
                        int neighborY = std::clamp(y + ky, 0, (int)height - 1);
                        
                        for(int kx = -radius; kx <= radius ; kx++){
                            int neighborX = std::clamp(x + kx, 0, (int)width - 1);
                            size_t actualIndex = getByteIndex(neighborX,neighborY, channel);
                            uint8_t originalValue = src[actualIndex];

                            float weight = kernel[ky+radius][kx+radius];

                            blurredValue+= originalValue * weight;
                        }
                    }
                    int value = std::clamp((int)std::round(blurredValue), 0, 255);
                    size_t dst = getByteIndex(x, y, channel);
                    toBeModified[dst] = static_cast<uint8_t>(value);
                }
            }
        }

        
        double t1 = omp_get_wtime();

        std::cout << "Convolution: " << (t1 - t0) << " s"
                  <<" sigma=" << sigma
                  << ", kernel=" << ksize << "x" << ksize << ")\n";

        //-----------
        if(toSave){
            imageHandler.saveImage("gaussianed_" + imageHandler.getImageFileName(), "Gaussian_Blur", toBeModified);
            return;
        }

        //--------
        //Keep latest modification
        imageHandler.keepModified(toBeModified);

    }

}