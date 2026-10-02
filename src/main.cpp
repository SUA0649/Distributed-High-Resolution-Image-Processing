#include "image_handler.hpp"

#include <iostream>
#include <filesystem>
#include <string>

namespace sequential {
    void applyGuassianBlur(common::ImageHandler& imageHandler,float sigma = 1.18f);
    void applySobelEdgeDetection(common::ImageHandler& imageHandler);
}

namespace parallel {
    void applyGuassianBlur(common::ImageHandler& imageHandler,float sigma = 1.18f);
}

const fs::path LOAD_RELATIVE_DATA_DIR = "../../raw_data";
const fs::path SAVE_RELATIVE_DATA_DIR = "../../transformed_data";

//Useful theory is that we are going to use 24 bit BMP image
//Each pixel is represnted by 3 bytes (1 byte for each color channel: Red, Green, Blue)

int main(int argc, char** argv){
    if(argc < 2){
        std::cerr << "Usage: " << argv[0] << " <image_filename>" << '\n';
        return 1;
    }

    common::ImageHandler imageHandler(LOAD_RELATIVE_DATA_DIR.string(), SAVE_RELATIVE_DATA_DIR.string());
    const std::string imageFilename = argv[1];


    if(imageHandler.loadImage(imageFilename)){
        std::cout << "Image loaded successfully!" << '\n';
        std::cout << "Image data size: " << imageHandler.getImageDataSize() << " bytes" << '\n';
    } else {
        std::cerr << "Failed to load image." << '\n';
    }

    //sequential::applyGuassianBlur(imageHandler,2.00);

    //parallel::applyGuassianBlur(imageHandler,2.00);       
    sequential::applySobelEdgeDetection(imageHandler);
    return 0;
}