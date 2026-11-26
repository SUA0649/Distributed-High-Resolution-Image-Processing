#include "image_handler.hpp"

#include <iostream>
#include <filesystem>
#include <string>

namespace sequential {
    void applyGuassianBlur(common::ImageHandler& imageHandler,float sigma = 1.18f, bool toSave = true);
    void applySobelEdgeDetection(common::ImageHandler& imageHandler, bool toSave = true);
    void applyImageSharpening(common::ImageHandler& imageHandler, float strength = 1.0f, bool toSave = true);
}

namespace parallel {
    void applyGuassianBlur(common::ImageHandler& imageHandler,float sigma = 1.18f,bool toSave = true);
    void applyImageSharpening(common::ImageHandler& imageHandler, float strength = 1.0f, bool toSave = true);
    void applySobelEdgeDetection(common::ImageHandler &imageHandler, bool toSave = true);
}

static fs::path resolveDirectory(const std::string& dirName) {
    const std::vector<fs::path> candidates = {
        dirName,
        fs::path("..") / dirName,
        fs::path("../..") / dirName,
        fs::path("../../..") / dirName
    };
    for (const auto& p : candidates) {
        if (fs::exists(p) && fs::is_directory(p)) {
            return p;
        }
    }
    return fs::path("..") / dirName;
}

//Useful theory is that we are going to use 24 bit BMP image
//Each pixel is represnted by 3 bytes (1 byte for each color channel: Red, Green, Blue)

int main(int argc, char** argv){
    if(argc < 2){
        std::cerr << "Usage: " << argv[0] << " <image_filename>" << '\n';
        return 1;
    }

    fs::path loadDir = resolveDirectory("raw_data");
    fs::path saveDir = loadDir.parent_path() / "transformed_data";
    if (!fs::exists(saveDir)) {
        fs::create_directories(saveDir);
    }

    common::ImageHandler imageHandler(loadDir.string(), saveDir.string());
    const std::string imageFilename = argv[1];


    if(imageHandler.loadImage(imageFilename)){
        std::cout << "Image loaded successfully!" << '\n';
        std::cout << "Image data size: " << imageHandler.getImageDataSize() << " bytes" << '\n';
    } else {
        std::cerr << "Failed to load image." << '\n';
    }

    //sequential::applyGuassianBlur(imageHandler,2.00, true);
    //parallel::applyGuassianBlur(imageHandler,2.00, true);       
    sequential::applySobelEdgeDetection(imageHandler);

    // Image Sharpening (Approach 1: 3x3 Convolution Kernel)
    // sequential::applyImageSharpening(imageHandler, 1.0f);
    // parallel::applyImageSharpening(imageHandler, 1.0f);
    parallel::applySobelEdgeDetection(imageHandler);
    return 0;
}