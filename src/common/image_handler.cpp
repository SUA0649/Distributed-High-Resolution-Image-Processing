#include "image_handler.hpp"
#include <iostream>
#include <fstream>

namespace common
{
    ImageHandler::ImageHandler(const std::string &loadtargetDirectory, const std::string &savetargetDirectory)
        : loadtargetDirectory(loadtargetDirectory), savetargetDirectory(savetargetDirectory)
    {
        if (!fs::exists(loadtargetDirectory))
        {
            std::cerr << "Error: Target directory does not exist: " << loadtargetDirectory << '\n';
            throw std::runtime_error("Target directory does not exist");
        }
        if (!fs::exists(savetargetDirectory))
        {
            std::cerr << "Error: Save target directory does not exist: " << savetargetDirectory << '\n';
            throw std::runtime_error("Save target directory does not exist");
        }
    }

    bool ImageHandler::isBMPImageFile(std::ifstream &file) const
    {

        // Check if valid bmp file
        char signature[2];
        if (file.read(signature, 2))
        {
            if (signature[0] == 'B' && signature[1] == 'M')
            {
                return true;
            }
            else
            {
                std::cerr << "Error: File is not a valid BMP image." << '\n';
                return false;
            }
        }
        else
        {
            std::cerr << "Error: Could not read file signature." << '\n';
            return false;
        }
    }

    bool ImageHandler::loadImage(const std::string &i_filename)
    {
        imageFileName = i_filename;
        loadedImagePath = loadtargetDirectory / i_filename;

        if (!fs::exists(loadedImagePath))
        {
            std::cerr << "Error: File does not exist: " << loadedImagePath << '\n';
            return false;
        }
        std::cout << "File exists, Loading Image: " << loadedImagePath << '\n';

        std::ifstream file(loadedImagePath, std::ios::binary);
        if (!file.is_open())
        {
            std::cerr << "Error: Could not open file: " << loadedImagePath << '\n';
            return false;
        }

        std::cout << "File loaded, checking if file is valid BMP image" << '\n';

        if (!isBMPImageFile(file))
        {
            return false;
        }

        // Reset bru
        file.seekg(0, std::ios::beg);

        uint8_t header[BMP_HEADER_SIZE];
        if (!file.read(reinterpret_cast<char *>(header), BMP_HEADER_SIZE))
        {
            std::cerr << "Error: Could not read BMP header from file: " << loadedImagePath << '\n';
            return false;
        }
        std::cout << header[0] << header[1] << header[2] << header[3] << header[4] << header[5] << header[6] << header[7] << header[8] << header[9] << header[10] << header[11] << header[12] << header[13] << header[14] << header[15] << header[16] << header[17] << header[18] << header[19] << header[20] << header[21] << header[22] << header[23] << '\n';

        imageWidth = *reinterpret_cast<uint32_t *>(&header[18]);
        imageHeight = *reinterpret_cast<uint32_t *>(&header[22]);

        // ig we should also check now that it is exactky 24 bits per pixel, since we are only supporting 24 bit bmp images
        uint16_t bitsPerPixel = *reinterpret_cast<uint16_t *>(&header[28]);
        if (bitsPerPixel != 24)
        {
            std::cerr << "Error: Only 24-bit BMP images are supported." << '\n';
            return false;
        }

        std::cout << "Valid BMP image, reading pixel data" << '\n';

        // reset the file reading pointer to beggining so we dont skip the two bytes
        file.seekg(0, std::ios::beg);

        // Read the entire file into a vector
        imagePixelData = std::vector<uint8_t>(std::istreambuf_iterator<char>(file), {});

        std::cout << "Read successfully, size: " << imagePixelData.size() << " bytes" << '\n';

        original_imagePixelData = imagePixelData;
        
        return true;
    }

    bool ImageHandler::saveImage(const std::string &o_filename, const std::string type, const std::vector<uint8_t> &modifiedPixelData)
    {

        fs::path finalOutputDir = savetargetDirectory / type;
        if (!fs::exists(finalOutputDir))
        {
            fs::create_directories(finalOutputDir);
        }

        saveImagePath = finalOutputDir / o_filename;

        std::ofstream file(saveImagePath, std::ios::binary);
        if (!file.is_open())
        {
            std::cerr << "Error: Could not open file for writing: " << saveImagePath << '\n';
            return false;
        }

        file.write(reinterpret_cast<const char *>(modifiedPixelData.data()), modifiedPixelData.size());
        if (!file.good())
        {
            std::cerr << "Error: Failed to write data to file: " << saveImagePath << '\n';
            return false;
        }

        std::cout << "Image saved successfully to: " << saveImagePath << '\n';
        return true;
    }

    std::vector<uint8_t> &ImageHandler::getImagePixelData()
    {
        return imagePixelData;
    }

    std::vector<uint8_t> const &ImageHandler::getImagePixelData() const
    {
        return imagePixelData;
    }

    std::size_t ImageHandler::getImageDataSize() const
    {
        return imagePixelData.size();
    }

    const uint32_t ImageHandler::getImageWidth() const
    {
        return imageWidth;
    }
    const uint32_t ImageHandler::getImageHeight() const
    {
        return imageHeight;
    }

    const std::string ImageHandler::getImageFileName() const
    {
        return imageFileName;
    }

    const std::vector<uint8_t>& ImageHandler::getOriginalPixelData() const
    {
        return original_imagePixelData;
    }

    void ImageHandler::keepModified(const std::vector<uint8_t>& modifiedPixelData)
    {
        imagePixelData = modifiedPixelData;
    }
    
    std::vector<uint8_t> ImageHandler::getGrayScale()
    {
        std::vector<uint8_t> src = this->getImagePixelData();
        const uint32_t width = this->getImageWidth();
        const uint32_t height = this->getImageHeight();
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
        return grey_scale_1D;
    }
}