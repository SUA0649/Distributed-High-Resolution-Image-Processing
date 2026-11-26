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
        return loadFromPath(loadtargetDirectory / i_filename);
    }

    bool ImageHandler::loadFromPath(const fs::path &filePath)
    {
        loadedImagePath = filePath;
        imageFileName = filePath.filename().string();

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
        return saveToPath(finalOutputDir / o_filename, modifiedPixelData);
    }

    bool ImageHandler::saveToPath(const fs::path &filePath, const std::vector<uint8_t> &modifiedPixelData)
    {
        if (filePath.has_parent_path() && !fs::exists(filePath.parent_path()))
        {
            fs::create_directories(filePath.parent_path());
        }

        saveImagePath = filePath;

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

    void ImageHandler::setChunkData(uint32_t width, uint32_t height, std::vector<uint8_t> &&buffer)
    {
        imageWidth = width;
        imageHeight = height;
        imagePixelData = std::move(buffer);
        original_imagePixelData = imagePixelData;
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
    
}