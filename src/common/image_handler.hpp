#ifndef IMAGE_HANDLER_HPP
#define IMAGE_HANDLER_HPP

#include<string>
#include<vector>
#include<cstdint>
#include<filesystem>
#include<fstream>

namespace fs = std::filesystem;

// I thought of 2 ways to represent the image data:
// 1. As a vector of uint8_t, which is simple and straightforward, but it is a 1d representation of the image data. This means that we would have to calculate the index of each pixel based on its (x, y) coordinates, which can be error-prone and less intuitive. 
// 2. As a 2d vector representing x and y cordinates of each pixel along with rgb(3) values. This is more intuitive but it will cause memory fragmentation and when running heavy processing
// it will most likely have alot of cache misses so I decided to go with the first approach and use a 1d vector of uint8_t to represent the image data. This is more efficient in terms of memory usage and cache performance, especially for large images.
 

namespace common{
    // Its just a standard Windows BMP header size, we can use it to skip the header when reading the pixel data
    //It be useful since it contains information like image width, height, and color depth, which we can use to validate the image and allocate memory for the pixel data.
    #define BMP_HEADER_SIZE 54

    class ImageHandler{
        private:
            std::string imageFileName;
            fs::path loadtargetDirectory;
            fs::path loadedImagePath;
            fs::path savetargetDirectory;
            fs::path saveImagePath;
            std::vector<uint8_t> imagePixelData;
            std::vector<uint8_t> original_imagePixelData;
            uint32_t imageWidth = 0;
            uint32_t imageHeight = 0;

        public:
            // Default constructor for in-memory worker chunks or direct path I/O
            ImageHandler() = default;

            // Constructor that takes a directory path as input, 
            // used explicitly to avoid implicit conversions
            explicit ImageHandler(const std::string& loadtargetDirectory,
                                  const std::string& savetargetDirectory);

            bool loadImage(const std::string& i_filename);
            bool loadFromPath(const fs::path& filePath);

            bool saveImage(const std::string& o_filename, const std::string type,const std::vector<uint8_t>& modifiedPixelData);
            bool saveToPath(const fs::path& filePath, const std::vector<uint8_t>& modifiedPixelData);

            // Populate an in-memory chunk (54-byte header + raw pixel strip) for MPI workers
            void setChunkData(uint32_t width, uint32_t height, std::vector<uint8_t>&& buffer);

            //Non const to allow for direct modification
            std::vector<uint8_t>& getImagePixelData();

            const std::vector<uint8_t>& getImagePixelData() const;
            
            size_t getImageDataSize() const;
            
            const uint32_t getImageWidth() const;
            const uint32_t getImageHeight() const;
            const std::string getImageFileName() const;
            
            // Const version to allow for read-only access
            const std::vector<uint8_t>& getOriginalPixelData() const;

            void keepModified(const std::vector<uint8_t>& modifiedPixelData);
            
        private:
        
            bool isBMPImageFile(std::ifstream& file) const;
    };
}

#endif // IMAGE_HANDLER_HPP