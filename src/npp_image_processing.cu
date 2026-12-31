#include <cuda_runtime.h>
#include <npp.h>
#include <FreeImage.h>

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err)             \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

#define CHECK_NPP(call)                                                        \
    do {                                                                       \
        NppStatus status = (call);                                             \
        if (status != NPP_SUCCESS) {                                           \
            std::cerr << "NPP Error: code " << status                          \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

static bool saveGrayscalePNG(const std::string &path,
                             const Npp8u *hostData,
                             int width,
                             int height,
                             int pitch) {
    FIBITMAP *outBitmap = FreeImage_Allocate(width, height, 8);
    if (!outBitmap) {
        std::cerr << "Error: Failed to allocate output bitmap for " << path << std::endl;
        return false;
    }

    // Set standard 8-bit grayscale palette
    RGBQUAD *palette = FreeImage_GetPalette(outBitmap);
    for (int i = 0; i < 256; ++i) {
        palette[i].rgbRed = static_cast<BYTE>(i);
        palette[i].rgbGreen = static_cast<BYTE>(i);
        palette[i].rgbBlue = static_cast<BYTE>(i);
    }

    int dstPitch = FreeImage_GetPitch(outBitmap);
    BYTE *dstBits = FreeImage_GetBits(outBitmap);
    for (int y = 0; y < height; ++y) {
        std::memcpy(dstBits + y * dstPitch, hostData + y * pitch, width);
    }

    bool ok = (FreeImage_Save(FIF_PNG, outBitmap, path.c_str(), 0) == TRUE);
    FreeImage_Unload(outBitmap);
    return ok;
}

int main(int argc, char **argv) {
    std::string inputPath = "data/Lena.png";
    std::string grayOutputPath = "data/Lena_gray.png";
    std::string sobelOutputPath = "data/Lena_sobel.png";

    if (argc >= 2) {
        std::string arg1(argv[1]);
        if (arg1 == "-h" || arg1 == "--help") {
            std::cout << "Usage: " << argv[0]
                      << " [input_image] [gray_output] [sobel_output]\n";
            return EXIT_SUCCESS;
        }
        inputPath = arg1;
    }
    if (argc >= 3) {
        grayOutputPath = argv[2];
    }
    if (argc >= 4) {
        sobelOutputPath = argv[3];
    }

    FreeImage_Initialise();

    FREE_IMAGE_FORMAT fif = FreeImage_GetFileType(inputPath.c_str(), 0);
    if (fif == FIF_UNKNOWN) {
        fif = FreeImage_GetFIFFromFilename(inputPath.c_str());
    }
    if (fif == FIF_UNKNOWN || !FreeImage_FIFSupportsReading(fif)) {
        std::cerr << "Error: Unsupported or unreadable image format: " << inputPath << std::endl;
        FreeImage_DeInitialise();
        return EXIT_FAILURE;
    }

    FIBITMAP *rawBitmap = FreeImage_Load(fif, inputPath.c_str(), 0);
    if (!rawBitmap) {
        std::cerr << "Error: Failed to load image: " << inputPath << std::endl;
        FreeImage_DeInitialise();
        return EXIT_FAILURE;
    }

    // Ensure 24-bit C3 image for NPP RGB-to-Grayscale processing
    FIBITMAP *rgbBitmap = (FreeImage_GetBPP(rawBitmap) == 24)
                              ? rawBitmap
                              : FreeImage_ConvertTo24Bits(rawBitmap);
    if (rgbBitmap != rawBitmap) {
        FreeImage_Unload(rawBitmap);
    }
    if (!rgbBitmap) {
        std::cerr << "Error: Failed to convert image to 24-bit." << std::endl;
        FreeImage_DeInitialise();
        return EXIT_FAILURE;
    }

    const int width = static_cast<int>(FreeImage_GetWidth(rgbBitmap));
    const int height = static_cast<int>(FreeImage_GetHeight(rgbBitmap));
    const int hostSrcPitch = static_cast<int>(FreeImage_GetPitch(rgbBitmap));
    const BYTE *hostSrc = FreeImage_GetBits(rgbBitmap);

    std::cout << "=== CUDA NPP Image Processing Capstone ===" << std::endl;
    std::cout << "Input image : " << inputPath << " (" << width << "x" << height
              << ", 24-bit RGB)" << std::endl;

    // Allocate device memory using NPP pitched allocators
    int dSrcStep = 0;
    int dGrayStep = 0;
    int dBlurStep = 0;
    int dSobelHStep = 0;
    int dSobelVStep = 0;
    int dSobelOutStep = 0;

    Npp8u *dSrc = nppiMalloc_8u_C3(width, height, &dSrcStep);
    Npp8u *dGray = nppiMalloc_8u_C1(width, height, &dGrayStep);
    Npp8u *dBlur = nppiMalloc_8u_C1(width, height, &dBlurStep);
    Npp8u *dSobelH = nppiMalloc_8u_C1(width, height, &dSobelHStep);
    Npp8u *dSobelV = nppiMalloc_8u_C1(width, height, &dSobelVStep);
    Npp8u *dSobelOut = nppiMalloc_8u_C1(width, height, &dSobelOutStep);

    if (!dSrc || !dGray || !dBlur || !dSobelH || !dSobelV || !dSobelOut) {
        std::cerr << "Error: Failed to allocate device memory via nppiMalloc." << std::endl;
        FreeImage_Unload(rgbBitmap);
        FreeImage_DeInitialise();
        return EXIT_FAILURE;
    }

    // Copy input image from host to device
    CHECK_CUDA(cudaMemcpy2D(dSrc, dSrcStep, hostSrc, hostSrcPitch,
                            width * 3 * sizeof(Npp8u), height,
                            cudaMemcpyHostToDevice));

    cudaEvent_t startEvent, stopEvent;
    CHECK_CUDA(cudaEventCreate(&startEvent));
    CHECK_CUDA(cudaEventCreate(&stopEvent));

    NppiSize oSizeROI = {width, height};
    NppiPoint oSrcOffset = {0, 0};

    CHECK_CUDA(cudaEventRecord(startEvent));

    // 1. Convert RGB to 8-bit Grayscale
    CHECK_NPP(nppiRGBToGray_8u_C3C1R(dSrc, dSrcStep, dGray, dGrayStep, oSizeROI));

    // 2. Apply 5x5 Gaussian smoothing filter to reduce noise before edge detection
    CHECK_NPP(nppiFilterGaussBorder_8u_C1R(
        dGray, dGrayStep, oSizeROI, oSrcOffset,
        dBlur, dBlurStep, oSizeROI,
        NPP_MASK_SIZE_5_X_5, NPP_BORDER_REPLICATE));

    // 3. Apply horizontal and vertical Sobel edge filters and combine them
    CHECK_NPP(nppiFilterSobelHorizBorder_8u_C1R(
        dBlur, dBlurStep, oSizeROI, oSrcOffset,
        dSobelH, dSobelHStep, oSizeROI, NPP_BORDER_REPLICATE));

    CHECK_NPP(nppiFilterSobelVertBorder_8u_C1R(
        dBlur, dBlurStep, oSizeROI, oSrcOffset,
        dSobelV, dSobelVStep, oSizeROI, NPP_BORDER_REPLICATE));

    CHECK_NPP(nppiAdd_8u_C1RSfs(
        dSobelH, dSobelHStep,
        dSobelV, dSobelVStep,
        dSobelOut, dSobelOutStep,
        oSizeROI, 0));

    CHECK_CUDA(cudaEventRecord(stopEvent));
    CHECK_CUDA(cudaEventSynchronize(stopEvent));

    float gpuElapsedMs = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&gpuElapsedMs, startEvent, stopEvent));

    // Copy grayscale and Sobel outputs back to host memory
    const int hostGrayPitch = width;
    Npp8u *hostGray = static_cast<Npp8u *>(std::malloc(hostGrayPitch * height));
    Npp8u *hostSobel = static_cast<Npp8u *>(std::malloc(hostGrayPitch * height));
    if (!hostGray || !hostSobel) {
        std::cerr << "Error: Failed to allocate host output buffers." << std::endl;
        std::free(hostGray);
        std::free(hostSobel);
        nppiFree(dSrc);
        nppiFree(dGray);
        nppiFree(dBlur);
        nppiFree(dSobelH);
        nppiFree(dSobelV);
        nppiFree(dSobelOut);
        FreeImage_Unload(rgbBitmap);
        FreeImage_DeInitialise();
        return EXIT_FAILURE;
    }

    CHECK_CUDA(cudaMemcpy2D(hostGray, hostGrayPitch, dGray, dGrayStep,
                            width * sizeof(Npp8u), height,
                            cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy2D(hostSobel, hostGrayPitch, dSobelOut, dSobelOutStep,
                            width * sizeof(Npp8u), height,
                            cudaMemcpyDeviceToHost));

    // Save output images
    if (!saveGrayscalePNG(grayOutputPath, hostGray, width, height, hostGrayPitch)) {
        std::cerr << "Error: Could not save " << grayOutputPath << std::endl;
    } else {
        std::cout << "Saved grayscale image : " << grayOutputPath << std::endl;
    }

    if (!saveGrayscalePNG(sobelOutputPath, hostSobel, width, height, hostGrayPitch)) {
        std::cerr << "Error: Could not save " << sobelOutputPath << std::endl;
    } else {
        std::cout << "Saved Sobel edge image: " << sobelOutputPath << std::endl;
    }

    std::cout << "GPU NPP pipeline time : " << gpuElapsedMs << " ms" << std::endl;

    // Free all host and device resources
    std::free(hostGray);
    std::free(hostSobel);
    CHECK_CUDA(cudaEventDestroy(startEvent));
    CHECK_CUDA(cudaEventDestroy(stopEvent));
    nppiFree(dSrc);
    nppiFree(dGray);
    nppiFree(dBlur);
    nppiFree(dSobelH);
    nppiFree(dSobelV);
    nppiFree(dSobelOut);
    FreeImage_Unload(rgbBitmap);
    FreeImage_DeInitialise();

    std::cout << "Completed successfully." << std::endl;
    return EXIT_SUCCESS;
}
