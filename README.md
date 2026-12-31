# CUDA NPP Image Processing Capstone

A GPU-accelerated image-processing pipeline built with CUDA and NVIDIA Performance Primitives (NPP) using FreeImage for PNG I/O.

## Overview
The application loads an input image (defaulting to `data/Lena.png`), transfers it to GPU device memory, executes a three-stage NPP pipeline, and writes the resulting images back to disk:
1. **RGB-to-Grayscale Conversion** (`nppiRGBToGray_8u_C3C1R`) -> `data/Lena_gray.png`
2. **5x5 Gaussian Smoothing** (`nppiFilterGaussBorder_8u_C1R` with `NPP_BORDER_REPLICATE`)
3. **Sobel Edge Detection** (`nppiFilterSobelHorizBorder_8u_C1R`, `nppiFilterSobelVertBorder_8u_C1R`, and `nppiAdd_8u_C1RSfs`) -> `data/Lena_sobel.png`

## Code Organization
- `src/npp_image_processing.cu`: CUDA/NPP C++ source implementing FreeImage I/O, pitched GPU memory management (`nppiMalloc_8u_C3`, `nppiMalloc_8u_C1`, `nppiFree`), CUDA event timing, and the NPP image-processing pipeline.
- `Makefile`: Builds `bin/npp_capstone` using `nvcc` and links CUDA Runtime, NPP libraries, and `-lfreeimage`.
- `run.sh`: Helper script that builds the binary if missing and runs `bin/npp_capstone`.
- `data/`: Input (`Lena.png`) and generated output images (`Lena_gray.png`, `Lena_sobel.png`).
- `bin/`: Compiled executable (`npp_capstone`).
- `INSTALL`: Installation, dependency, and build instructions.

## Quick Start
```bash
make clean && make
./run.sh
```

### Optional CLI Arguments
```bash
./bin/npp_capstone [input_image] [gray_output] [sobel_output]
```
