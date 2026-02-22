/*
 * Gradient Magnitude and Edge Detection Program
 * Extends previous Sobel filtering with:
 * 1. Gradient magnitude computation
 * 2. Non-maximum suppression for thin edges
 * 3. Thresholding for edge detection
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// 3x3 Sobel operators
int sobel_x_3x3[3][3] = {
    {-1, 0, 1},
    {-2, 0, 2},
    {-1, 0, 1}
};

int sobel_y_3x3[3][3] = {
    {-1, -2, -1},
    { 0,  0,  0},
    { 1,  2,  1}
};

// 5x5 Sobel operators
int sobel_x_5x5[5][5] = {
    {-1, -2, 0, 2, 1},
    {-2, -4, 0, 4, 2},
    {-4, -8, 0, 8, 4},
    {-2, -4, 0, 4, 2},
    {-1, -2, 0, 2, 1}
};

int sobel_y_5x5[5][5] = {
    {-1, -2, -4, -2, -1},
    {-2, -4, -8, -4, -2},
    { 0,  0,  0,  0,  0},
    { 2,  4,  8,  4,  2},
    { 1,  2,  4,  2,  1}
};

// Structure to hold gradient information
typedef struct {
    int* gx;        // Gradient in X direction (raw values)
    int* gy;        // Gradient in Y direction (raw values)
    float* magnitude; // Gradient magnitude
    float* direction; // Gradient direction in radians
    int width;
    int height;
} GradientData;

// Convert image to grayscale if needed
unsigned char* convertToGrayscale(unsigned char* img, int width, int height, int channels) {
    unsigned char* gray = (unsigned char*)malloc(width * height);
    
    for (int i = 0; i < width * height; i++) {
        if (channels == 1) {
            gray[i] = img[i];
        } else if (channels == 3 || channels == 4) {
            int r = img[i * channels];
            int g = img[i * channels + 1];
            int b = img[i * channels + 2];
            gray[i] = (unsigned char)(0.299 * r + 0.587 * g + 0.114 * b);
        }
    }
    
    return gray;
}

// Apply 3x3 convolution and return raw gradient values
void computeGradient3x3(unsigned char* img, int width, int height, GradientData* grad) {
    grad->width = width;
    grad->height = height;
    grad->gx = (int*)calloc(width * height, sizeof(int));
    grad->gy = (int*)calloc(width * height, sizeof(int));
    grad->magnitude = (float*)calloc(width * height, sizeof(float));
    grad->direction = (float*)calloc(width * height, sizeof(float));
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int sum_x = 0, sum_y = 0;
            
            // Apply convolution
            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    int py = y + ky;
                    int px = x + kx;
                    
                    // Handle boundary by replication
                    if (py < 0) py = 0;
                    if (py >= height) py = height - 1;
                    if (px < 0) px = 0;
                    if (px >= width) px = width - 1;
                    
                    int pixel = img[py * width + px];
                    sum_x += pixel * sobel_x_3x3[ky + 1][kx + 1];
                    sum_y += pixel * sobel_y_3x3[ky + 1][kx + 1];
                }
            }
            
            int idx = y * width + x;
            grad->gx[idx] = sum_x;
            grad->gy[idx] = sum_y;
            grad->magnitude[idx] = sqrt((float)(sum_x * sum_x + sum_y * sum_y));
            grad->direction[idx] = atan2((float)sum_y, (float)sum_x);
        }
    }
}

// Apply 5x5 convolution and return raw gradient values
void computeGradient5x5(unsigned char* img, int width, int height, GradientData* grad) {
    grad->width = width;
    grad->height = height;
    grad->gx = (int*)calloc(width * height, sizeof(int));
    grad->gy = (int*)calloc(width * height, sizeof(int));
    grad->magnitude = (float*)calloc(width * height, sizeof(float));
    grad->direction = (float*)calloc(width * height, sizeof(float));
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int sum_x = 0, sum_y = 0;
            
            // Apply convolution
            for (int ky = -2; ky <= 2; ky++) {
                for (int kx = -2; kx <= 2; kx++) {
                    int py = y + ky;
                    int px = x + kx;
                    
                    // Handle boundary by replication
                    if (py < 0) py = 0;
                    if (py >= height) py = height - 1;
                    if (px < 0) px = 0;
                    if (px >= width) px = width - 1;
                    
                    int pixel = img[py * width + px];
                    sum_x += pixel * sobel_x_5x5[ky + 2][kx + 2];
                    sum_y += pixel * sobel_y_5x5[ky + 2][kx + 2];
                }
            }
            
            int idx = y * width + x;
            grad->gx[idx] = sum_x;
            grad->gy[idx] = sum_y;
            grad->magnitude[idx] = sqrt((float)(sum_x * sum_x + sum_y * sum_y));
            grad->direction[idx] = atan2((float)sum_y, (float)sum_x);
        }
    }
}

// Normalize gradient magnitude to 0-255 range
unsigned char* normalizeGradient(GradientData* grad) {
    unsigned char* result = (unsigned char*)malloc(grad->width * grad->height);
    
    // Find max magnitude
    float max_mag = 0.0f;
    for (int i = 0; i < grad->width * grad->height; i++) {
        if (grad->magnitude[i] > max_mag) {
            max_mag = grad->magnitude[i];
        }
    }
    
    // Normalize to 0-255
    for (int i = 0; i < grad->width * grad->height; i++) {
        if (max_mag > 0) {
            result[i] = (unsigned char)((grad->magnitude[i] / max_mag) * 255.0f);
        } else {
            result[i] = 0;
        }
    }
    
    return result;
}

// Non-maximum suppression for edge thinning
unsigned char* nonMaximumSuppression(GradientData* grad, float threshold) {
    int width = grad->width;
    int height = grad->height;
    unsigned char* result = (unsigned char*)calloc(width * height, sizeof(unsigned char));
    
    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {
            int idx = y * width + x;
            float mag = grad->magnitude[idx];
            float angle = grad->direction[idx];
            
            // Skip if below threshold
            if (mag < threshold) {
                continue;
            }
            
            // Convert angle to 0-180 degrees
            float angle_deg = angle * 180.0f / M_PI;
            if (angle_deg < 0) angle_deg += 180.0f;
            
            // Determine neighbor positions based on gradient direction
            float mag1, mag2;
            
            // Horizontal edge (0 degrees or 180 degrees) - check above and below
            if ((angle_deg >= 0 && angle_deg < 22.5) || (angle_deg >= 157.5 && angle_deg <= 180)) {
                mag1 = grad->magnitude[(y - 1) * width + x];
                mag2 = grad->magnitude[(y + 1) * width + x];
            }
            // Diagonal edge (45 degrees) - check diagonal
            else if (angle_deg >= 22.5 && angle_deg < 67.5) {
                mag1 = grad->magnitude[(y - 1) * width + (x + 1)];
                mag2 = grad->magnitude[(y + 1) * width + (x - 1)];
            }
            // Vertical edge (90 degrees) - check left and right
            else if (angle_deg >= 67.5 && angle_deg < 112.5) {
                mag1 = grad->magnitude[y * width + (x - 1)];
                mag2 = grad->magnitude[y * width + (x + 1)];
            }
            // Diagonal edge (135 degrees)
            else {
                mag1 = grad->magnitude[(y - 1) * width + (x - 1)];
                mag2 = grad->magnitude[(y + 1) * width + (x + 1)];
            }
            
            // Keep pixel only if it's a local maximum
            if (mag >= mag1 && mag >= mag2) {
                result[idx] = 200; // Mark edge with bright intensity
            }
        }
    }
    
    return result;
}

// Free gradient data
void freeGradient(GradientData* grad) {
    free(grad->gx);
    free(grad->gy);
    free(grad->magnitude);
    free(grad->direction);
}

// Save image in raw format
void saveRaw(const char* filename, unsigned char* img, int width, int height) {
    FILE* f = fopen(filename, "wb");
    if (f) {
        fwrite(img, 1, width * height, f);
        fclose(f);
        printf("Saved: %s\n", filename);
    }
}

// Process a single image
void processImage(const char* input_file, const char* output_prefix, float threshold_3x3, float threshold_5x5) {
    int width, height, channels;
    
    // Load image
    unsigned char* img = stbi_load(input_file, &width, &height, &channels, 0);
    if (!img) {
        printf("Error loading image: %s\n", input_file);
        return;
    }
    
    printf("\nProcessing: %s (%dx%d, %d channels)\n", input_file, width, height, channels);
    printf("  3x3 Threshold: %.1f\n", threshold_3x3);
    printf("  5x5 Threshold: %.1f\n", threshold_5x5);
    
    // Convert to grayscale
    unsigned char* gray = convertToGrayscale(img, width, height, channels);
    stbi_image_free(img);
    
    char filename[256];
    
    // Save grayscale source image
    sprintf(filename, "%s_source.png", output_prefix);
    stbi_write_png(filename, width, height, 1, gray, width);
    printf("Saved: %s\n", filename);
    
    // Process with 3x3 filter
    GradientData grad_3x3;
    computeGradient3x3(gray, width, height, &grad_3x3);
    
    // Generate gradient magnitude image (3x3)
    unsigned char* gradient_3x3 = normalizeGradient(&grad_3x3);
    sprintf(filename, "%s_3x3_gradient.raw", output_prefix);
    saveRaw(filename, gradient_3x3, width, height);
    sprintf(filename, "%s_3x3_gradient.png", output_prefix);
    stbi_write_png(filename, width, height, 1, gradient_3x3, width);
    printf("Saved: %s\n", filename);
    
    // Generate edge image with non-maximum suppression (3x3)
    unsigned char* edges_3x3 = nonMaximumSuppression(&grad_3x3, threshold_3x3);
    sprintf(filename, "%s_3x3_edges.raw", output_prefix);
    saveRaw(filename, edges_3x3, width, height);
    sprintf(filename, "%s_3x3_edges.png", output_prefix);
    stbi_write_png(filename, width, height, 1, edges_3x3, width);
    printf("Saved: %s\n", filename);
    
    free(gradient_3x3);
    free(edges_3x3);
    freeGradient(&grad_3x3);
    
    // Process with 5x5 filter
    GradientData grad_5x5;
    computeGradient5x5(gray, width, height, &grad_5x5);
    
    // Generate gradient magnitude image (5x5)
    unsigned char* gradient_5x5 = normalizeGradient(&grad_5x5);
    sprintf(filename, "%s_5x5_gradient.raw", output_prefix);
    saveRaw(filename, gradient_5x5, width, height);
    sprintf(filename, "%s_5x5_gradient.png", output_prefix);
    stbi_write_png(filename, width, height, 1, gradient_5x5, width);
    printf("Saved: %s\n", filename);
    
    // Generate edge image with non-maximum suppression (5x5)
    unsigned char* edges_5x5 = nonMaximumSuppression(&grad_5x5, threshold_5x5);
    sprintf(filename, "%s_5x5_edges.raw", output_prefix);
    saveRaw(filename, edges_5x5, width, height);
    sprintf(filename, "%s_5x5_edges.png", output_prefix);
    stbi_write_png(filename, width, height, 1, edges_5x5, width);
    printf("Saved: %s\n", filename);
    
    free(gradient_5x5);
    free(edges_5x5);
    freeGradient(&grad_5x5);
    
    free(gray);
}

int main(int argc, char* argv[]) {
    printf("=== Gradient Magnitude and Edge Detection ===\n");
    printf("This program computes gradient magnitudes and detects edges\n");
    printf("using non-maximum suppression with adjustable thresholds\n\n");
    
    if (argc < 4) {
        printf("Usage: %s <image1> <image2> <image3> [threshold_3x3] [threshold_5x5]\n", argv[0]);
        printf("Example: %s circle.png unesco-1.png myimage.png 50 100\n", argv[0]);
        printf("\nDefault thresholds: 3x3=50, 5x5=100\n");
        printf("Adjust thresholds through trial-and-error for best edge results\n");
        return 1;
    }
    
    // Get thresholds (with defaults)
    float threshold_3x3 = 50.0f;
    float threshold_5x5 = 100.0f;
    
    if (argc >= 5) threshold_3x3 = atof(argv[4]);
    if (argc >= 6) threshold_5x5 = atof(argv[5]);
    
    printf("Using thresholds:\n");
    printf("  3x3 filter: %.1f\n", threshold_3x3);
    printf("  5x5 filter: %.1f\n\n", threshold_5x5);
    
    // Process each image
    processImage(argv[1], "output_image1", threshold_3x3, threshold_5x5);
    processImage(argv[2], "output_image2", threshold_3x3, threshold_5x5);
    processImage(argv[3], "output_image3", threshold_3x3, threshold_5x5);
    
    printf("\n=== Processing Complete ===\n");
    printf("Output files per image:\n");
    printf("  - Source: output_imageX_source.png\n");
    printf("  - 3x3 Gradient: output_imageX_3x3_gradient.png/.raw\n");
    printf("  - 3x3 Edges: output_imageX_3x3_edges.png/.raw\n");
    printf("  - 5x5 Gradient: output_imageX_5x5_gradient.png/.raw\n");
    printf("  - 5x5 Edges: output_imageX_5x5_edges.png/.raw\n");
    printf("\nTotal: 15 images (3 source + 6 gradients + 6 edge maps)\n");
    printf("\nTIP: If edges are too thick/thin, adjust thresholds and re-run\n");
    
    return 0;
}