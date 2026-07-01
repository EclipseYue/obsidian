#include <cuda_runtime.h>

#include <iostream>
#include <vector>

__global__ void vector_add(const float* a, const float* b, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

int main() {
    const int n = 8;
    const int bytes = n * static_cast<int>(sizeof(float));
    const int block_size = 256;
    const int grid_size = (n + block_size - 1) / block_size;

    std::vector<float> host_a(n, 1.0f);
    std::vector<float> host_b(n, 2.0f);
    std::vector<float> host_out(n, 0.0f);

    float* dev_a = nullptr;
    float* dev_b = nullptr;
    float* dev_out = nullptr;

    cudaMalloc(&dev_a, bytes);
    cudaMalloc(&dev_b, bytes);
    cudaMalloc(&dev_out, bytes);

    cudaMemcpy(dev_a, host_a.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dev_b, host_b.data(), bytes, cudaMemcpyHostToDevice);

    vector_add<<<grid_size, block_size>>>(dev_a, dev_b, dev_out, n);

    cudaMemcpy(host_out.data(), dev_out, bytes, cudaMemcpyDeviceToHost);

    for (float value : host_out) {
        std::cout << value << " ";
    }
    std::cout << "\n";

    cudaFree(dev_a);
    cudaFree(dev_b);
    cudaFree(dev_out);
    return 0;
}
