#include "lib/cnn.cuh"
#include "cnn_gpu.cuh"

// 16x16 pooled-output OUT_TILE per block. IN_TILE = 2*OUT_TILE + kKernel - 1 = 36
#define OUT_TILE 16 //output pixels per block edge 
#define IN_TILE (2 * OUT_TILE + kKernel - 1)//input pixels per block edge  36

__global__ void cnn_gpu(
    float* input, float* weight, float* bias, float* output)
{
  const int kInputSize = kImSize + kKernel - 1;// 228

  __shared__ float in_tile[IN_TILE][IN_TILE];           
  __shared__ float w_tile[kKernel][kKernel];// 5x5 shared weights

  const int i= blockIdx.z;
  const int h = blockIdx.y * OUT_TILE + threadIdx.y;
  const int w = blockIdx.x * OUT_TILE + threadIdx.x;
  const int ih0 = 2 * blockIdx.y * OUT_TILE;          
  const int iw0= 2 * blockIdx.x * OUT_TILE;
  const int tid = threadIdx.y * OUT_TILE + threadIdx.x;

  // each thread maintains four convo running total accum starting off with bias, for 2x2 maxpool window
  const float b = bias[i];
  float a00 = b, a01 = b, a10 = b, a11 = b;

  for (int j = 0; j < kNum; ++j) {
    // 256 threads stage the 36x36 input IN_TILE 
    for (int k = tid; k < IN_TILE * IN_TILE; k+= OUT_TILE * OUT_TILE) {
      int r = k / IN_TILE, c = k - r * IN_TILE;
      in_tile[r][c] = input[(j * kInputSize + ih0 + r) * kInputSize + iw0 + c];
    }
    //broadcasts the 5x5 weights w a warp 
    if (tid < kKernel * kKernel) {
      int p = tid / kKernel, q = tid - p * kKernel;
      w_tile[p][q] = weight[((i * kNum + j) * kKernel + p) * kKernel + q];
    }
    __syncthreads();

    // 5x5 convo
    const int lh = 2 * threadIdx.y, lw = 2 * threadIdx.x;
    for (int p = 0; p < kKernel; ++p) {
      for (int q = 0; q < kKernel; ++q) {
        float weight = w_tile[p][q];
        a00 += weight * in_tile[lh + p][lw + q];
        a01 += weight * in_tile[lh + p][lw + q + 1];
        a10 += weight * in_tile[lh + p + 1][lw + q];
        a11 += weight * in_tile[lh + p+ 1][lw + q+ 1];
      }
    }

    __syncthreads();
  }

  // ReLU and final max-pool
  a00 = max(0.0f, a00); a01 = max(0.0f, a01);
  a10 = max(0.0f, a10); a11 = max(0.0f, a11);
  output[(i * kOutImSize + h) * kOutImSize + w] = max(max(a00, a01), max(a10, a11));
}
