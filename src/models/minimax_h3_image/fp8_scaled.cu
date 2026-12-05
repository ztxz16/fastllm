#include "../../devices/cuda/linear/fastllm-fp8-scaled-sm120.cuh"
#include "fp8_scaled.h"

namespace fastllm::minimax_h3_image::detail {
using cuda_scaled_fp8::BF;
using cuda_scaled_fp8::Config;
using cuda_scaled_fp8::launch;

template<class Output>
void dispatch(const void *x, const void *w, const float *xs, const float *ws, void *y, int m, int n,
                    int k, int device, int multiprocessors, void *workspace, size_t workspaceBytes,
                    cudaStream_t stream) {
    // H3's wide QKV/FC1 projections benefit from a wider N tile. Narrow
    // projections use a shorter K tile where it improves SM120 throughput.
    // Small shapes retain the general kernel, including low-memory requests.
    if (m >= 1024 && n >= 16384)
        launch<Config<128, 256, 64, Output>>(x, w, xs, ws, y, m, n, k, device, multiprocessors, workspace,
                                     workspaceBytes, stream);
    else if (m >= 1024 && n <= 8192 && (m <= 3072 || k <= 8192))
        launch<Config<128, 128, 64, Output>>(x, w, xs, ws, y, m, n, k, device, multiprocessors, workspace,
                                     workspaceBytes, stream);
    else
        launch<Config<128, 128, 128, Output>>(x, w, xs, ws, y, m, n, k, device, multiprocessors, workspace,
                                      workspaceBytes, stream);
}
void fp8ScaledSm120(const void *x,const void *w,const float *xs,const float *ws,void *y,int m,int n,
                    int k,int device,int multiprocessors,void *workspace,size_t workspaceBytes,
                    cudaStream_t stream,bool fp32Output) {
    if(fp32Output) dispatch<float>(x,w,xs,ws,y,m,n,k,device,multiprocessors,workspace,workspaceBytes,stream);
    else dispatch<BF>(x,w,xs,ws,y,m,n,k,device,multiprocessors,workspace,workspaceBytes,stream);
}
} // namespace fastllm::minimax_h3_image::detail
