#include "fastllm-native-prefill-policy.cuh"
#include <cassert>
#include <initializer_list>
#include <cstdio>
using namespace fastllm_native_prefill;
int main() {
    for (int sm : {75, 80, 86, 89, 90, 100, 120, 121}) {
        bool expected = sm == 120;
        assert(AutomaticLinearPrefill(8, sm/10, sm%10, 1024, 16384, 5120) == expected);
        assert(AutomaticLinearPrefill(4, sm/10, sm%10, 775, 34816, 5120) == expected);
        for (int n : {8192, 7168, 17408})
            assert(AutomaticLinearPrefill(8, sm/10, sm%10, 128, n, 5120) == expected);
        for (int k : {3072, 8704})
            assert(AutomaticLinearPrefill(8, sm/10, sm%10, 128, 5120, k) == expected);
        assert(AutomaticLinearPrefill(4, sm/10, sm%10, 128, 17408, 5120) == expected);
        assert(AutomaticLinearPrefill(4, sm/10, sm%10, 128, 5120, 8704) == expected);
        assert(AutomaticGdnPrepare(sm/10, sm%10, 1, 48, 16, 64, 128) == expected);
        assert(!ResolvePrefillSwitch("0", expected));
        assert(ResolvePrefillSwitch("1", expected));
        assert(ResolvePrefillSwitch(nullptr, expected) == expected);
    }
    assert(!AutomaticLinearPrefill(8,12,0,1,16384,5120));
    assert(!AutomaticLinearPrefill(8,12,0,16,8192,5120));
    assert(AutomaticLinearPrefill(8,12,0,17,8192,5120));
    assert(AutomaticLinearPrefill(8,12,0,16,7168,5120));
    assert(AutomaticLinearPrefill(8,12,0,16,5120,3072));
    assert(!AutomaticLinearPrefill(8,12,0,15,5120,3072));
    assert(!AutomaticLinearPrefill(8,12,0,31,16384,5120));
    assert(!AutomaticLinearPrefill(8,12,0,31,17408,5120));
    assert(!AutomaticLinearPrefill(4,12,0,8,17408,5120));
    assert(!AutomaticLinearPrefill(8,12,0,128,8192,2560));
    assert(!AutomaticLinearPrefill(4,12,0,128,7168,5120));
    assert(!AutomaticLinearPrefill(4,12,0,4097,34816,5120));
    assert(!AutomaticGdnPrepare(12,0,2,48,16,64,128));
    assert(!AutomaticGdnPrepare(12,0,1,24,16,64,128));
    assert(!AutomaticGdnPrepare(12,0,1,48,65,64,128));
    int device=0,major=0,minor=0;
    assert(cudaGetDevice(&device)==cudaSuccess);
    assert(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device)==cudaSuccess);
    assert(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,device)==cudaSuccess);
    for (int bits : {4,8}) {
        const char *name=bits==8?"FASTLLM_CUDA_NATIVE_FP8_PREFILL":"FASTLLM_CUDA_NATIVE_NVFP4_PREFILL";
        unsetenv(name);
        assert(LinearPrefillEnabled(bits,1024,34816,5120)==(major==12 && minor==0));
        if (bits == 4) {
            assert(!LinearPrefillEnabled(4,128,34816,5120,true));
            assert(LinearPrefillEnabled(4,256,34816,5120,true)==(major==12 && minor==0));
            assert(!LinearPrefillEnabled(4,128,17408,5120,true));
            assert(!LinearPrefillEnabled(4,128,5120,8704,true));
        }
        assert(!LinearPrefillEnabled(bits,1024,256,256));
        setenv(name,"0",1); assert(!LinearPrefillEnabled(bits,1024,34816,5120));
        setenv(name,"1",1); assert(LinearPrefillEnabled(bits,1024,256,256));
        if (bits == 4) assert(LinearPrefillEnabled(4,128,17408,5120,true));
        unsetenv(name);
    }
    puts("PASS automatic/disabled/manual policy, SM and shape boundaries");
}
