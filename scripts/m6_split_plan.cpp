// Splash 1.9.1 selection only. Each Q8_0 projection is independent and unrotated.
// GGML type 8 from notes/2026-12-24-atomic-v6/tensors.json. See GgufImage.cpp
// for the 256+4 hyper split and Qwen4Exp.hpp for the packed GDN output width.
#include "ops/KernelSelection.hpp"
#include <iostream>

int main() {
    using namespace splash;
    using namespace splash::ops;
    DeviceCapabilities device{.appleGpuFamily = 11, .gpuCoreCount = 12};
    device.memoryBytesPerSecond = DeviceCapabilities::classMemoryBytesPerSecond(
        device.gpuClass(), device.gpuCoreCount);
    const auto calibration = KernelCalibration::of(device);
    const UnitFormats q80{.weightBits16 = 34 * 8 * 16 / 32}; // 32 weights + fp16 scale
    std::cout << "projection,K,N,rows,tile,splits\n";
    const auto projection = [&](const char *name, uint32_t k, uint32_t n, bool fused = false) {
        auto unit = q80;
        unit.fused = fused;
        for (uint32_t rows : {1, 2, 4, 8, 16}) {
            const auto plan = selectProjection(calibration, Int8Activations::Off, StepKind::Decode,
                                               {{n, k}, rows}, unit);
            const char *tile = plan.tile == LinearTile::GgufColumn ? "Column" :
                               plan.tile == LinearTile::GgufMatrix ? "Matrix" :
                               plan.tile == LinearTile::GgufPrefill ? "Prefill" : "Other";
            std::cout << name << ',' << k << ',' << n << ',' << rows << ',' << tile
                      << ',' << plan.splits << '\n';
        }
    };
    // Intentionally misleading if taken as an actual dispatch. Compare the packed row.
    projection("hypothetical_beta_alpha_alone", 2048, 64);
    projection("gdn_input_packed", 2048, 12544, true);
    projection("attention_input_packed", 2048, 9216, true);
    projection("ssm_out", 4096, 2048);
    projection("hc_down", 8192, 256);
    projection("output", 2048, 248320);
}
