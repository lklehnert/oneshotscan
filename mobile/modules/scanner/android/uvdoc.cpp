// Vulkan inference for the fixed-shape UVDoc export. All calls originate in
// the scanner worker, never on a camera preview frame or on the UI thread.
#include <gpu.h>
#include <net.h>
#include <pipelinecache.h>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

namespace {
struct Grid {
    ncnn::PipelineCache cache;
    ncnn::Net net;

    explicit Grid(const ncnn::VulkanDevice* device) : cache(device) {
        net.opt.pipeline_cache = &cache;
        net.opt.use_vulkan_compute = true;
        net.opt.num_threads = 2;
        // UVDoc produced non-finite grids with FP16 arithmetic on Mali.
        // Keep computation in FP32 and use half precision only for storage.
        const bool mixed = device->info.support_fp16_storage() && device->info.support_fp16_packed();
        net.opt.use_fp16_arithmetic = false;
        net.opt.use_fp16_storage = mixed;
        net.opt.use_fp16_packed = mixed;
    }
};
}

extern "C" Grid* scan_grid_open(const char* directory) noexcept {
    try {
        if (ncnn::get_gpu_count() < 1) return nullptr;
        const auto* device = ncnn::get_gpu_device();
        if (!device) return nullptr;
        auto model = std::make_unique<Grid>(device);
        const std::string stem = std::string(directory) + "/uvdoc.ncnn";
        // The storage format changes the Vulkan shaders even with identical weights.
        const std::string cache = stem + (model->net.opt.use_fp16_storage ? ".mixed.cache" : ".cache");
        const bool cached = model->cache.load_cache(cache.c_str()) == 0;
        if (model->net.load_param((stem + ".param").c_str()) ||
            !model->net.opt.use_vulkan_compute ||
            model->net.load_model((stem + ".bin").c_str())) return nullptr;

        if (!cached) {
            const std::string part = cache + ".part";
            if (model->cache.save_cache(part.c_str()) == 0)
                std::rename(part.c_str(), cache.c_str());
        }
        return model.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void scan_grid_close(Grid* model) noexcept {
    delete model;
}

extern "C" bool scan_grid_run(Grid* model, const float* rgb, float* xy) noexcept {
    try {
        auto ex = model->net.create_extractor();
        // One contiguous NCHW image. Each input plane is already 16-byte aligned in size.
        ncnn::Mat image(488, 712, 3, const_cast<float*>(rgb));
        ncnn::Mat result;
        if (ex.input("in0", image) || ex.extract("out0", result) ||
            result.empty() || result.w != 31 || result.h != 45 || result.c != 2 ||
            result.elempack != 1 || result.elemsize != sizeof(float)) return false;
        // ncnn can pad the end of each output channel.
        for (int c = 0; c < 2; ++c)
            std::memcpy(xy + c * 31 * 45, result.channel(c).data, 31 * 45 * sizeof(float));
        return true;
    } catch (...) {
        return false;
    }
}
