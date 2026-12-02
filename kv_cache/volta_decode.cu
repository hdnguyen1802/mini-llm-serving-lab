#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cuda_runtime.h>
#include <math_constants.h>
#include <limits>

namespace {

constexpr int warp_size = 32;
constexpr int tokens_per_partition = 128;
constexpr int warps_per_partition = tokens_per_partition / warp_size;
constexpr unsigned full_warp = 0xffffffff;

__device__ float warp_sum(float value) {
    for (int shift = warp_size / 2; shift > 0; shift /= 2) {
        value += __shfl_down_sync(full_warp, value, shift);
    }
    return value;
}

__device__ float warp_max(float value) {
    for (int shift = warp_size / 2; shift > 0; shift /= 2) {
        value = fmaxf(value, __shfl_down_sync(full_warp, value, shift));
    }
    return value;
}

template <typename Scalar>
__global__ void decode_partitions(
    const Scalar* query, const Scalar* keys, const Scalar* values,
    const int32_t* block_table, int length, int num_kv_heads, int group_size,
    int block_size, int head_dim, int num_partitions, float scale,
    float* partial_values, float* maxima, float* totals, Scalar* output
) {
    __shared__ int64_t cache_offsets[tokens_per_partition];
    __shared__ float scores[tokens_per_partition];
    __shared__ float warp_maxima[warps_per_partition];
    __shared__ float warp_totals[warps_per_partition];
    __shared__ float warp_values[warps_per_partition][warp_size];
    __shared__ float partition_max;
    __shared__ float partition_total;

    const int head = blockIdx.x / num_partitions;
    const int kv_head = head / group_size;
    const int start = (blockIdx.x % num_partitions) * tokens_per_partition;
    const int count = min(length - start, tokens_per_partition);
    const int thread = threadIdx.x;
    const int warp = thread / warp_size;
    const int lane = thread % warp_size;
    const int64_t head_offset = int64_t(head) * head_dim;

    if (thread < count) {
        const int token = start + thread;
        const int64_t block = block_table[token / block_size];
        cache_offsets[thread] =
            ((block * num_kv_heads + kv_head) * block_size + token % block_size)
            * head_dim;
    }
    __syncthreads();

    // Each warp scores one token at a time. Its lanes read adjacent channels.
    for (int token = warp; token < count; token += warps_per_partition) {
        const int64_t offset = cache_offsets[token];
        float score = 0.0f;
        for (int dim = lane; dim < head_dim; dim += warp_size) {
            score += float(query[head_offset + dim]) * float(keys[offset + dim]);
        }
        score = warp_sum(score);
        if (lane == 0) {
            scores[token] = score * scale;
        }
    }
    __syncthreads();

    const float score = thread < count ? scores[thread] : -CUDART_INF_F;
    const float local_max = warp_max(score);
    if (lane == 0) {
        warp_maxima[warp] = local_max;
    }
    __syncthreads();
    if (thread == 0) {
        partition_max = warp_maxima[0];
        for (int i = 1; i < warps_per_partition; ++i) {
            partition_max = fmaxf(partition_max, warp_maxima[i]);
        }
    }
    __syncthreads();

    const float weight = expf(score - partition_max);
    scores[thread] = weight;
    const float local_total = warp_sum(weight);
    if (lane == 0) {
        warp_totals[warp] = local_total;
    }
    __syncthreads();
    if (thread == 0) {
        partition_total = 0.0f;
        for (int i = 0; i < warps_per_partition; ++i) {
            partition_total += warp_totals[i];
        }
        if (num_partitions > 1) {
            maxima[blockIdx.x] = partition_max;
            totals[blockIdx.x] = partition_total;
        }
    }
    __syncthreads();

    for (int first_dim = 0; first_dim < head_dim; first_dim += warp_size) {
        const int dim = first_dim + lane;
        float weighted_value = 0.0f;
        if (dim < head_dim) {
            for (int token = warp; token < count; token += warps_per_partition) {
                weighted_value += scores[token] * float(values[cache_offsets[token] + dim]);
            }
        }
        warp_values[warp][lane] = weighted_value;
        __syncthreads();
        if (warp == 0 && dim < head_dim) {
            for (int i = 1; i < warps_per_partition; ++i) {
                weighted_value += warp_values[i][lane];
            }
            if (num_partitions == 1) {
                output[head_offset + dim] = Scalar(weighted_value / partition_total);
            } else {
                partial_values[int64_t(blockIdx.x) * head_dim + dim] = weighted_value;
            }
        }
        __syncthreads();
    }
}

template <typename Scalar>
__global__ void merge_partitions(
    const float* partial_values, const float* maxima, const float* totals,
    int head_dim, int num_partitions, Scalar* output
) {
    __shared__ float max_score;
    __shared__ float total;

    const int64_t first_partition = int64_t(blockIdx.x) * num_partitions;
    const int thread = threadIdx.x;
    if (thread < warp_size) {
        float score = -CUDART_INF_F;
        for (int i = thread; i < num_partitions; i += warp_size) {
            score = fmaxf(score, maxima[first_partition + i]);
        }
        score = warp_max(score);
        score = __shfl_sync(full_warp, score, 0);

        float sum = 0.0f;
        for (int i = thread; i < num_partitions; i += warp_size) {
            const int64_t partition = first_partition + i;
            sum += totals[partition] * expf(maxima[partition] - score);
        }
        sum = warp_sum(sum);
        if (thread == 0) {
            max_score = score;
            total = sum;
        }
    }
    __syncthreads();

    for (int dim = thread; dim < head_dim; dim += blockDim.x) {
        float sum = 0.0f;
        for (int i = 0; i < num_partitions; ++i) {
            const int64_t partition = first_partition + i;
            const float weight = expf(maxima[partition] - max_score);
            sum += partial_values[partition * head_dim + dim] * weight;
        }
        output[int64_t(blockIdx.x) * head_dim + dim] = Scalar(sum / total);
    }
}

template <typename Scalar>
void launch_decode(
    const at::Tensor& query, const at::Tensor& keys, const at::Tensor& values,
    const at::Tensor& block_table, int length, int num_partitions, at::Tensor& output
) {
    const int query_heads = query.size(0);
    const int head_dim = query.size(1);
    const int num_kv_heads = keys.size(1);
    const int block_size = keys.size(2);
    const int num_blocks = query_heads * num_partitions;
    const auto stream = c10::cuda::getCurrentCUDAStream(query.get_device()).stream();
    at::Tensor partial_values, maxima, totals;
    if (num_partitions > 1) {
        const auto options = query.options().dtype(at::kFloat);
        partial_values = at::empty({num_blocks, head_dim}, options);
        maxima = at::empty({num_blocks}, options);
        totals = at::empty_like(maxima);
    }
    decode_partitions<Scalar><<<num_blocks, tokens_per_partition, 0, stream>>>(
        query.data_ptr<Scalar>(), keys.data_ptr<Scalar>(), values.data_ptr<Scalar>(),
        block_table.data_ptr<int32_t>(), length, num_kv_heads, query_heads / num_kv_heads,
        block_size, head_dim, num_partitions, 1.0f / sqrtf(float(head_dim)),
        partial_values.defined() ? partial_values.data_ptr<float>() : nullptr,
        maxima.defined() ? maxima.data_ptr<float>() : nullptr,
        totals.defined() ? totals.data_ptr<float>() : nullptr, output.data_ptr<Scalar>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (num_partitions > 1) {
        merge_partitions<Scalar><<<query_heads, tokens_per_partition, 0, stream>>>(
            partial_values.data_ptr<float>(), maxima.data_ptr<float>(), totals.data_ptr<float>(),
            head_dim, num_partitions, output.data_ptr<Scalar>()
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

at::Tensor decode(
    const at::Tensor& query, const at::Tensor& keys, const at::Tensor& values,
    const at::Tensor& block_table, int64_t length
) {
    TORCH_CHECK(query.is_cuda() && keys.device() == query.device()
                && values.device() == query.device() && block_table.device() == query.device(),
                "Volta decode tensors must share one CUDA device");
    TORCH_CHECK(query.is_contiguous() && keys.is_contiguous() && values.is_contiguous()
                && block_table.is_contiguous(), "Volta decode tensors must be contiguous");
    TORCH_CHECK(query.dim() == 2 && keys.dim() == 4 && values.sizes() == keys.sizes()
                && query.size(0) > 0 && keys.size(1) > 0 && keys.size(2) > 0
                && query.size(1) > 0 && query.size(1) == keys.size(3)
                && query.size(0) % keys.size(1) == 0, "Invalid Volta decode tensor shapes");
    TORCH_CHECK((query.scalar_type() == at::kHalf || query.scalar_type() == at::kBFloat16)
                && keys.scalar_type() == query.scalar_type()
                && values.scalar_type() == query.scalar_type(),
                "Volta decode needs matching float16 or bfloat16 tensors");
    constexpr auto max_int = std::numeric_limits<int>::max();
    TORCH_CHECK(length > 0 && length <= max_int && keys.size(2) <= max_int
                && query.size(1) <= max_int - warp_size,
                "Volta decode dimensions exceed kernel limits");
    TORCH_CHECK(block_table.dim() == 1 && block_table.scalar_type() == at::kInt
                && block_table.numel() == 1 + (length - 1) / keys.size(2),
                "Invalid Volta decode block table");
    const int num_partitions = 1 + (length - 1) / tokens_per_partition;
    TORCH_CHECK(query.size(0) <= max_int / num_partitions,
                "Too many Volta decode partitions");

    const c10::cuda::CUDAGuard guard(query.device());
    auto output = at::empty_like(query);
    if (query.scalar_type() == at::kHalf) {
        launch_decode<at::Half>(query, keys, values, block_table, length, num_partitions, output);
    } else {
        launch_decode<at::BFloat16>(query, keys, values, block_table, length, num_partitions, output);
    }
    return output;
}

}  // namespace

TORCH_LIBRARY(mini_llm_volta, module) {
    module.def("decode(Tensor query, Tensor keys, Tensor values, Tensor blocks, int length) -> Tensor");
}

TORCH_LIBRARY_IMPL(mini_llm_volta, CUDA, module) {
    module.impl("decode", &decode);
}
