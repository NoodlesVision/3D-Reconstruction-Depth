// DA3-GIANT-1.1 inference adapted from Depth Anything 3 by ByteDance Ltd.
// DINOv2 components are based on work by Meta Platforms, Inc. and affiliates.
// See LICENSE-DA3 for the Apache-2.0 code license.
#include "giant.hpp"

#include <cublas_v2.h>
#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cudnn.h>
#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace face {
namespace {
constexpr int channels = 1536, heads = 24, head_dim = 64;
constexpr int camera_block = 13, block_count = 40;
constexpr int threads = 256;

void require(cudaError_t code) {
    if (code != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(code));
}
void require(cublasStatus_t code) {
    if (code != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS error " + std::to_string(code));
}
void require(cudnnStatus_t code) {
    if (code != CUDNN_STATUS_SUCCESS)
        throw std::runtime_error(cudnnGetErrorString(code));
}

struct Stream {
    cudaStream_t value{};
    Stream() { require(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
};

struct Blas {
    cublasHandle_t value{};
    Blas() { require(cublasCreate(&value)); }
    ~Blas() { cublasDestroy(value); }
};

struct Dnn {
    cudnnHandle_t value{};
    Dnn() { require(cudnnCreate(&value)); }
    ~Dnn() { cudnnDestroy(value); }
};

struct Buffer {
    float *data{};
    cudaStream_t stream{};
    Buffer() = default;
    Buffer(std::size_t count, cudaStream_t target) : stream(target) {
        if (count)
            require(cudaMallocAsync(&data, count * sizeof(float), stream));
    }
    ~Buffer() {
        if (data)
            cudaFreeAsync(data, stream);
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    Buffer(Buffer &&other) noexcept : data(std::exchange(other.data, nullptr)), stream(other.stream) {}
    Buffer &operator=(Buffer &&other) noexcept {
        std::swap(data, other.data);
        std::swap(stream, other.stream);
        return *this;
    }
};

struct MappedCheckpoint {
    std::size_t bytes{};
    const char *data{};
    explicit MappedCheckpoint(const std::filesystem::path &file) {
        const int fd = open(file.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0)
            throw std::runtime_error("Cannot open checkpoint " + file.string());
        struct stat size{};
        if (fstat(fd, &size) || size.st_size < 8) {
            close(fd);
            throw std::runtime_error("Invalid Safetensors file");
        }
        bytes = size.st_size;
        void *mapped = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (mapped == MAP_FAILED)
            throw std::runtime_error("Cannot map checkpoint");
        data = static_cast<const char *>(mapped);
    }
    ~MappedCheckpoint() { munmap(const_cast<char *>(data), bytes); }
};

struct TensorDesc {
    cudnnTensorDescriptor_t value{};
    TensorDesc() { require(cudnnCreateTensorDescriptor(&value)); }
    ~TensorDesc() { cudnnDestroyTensorDescriptor(value); }
    void set(int n, int c, int h, int w) {
        require(cudnnSetTensor4dDescriptor(value, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, c, h, w));
    }
};
struct FilterDesc {
    cudnnFilterDescriptor_t value{};
    FilterDesc() { require(cudnnCreateFilterDescriptor(&value)); }
    ~FilterDesc() { cudnnDestroyFilterDescriptor(value); }
};
struct ConvDesc {
    cudnnConvolutionDescriptor_t value{};
    ConvDesc() { require(cudnnCreateConvolutionDescriptor(&value)); }
    ~ConvDesc() { cudnnDestroyConvolutionDescriptor(value); }
};

using BlockReduce = cub::BlockReduce<float, threads>;
int blocks(std::size_t elements) { return int((elements + threads - 1) / threads); }

__global__ void affine_bias(float *values, const float *bias, int rows, int cols, bool positive) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols)
        return;
    const float x = values[i] + bias[i % cols];
    values[i] = positive ? fmaxf(0, x) : x;
}

// Two centered reductions preserve small variance in LayerNorm.
__global__ void normalize_rows(const float *input, float *output, const float *scale, const float *bias,
                               int width, float eps) {
    __shared__ typename BlockReduce::TempStorage reduction;
    __shared__ float mean, inv_sigma;
    const float *row = input + blockIdx.x * width;
    float sum = 0;
    for (int i = threadIdx.x; i < width; i += threads)
        sum += row[i];
    sum = BlockReduce(reduction).Sum(sum);
    if (threadIdx.x == 0)
        mean = sum / width;
    __syncthreads();
    float squares = 0;
    for (int i = threadIdx.x; i < width; i += threads) {
        const float shifted = row[i] - mean;
        squares += shifted * shifted;
    }
    squares = BlockReduce(reduction).Sum(squares);
    if (threadIdx.x == 0)
        inv_sigma = rsqrtf(squares / width + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += threads)
        output[blockIdx.x * width + i] = (row[i] - mean) * inv_sigma * scale[i] + bias[i];
}

__global__ void rearrange_qkv(const float *src, float *q, float *k, float *v, int seq, int count) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count)
        return;
    const int d = j % head_dim, token = j / head_dim % seq;
    const int head = j / (head_dim * seq);
    const int i = (head / heads * seq + token) * 3 * channels + head % heads * head_dim + d;
    q[j] = src[i];
    k[j] = src[i + channels];
    v[j] = src[i + 2 * channels];
}

__global__ void rotate_heads(const float *input, float *output, const float *trig, int seq, int stride,
                             int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int d = i % head_dim;
    const int token = (i / head_dim % seq) % stride;
    const int offset = token * 2 * head_dim + d;
    const float opposite = input[i + (d % 32 < 16 ? 16 : -16)];
    output[i] = input[i] * trig[offset] + (d % 32 < 16 ? -opposite : opposite) * trig[offset + head_dim];
}

__global__ void normalize_attention(float *values, int count) {
    __shared__ typename BlockReduce::TempStorage reduction;
    __shared__ float maximum, inv_sum;
    float *row = values + std::size_t(blockIdx.x) * count;
    float peak = -CUDART_INF_F;
    for (int i = threadIdx.x; i < count; i += threads)
        peak = fmaxf(peak, row[i]);
    peak = BlockReduce(reduction).Reduce(peak, cub::Max());
    if (threadIdx.x == 0)
        maximum = peak;
    __syncthreads();
    float sum = 0;
    for (int i = threadIdx.x; i < count; i += threads) {
        row[i] = expf(row[i] - maximum);
        sum += row[i];
    }
    sum = BlockReduce(reduction).Sum(sum);
    if (threadIdx.x == 0)
        inv_sum = 1 / sum;
    __syncthreads();
    for (int i = threadIdx.x; i < count; i += threads)
        row[i] *= inv_sum;
}

__global__ void reassemble_heads(const float *in, float *out, int seq, int count) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count)
        return;
    const int c = j % channels, token = j / channels % seq, batch = j / (channels * seq);
    out[j] = in[((batch * heads + c / head_dim) * seq + token) * head_dim + c % head_dim];
}

__global__ void add_residual(float *input, const float *residual, const float *scale, int n, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        input[i] += residual[i] * (scale ? scale[i % width] : 1.f);
}

__global__ void activate_swiglu(const float *in, float *out, int columns, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int left = i + (i / columns) * columns;
    const float x = in[left];
    out[i] = (x / (1 + expf(-x))) * in[left + columns];
}

__device__ float cubic(float x) {
    x = fabsf(x);
    if (x <= 1)
        return (1.25f * x - 2.25f) * x * x + 1;
    return ((-.75f * x + 3.75f) * x - 6) * x + 3;
}

__global__ void initialize_tokens(const float *patches, const float *cls, const float *position, float *tokens,
                                  int h, int w, int original) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int plane = h * w, seq = plane + 1;
    if (i >= camera_count * seq * channels)
        return;
    const int c = i % channels, t = i / channels % seq, view = i / (channels * seq);
    if (t == 0) {
        tokens[i] = cls[c] + position[c];
        return;
    }
    const int x = (t - 1) % w, y = (t - 1) / w;
    float embedding = 0;
    if (h == original && w == original)
        embedding = position[t * channels + c];
    else {
        const float px = (x + .5f) * (original / (w + .1f)) - .5f;
        const float py = (y + .5f) * (original / (h + .1f)) - .5f;
        const int bx = int(floorf(px)), by = int(floorf(py));
        for (int a = by - 1; a <= by + 2; ++a) {
            float row = 0;
            for (int b = bx - 1; b <= bx + 2; ++b) {
                const int index = 1 + min(original - 1, max(0, a)) * original + min(original - 1, max(0, b));
                row += cubic(px - b) * position[index * channels + c];
            }
            embedding += row * cubic(py - a);
        }
    }
    tokens[i] = patches[(view * channels + c) * plane + t - 1] + embedding;
}

__global__ void set_camera_tokens(float *input, const float *camera_tokens, int seq) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < camera_count * channels)
        input[(i / channels * seq) * channels + i % channels] =
            camera_tokens[min(i / channels, 1) * channels + i % channels];
}

__global__ void gather_features(const float *local, const float *global, float *output, int seq, bool camera,
                                int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int layer = i / (2 * channels), feature = i % (2 * channels);
    const int view = camera ? layer : layer / (seq - 1);
    const int token = camera ? 0 : layer % (seq - 1) + 1;
    const int index = (view * seq + token) * channels + feature % channels;
    output[i] = feature < channels ? local[index] : global[index];
}

struct Image {
    int channels{}, height{}, width{};
    Buffer values;
    Image() = default;
    Image(int c, int h, int w, int n, cudaStream_t stream)
        : channels(c), height(h), width(w), values(std::size_t(n) * c * h * w, stream) {}
    int plane() const { return height * width; }
    int elements() const { return channels * plane(); }
};

__global__ void tokens_to_image(const float *input, float *output, int plane, int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < plane * cols)
        output[i] = input[(i % plane) * cols + i / plane];
}

__global__ void resize_bilinear(const float *input, float *output, int from_h, int from_w, int to_h, int to_w,
                                int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int x = i % to_w, y = i / to_w % to_h;
    const float u = to_w == 1 ? 0 : x * (float(from_w - 1) / (to_w - 1));
    const float v = to_h == 1 ? 0 : y * (float(from_h - 1) / (to_h - 1));
    const int x0 = int(u), y0 = int(v), x1 = min(x0 + 1, from_w - 1), y1 = min(y0 + 1, from_h - 1);
    const float *src = input + i / (to_h * to_w) * from_h * from_w;
    const float top = (1 - (u - x0)) * src[y0 * from_w + x0] + (u - x0) * src[y0 * from_w + x1];
    const float bottom = (1 - (u - x0)) * src[y1 * from_w + x0] + (u - x0) * src[y1 * from_w + x1];
    output[i] = (1 - (v - y0)) * top + (v - y0) * bottom;
}

__global__ void embed_uv(float *input, int c, int h, int w, float aspect) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c * h * w)
        return;
    const int band = i / (h * w), group = band / (c / 4);
    const int axis = group < 2 ? w : h;
    const int index = group < 2 ? i % w : (i / w) % h;
    const float span = (group < 2 ? aspect : 1) * rsqrtf(1 + aspect * aspect);
    const float coordinate = span * (2 * index + 1 - axis) / axis;
    const float frequency = powf(100.f, -float(band % (c / 4)) / (c / 4));
    input[i] += .1f * (group % 2 ? cosf(coordinate * frequency) : sinf(coordinate * frequency));
}

__global__ void positive_and_exponential(float *output, const float *input, int n, bool exponent, int plane) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        output[i] = exponent ? expf(input[i]) + (i >= plane ? 1.f : 0.f) : fmaxf(0, input[i]);
}

struct Weight {
    std::vector<int> shape;
    Buffer tensor;
};

bool needed(const std::string &name) {
    constexpr auto prefix = "model.backbone.pretrained.";
    const bool backbone = name.rfind(prefix, 0) == 0 && name.find("mask_token") == std::string::npos;
    const bool depth = name.rfind("model.head.", 0) == 0 && name.find("_aux") == std::string::npos;
    return backbone || depth || name.rfind("model.cam_dec.", 0) == 0;
}
} // namespace

struct GiantDepth::Network {
    Stream stream;
    Blas blas;
    Dnn dnn;
    TensorDesc input_desc, output_desc, bias_desc;
    FilterDesc filter_desc;
    ConvDesc conv_desc;
    std::unordered_map<std::string, Weight> weights;
    static constexpr const char *backbone = "backbone.pretrained.";
    static constexpr const char *scratch = "head.scratch.";

    explicit Network(const std::filesystem::path &checkpoint) {
        require(cublasSetStream(blas.value, stream.value));
        require(cublasSetMathMode(blas.value, CUBLAS_PEDANTIC_MATH));
        require(cudnnSetStream(dnn.value, stream.value));
        const MappedCheckpoint file(checkpoint);
        std::uint64_t length = 0;
        for (unsigned i = 0; i < 8; ++i)
            length |= std::uint64_t(std::uint8_t(file.data[i])) << (8 * i);
        if (length > file.bytes - 8 || length > (1 << 24))
            throw std::runtime_error("Invalid Safetensors metadata length");
        const auto entries = nlohmann::json::parse(file.data + 8, file.data + 8 + length);
        const auto offset = length + 8;
        for (const auto &[key, value] : entries.items()) {
            if (!needed(key))
                continue;
            const auto shape = value.at("shape").get<std::vector<int>>();
            const auto range = value.at("data_offsets").get<std::array<std::size_t, 2>>();
            std::size_t n = 1;
            for (int d : shape) {
                if (d <= 0 || n > file.bytes / sizeof(float) / d)
                    throw std::runtime_error("Invalid shape for " + key);
                n *= d;
            }
            if (value.at("dtype") != "F32" || range[1] > file.bytes - offset || range[1] < range[0] ||
                range[1] - range[0] != n * sizeof(float))
                throw std::runtime_error("Invalid weight tensor " + key);
            Buffer buffer(n, stream.value);
            require(cudaMemcpyAsync(buffer.data, file.data + offset + range[0], n * sizeof(float),
                                    cudaMemcpyHostToDevice, stream.value));
            weights.emplace(key.substr(6), Weight{shape, std::move(buffer)});
        }
        require(cudaStreamSynchronize(stream.value));
        if (at(std::string(backbone) + "pos_embed").shape != std::vector<int>{1, 1370, 1536})
            throw std::runtime_error("Checkpoint is incompatible with DA3-GIANT-1.1");
    }

    const Weight &at(const std::string &name) const {
        const auto item = weights.find(name);
        if (item == weights.end())
            throw std::runtime_error("Missing model tensor " + name);
        return item->second;
    }
    const float *tensor(const std::string &name) const { return at(name).tensor.data; }
    Buffer allocate(std::size_t n) const { return Buffer(n, stream.value); }

    Buffer linear(const Buffer &input, int count, const std::string &key, bool relu = false) const {
        const auto &w = at(key + ".weight");
        const int out = w.shape[0], in = w.shape[1];
        auto result = allocate(std::size_t(count) * out);
        const float one = 1, zero = 0;
        require(cublasSgemm(blas.value, CUBLAS_OP_T, CUBLAS_OP_N, out, count, in, &one, w.tensor.data, in,
                            input.data, in, &zero, result.data, out));
        affine_bias<<<blocks(std::size_t(count) * out), threads, 0, stream.value>>>(
            result.data, tensor(key + ".bias"), count, out, relu);
        return result;
    }

    Buffer norm(const float *input, int count, int width, const std::string &key, float eps = 1e-5f) const {
        auto result = allocate(std::size_t(count) * width);
        normalize_rows<<<count, threads, 0, stream.value>>>(input, result.data, tensor(key + ".weight"),
                                                            tensor(key + ".bias"), width, eps);
        return result;
    }

    Image conv(const float *input, int h, int w, const std::string &key, int padding = 0, int stride = 1,
               bool transpose = false, int batch = 1) {
        const auto &weight = at(key + ".weight");
        const int ci = weight.shape[transpose ? 0 : 1], co = weight.shape[transpose ? 1 : 0];
        const int kh = weight.shape[2], kw = weight.shape[3];
        const int oh = transpose ? (h - 1) * stride - 2 * padding + kh : (h + 2 * padding - kh) / stride + 1;
        const int ow = transpose ? (w - 1) * stride - 2 * padding + kw : (w + 2 * padding - kw) / stride + 1;
        input_desc.set(batch, ci, h, w);
        output_desc.set(batch, co, oh, ow);
        require(cudnnSetFilter4dDescriptor(filter_desc.value, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
                                           weight.shape[0], weight.shape[1], kh, kw));
        require(cudnnSetConvolution2dDescriptor(conv_desc.value, padding, padding, stride, stride, 1, 1,
                                                CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
        require(cudnnSetConvolutionMathType(conv_desc.value, CUDNN_FMA_MATH));
        Image result(co, oh, ow, batch, stream.value);
        const float one = 1, zero = 0;
        std::size_t bytes = 0;
        if (transpose) {
            const auto algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
            require(cudnnGetConvolutionBackwardDataWorkspaceSize(dnn.value, filter_desc.value, input_desc.value,
                                                                 conv_desc.value, output_desc.value, algo,
                                                                 &bytes));
            auto space = allocate((bytes + 3) / 4);
            require(cudnnConvolutionBackwardData(dnn.value, &one, filter_desc.value, weight.tensor.data,
                                                 input_desc.value, input, conv_desc.value, algo, space.data,
                                                 bytes, &zero, output_desc.value, result.values.data));
        } else {
            const auto algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
            require(cudnnGetConvolutionForwardWorkspaceSize(dnn.value, input_desc.value, filter_desc.value,
                                                            conv_desc.value, output_desc.value, algo, &bytes));
            auto space = allocate((bytes + 3) / 4);
            require(cudnnConvolutionForward(dnn.value, &one, input_desc.value, input, filter_desc.value,
                                            weight.tensor.data, conv_desc.value, algo, space.data, bytes, &zero,
                                            output_desc.value, result.values.data));
        }
        const auto bias = weights.find(key + ".bias");
        if (bias != weights.end()) {
            bias_desc.set(1, co, 1, 1);
            require(cudnnAddTensor(dnn.value, &one, bias_desc.value, bias->second.tensor.data, &one,
                                   output_desc.value, result.values.data));
        }
        return result;
    }

    Image resize(const Image &input, int h, int w) const {
        Image out(input.channels, h, w, 1, stream.value);
        resize_bilinear<<<blocks(out.elements()), threads, 0, stream.value>>>(
            input.values.data, out.values.data, input.height, input.width, h, w, out.elements());
        return out;
    }

    Image positive(const Image &input) const {
        Image out(input.channels, input.height, input.width, 1, stream.value);
        positive_and_exponential<<<blocks(out.elements()), threads, 0, stream.value>>>(
            out.values.data, input.values.data, out.elements(), false, 0);
        return out;
    }

    void embed(Image &image, float aspect) const {
        embed_uv<<<blocks(image.elements()), threads, 0, stream.value>>>(image.values.data, image.channels,
                                                                         image.height, image.width, aspect);
    }

    Image residual(const Image &input, const std::string &key) {
        auto first = conv(positive(input).values.data, input.height, input.width, key + ".conv1", 1);
        auto result = conv(positive(first).values.data, first.height, first.width, key + ".conv2", 1);
        add_residual<<<blocks(result.elements()), threads, 0, stream.value>>>(
            result.values.data, input.values.data, nullptr, result.elements(), 1);
        return result;
    }

    Buffer rotary(int h, int w, bool global) const {
        const int count = h * w + 1;
        std::vector<float> table(count * 2 * head_dim);
        for (int p = 0; p < count; ++p)
            for (int d = 0; d < head_dim; ++d) {
                const int pos = p == 0 ? 0 : global ? 1 : 1 + (d < 32 ? (p - 1) / w : (p - 1) % w);
                const float angle = pos / std::pow(100.f, (d % 16) / 16.f);
                table[p * 2 * head_dim + d] = std::cos(angle);
                table[p * 2 * head_dim + head_dim + d] = std::sin(angle);
            }
        auto gpu = allocate(table.size());
        require(cudaMemcpyAsync(gpu.data, table.data(), table.size() * sizeof(float), cudaMemcpyHostToDevice,
                                stream.value));
        require(cudaStreamSynchronize(stream.value));
        return gpu;
    }

    Buffer attention(const Buffer &input, int seq, int batch, int stride, const std::string &key,
                     const Buffer *angles) const {
        const int count = batch * seq, elements = count * channels;
        auto q = allocate(elements), k = allocate(elements), v = allocate(elements);
        {
            const auto packed = linear(input, count, key + ".qkv");
            rearrange_qkv<<<blocks(elements), threads, 0, stream.value>>>(packed.data, q.data, k.data, v.data,
                                                                          seq, elements);
        }
        if (angles) {
            const auto qn = norm(q.data, elements / head_dim, head_dim, key + ".q_norm");
            const auto kn = norm(k.data, elements / head_dim, head_dim, key + ".k_norm");
            rotate_heads<<<blocks(elements), threads, 0, stream.value>>>(qn.data, q.data, angles->data, seq,
                                                                         stride, elements);
            rotate_heads<<<blocks(elements), threads, 0, stream.value>>>(kn.data, k.data, angles->data, seq,
                                                                         stride, elements);
        }
        const int groups = batch * heads;
        const long long head_stride = static_cast<long long>(seq) * head_dim;
        const int query_tile = std::min(seq, 192);
        auto scores = allocate(std::size_t(groups) * query_tile * seq);
        auto out = allocate(elements);
        const float attention_scale = 1.f / std::sqrt(float(head_dim)), one = 1, zero = 0;
        for (int begin = 0; begin < seq; begin += query_tile) {
            const int length = std::min(query_tile, seq - begin);
            const long long score_stride = static_cast<long long>(length) * seq;
            require(cublasSgemmStridedBatched(blas.value, CUBLAS_OP_T, CUBLAS_OP_N, seq, length, head_dim,
                                              &attention_scale, k.data, head_dim, head_stride,
                                              q.data + begin * head_dim, head_dim, head_stride, &zero,
                                              scores.data, seq, score_stride, groups));
            normalize_attention<<<length * groups, threads, 0, stream.value>>>(scores.data, seq);
            require(cublasSgemmStridedBatched(blas.value, CUBLAS_OP_N, CUBLAS_OP_N, head_dim, length, seq, &one,
                                              v.data, head_dim, head_stride, scores.data, seq, score_stride,
                                              &zero, out.data + begin * head_dim, head_dim, head_stride,
                                              groups));
        }
        auto joined = allocate(elements);
        reassemble_heads<<<blocks(elements), threads, 0, stream.value>>>(out.data, joined.data, seq, elements);
        return linear(joined, count, key + ".proj");
    }

    void block(Buffer &x, int i, int seq, const Buffer &local_angles, const Buffer &global_angles) const {
        const std::string key = std::string(backbone) + "blocks." + std::to_string(i);
        const bool joint = i >= camera_block && i % 2 == 1;
        const int rows = camera_count * seq;
        const int elements = rows * channels;
        if (i == camera_block)
            set_camera_tokens<<<blocks(camera_count * channels), threads, 0, stream.value>>>(
                x.data, tensor(std::string(backbone) + "camera_token"), seq);
        {
            const auto y = norm(x.data, rows, channels, key + ".norm1");
            const auto update = attention(y, joint ? rows : seq, joint ? 1 : camera_count, seq, key + ".attn",
                                          i < camera_block ? nullptr
                                          : joint          ? &global_angles
                                                           : &local_angles);
            add_residual<<<blocks(elements), threads, 0, stream.value>>>(
                x.data, update.data, tensor(key + ".ls1.gamma"), elements, channels);
        }
        const int hidden = at(key + ".mlp.w3.weight").shape[1];
        const auto enlarged = linear(norm(x.data, rows, channels, key + ".norm2"), rows, key + ".mlp.w12");
        auto gated = allocate(std::size_t(rows) * hidden);
        activate_swiglu<<<blocks(std::size_t(rows) * hidden), threads, 0, stream.value>>>(
            enlarged.data, gated.data, hidden, rows * hidden);
        const auto update = linear(gated, rows, key + ".mlp.w3");
        add_residual<<<blocks(elements), threads, 0, stream.value>>>(
            x.data, update.data, tensor(key + ".ls2.gamma"), elements, channels);
        require(cudaGetLastError());
    }

    Image decode(const std::array<Buffer, 4> &features, int view, int h, int w) {
        const int ph = h / patch_size, pw = w / patch_size, plane = ph * pw;
        const float aspect = float(w) / h;
        std::array<Image, 4> pyramid;
        for (int i = 0; i < 4; ++i) {
            const auto in = norm(features[i].data + std::size_t(view) * plane * 2 * channels, plane,
                                 2 * channels, "head.norm", 1e-5f);
            auto image = allocate(std::size_t(plane) * 2 * channels);
            tokens_to_image<<<blocks(std::size_t(plane) * 2 * channels), threads, 0, stream.value>>>(
                in.data, image.data, plane, 2 * channels);
            auto projected = conv(image.data, ph, pw, "head.projects." + std::to_string(i));
            embed(projected, aspect);
            if (i < 2)
                projected = conv(projected.values.data, ph, pw, "head.resize_layers." + std::to_string(i), 0,
                                 i == 0 ? 4 : 2, true);
            if (i == 3)
                projected = conv(projected.values.data, ph, pw, "head.resize_layers.3", 1, 2);
            pyramid[i] = conv(projected.values.data, projected.height, projected.width,
                              std::string(scratch) + "layer" + std::to_string(i + 1) + "_rn", 1);
        }
        auto x = std::move(pyramid[3]);
        for (int i = 3; i >= 0; --i) {
            const auto tag = std::string(scratch) + "refinenet" + std::to_string(i + 1);
            if (i < 3) {
                auto side = residual(pyramid[i], tag + ".resConfUnit1");
                add_residual<<<blocks(x.elements()), threads, 0, stream.value>>>(
                    x.values.data, side.values.data, nullptr, x.elements(), 1);
            }
            x = residual(x, tag + ".resConfUnit2");
            auto expanded =
                resize(x, i ? pyramid[i - 1].height : 2 * x.height, i ? pyramid[i - 1].width : 2 * x.width);
            x = conv(expanded.values.data, expanded.height, expanded.width, tag + ".out_conv");
        }
        x = conv(x.values.data, x.height, x.width, std::string(scratch) + "output_conv1", 1);
        x = resize(x, h, w);
        embed(x, aspect);
        x = conv(x.values.data, h, w, std::string(scratch) + "output_conv2.0", 1);
        x = conv(positive(x).values.data, h, w, std::string(scratch) + "output_conv2.2");
        positive_and_exponential<<<blocks(x.elements()), threads, 0, stream.value>>>(
            x.values.data, x.values.data, x.elements(), true, x.plane());
        return x;
    }

    DepthPrediction predict(const std::vector<float> &images, int w, int h) {
        if (w < patch_size || h < patch_size || w % patch_size || h % patch_size ||
            images.size() != std::size_t(camera_count * 3) * w * h)
            throw std::invalid_argument("Invalid NCHW input dimensions");
        const int ph = h / patch_size, pw = w / patch_size, seq = ph * pw + 1;
        const int rows = camera_count * seq, elements = rows * channels;
        auto patches = allocate(images.size());
        require(cudaMemcpyAsync(patches.data, images.data(), images.size() * sizeof(float),
                                cudaMemcpyHostToDevice, stream.value));
        const auto local_angles = rotary(ph, pw, false), global_angles = rotary(ph, pw, true);
        auto x = allocate(elements);
        {
            const auto embed_result = conv(patches.data, h, w, std::string(backbone) + "patch_embed.proj", 0,
                                           patch_size, false, camera_count);
            initialize_tokens<<<blocks(elements), threads, 0, stream.value>>>(
                embed_result.values.data, tensor(std::string(backbone) + "cls_token"),
                tensor(std::string(backbone) + "pos_embed"), x.data, ph, pw, 37);
        }
        const std::array<int, 4> stages{19, 27, 33, 39};
        std::array<Buffer, 4> features;
        auto local = allocate(elements);
        auto camera_features = allocate(camera_count * 2 * channels);
        std::size_t stage = 0;
        for (int i = 0; i < block_count; ++i) {
            if (i == stages[stage])
                require(cudaMemcpyAsync(local.data, x.data, std::size_t(elements) * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream.value));
            block(x, i, seq, local_angles, global_angles);
            if (i != stages[stage])
                continue;
            if (i == block_count - 1)
                gather_features<<<blocks(camera_count * 2 * channels), threads, 0, stream.value>>>(
                    local.data, x.data, camera_features.data, seq, true, camera_count * 2 * channels);
            const auto normalized = norm(x.data, rows, channels, std::string(backbone) + "norm");
            const int n = camera_count * (seq - 1) * 2 * channels;
            features[stage] = allocate(n);
            gather_features<<<blocks(n), threads, 0, stream.value>>>(local.data, normalized.data,
                                                                     features[stage].data, seq, false, n);
            ++stage;
        }

        DepthPrediction out{};
        out.width = w;
        out.height = h;
        camera_features = linear(camera_features, camera_count, "cam_dec.backbone.0", true);
        camera_features = linear(camera_features, camera_count, "cam_dec.backbone.2", true);
        const auto translation = linear(camera_features, camera_count, "cam_dec.fc_t");
        const auto rotation = linear(camera_features, camera_count, "cam_dec.fc_qvec");
        const auto fov = linear(camera_features, camera_count, "cam_dec.fc_fov.0", true);
        for (int view = 0; view < camera_count; ++view) {
            auto *pose = out.camera[view].data();
            require(cudaMemcpyAsync(pose, translation.data + view * 3, 3 * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream.value));
            require(cudaMemcpyAsync(pose + 3, rotation.data + view * 4, 4 * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream.value));
            require(cudaMemcpyAsync(pose + 7, fov.data + view * 2, 2 * sizeof(float), cudaMemcpyDeviceToHost,
                                    stream.value));
            auto image = decode(features, view, h, w);
            const auto pixels = std::size_t(w) * h;
            out.depth[view].resize(pixels);
            out.confidence[view].resize(pixels);
            require(cudaMemcpyAsync(out.depth[view].data(), image.values.data, pixels * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream.value));
            require(cudaMemcpyAsync(out.confidence[view].data(), image.values.data + pixels,
                                    pixels * sizeof(float), cudaMemcpyDeviceToHost, stream.value));
        }
        require(cudaStreamSynchronize(stream.value));
        return out;
    }
};

GiantDepth::GiantDepth(const std::filesystem::path &checkpoint) : net_(std::make_unique<Network>(checkpoint)) {}
GiantDepth::~GiantDepth() = default;
GiantDepth::GiantDepth(GiantDepth &&) noexcept = default;
GiantDepth &GiantDepth::operator=(GiantDepth &&) noexcept = default;
DepthPrediction GiantDepth::predict(const std::vector<float> &rgb_nchw, int width, int height) {
    return net_->predict(rgb_nchw, width, height);
}
} // namespace face
