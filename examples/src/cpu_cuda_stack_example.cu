/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/*
 * A demo application to show how to use STAT with GPU workloads using CUDA-GDB.
 *
 * Run with --cpu [SECONDS] or --gpu [SECONDS [CYCLES]].
 * With no arguments, the example runs on the CPU for 120 seconds.
 * GPU mode requires a CUDA build and defaults to 25 billion cycles per kernel.
 * The two kernels run on separate streams and take different device call paths.
 */

#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

#ifdef __CUDACC__
#include <chrono>
#include <cuda_runtime.h>
#endif

static void wait_on_host(unsigned int seconds)
{
    std::printf("ready pid=%ld\n", static_cast<long>(getpid()));
    std::fflush(stdout);
    sleep(seconds);
}

#ifdef __CUDACC__
static void check_cuda_status(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

__device__ __noinline__ void wait_on_device(unsigned long long cycles)
{
    const auto start = clock64();
    while (clock64() - start < cycles)
    {
    }
}

__device__ __noinline__ void run_batches(unsigned long long cycles)
{
    const auto half = cycles / 2;
    wait_on_device(half);
    wait_on_device(cycles - half);
}

__global__ void stat_batched_kernel(unsigned long long cycles)
{
    run_batches(cycles);
}

__device__ __noinline__ void poll_until_timeout(unsigned long long cycles)
{
    const auto start = clock64();
    while (clock64() - start < cycles)
    {
    }
}

__global__ void stat_polling_kernel(unsigned long long cycles)
{
    poll_until_timeout(cycles);
}

static void run_cuda_workload(unsigned int seconds, unsigned long long cycles)
{
    using Clock = std::chrono::steady_clock;

    // assume the GPU is available on this node
    check_cuda_status(cudaSetDevice(0));

    cudaStream_t batch_stream, poll_stream;
    check_cuda_status(cudaStreamCreateWithFlags(&batch_stream, cudaStreamNonBlocking));
    check_cuda_status(cudaStreamCreateWithFlags(&poll_stream, cudaStreamNonBlocking));

    const auto deadline = Clock::now() + std::chrono::seconds(seconds);

    // Wait for both streams before checking the wall-clock deadline.
    do
    {
        stat_batched_kernel<<<1, 64, 0, batch_stream>>>(cycles);
        check_cuda_status(cudaGetLastError());
        stat_polling_kernel<<<1, 32, 0, poll_stream>>>(cycles);
        check_cuda_status(cudaGetLastError());
        std::printf("kernel running pid=%ld\n", static_cast<long>(getpid()));
        std::fflush(stdout);
        check_cuda_status(cudaDeviceSynchronize());
    } while (Clock::now() < deadline);

    check_cuda_status(cudaStreamDestroy(poll_stream));
    check_cuda_status(cudaStreamDestroy(batch_stream));
}
#endif

int main(int argc, char **argv)
{
    const std::string mode = argc > 1 ? argv[1] : "--cpu";
    const bool gpu = mode == "--gpu";

    if ((mode != "--cpu" && !gpu) || argc > (gpu ? 4 : 3))
    {
        std::fputs("Invalid mode or too many arguments.\n", stderr);
        std::fprintf(stderr, "Syntax: %s [--cpu [SECONDS] | --gpu [SECONDS [CYCLES]]]\n", argv[0]);
        return 2;
    }

    const auto seconds = argc > 2 ? static_cast<unsigned int>(std::strtoul(argv[2], nullptr, 10)) : 120U;

    if (!gpu)
        wait_on_host(seconds);
#ifdef __CUDACC__
    else
    {
        const auto cycles = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 25000000000ULL;
        run_cuda_workload(seconds, cycles);
    }
#else
    else
    {
        std::fprintf(stderr, "Build this example with nvcc to use --gpu.\n");
        return 2;
    }
#endif
    return 0;
}
