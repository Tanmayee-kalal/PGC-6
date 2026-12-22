# Experiment 6: Memory Optimization in CUDA

**Course:** Parallel and GPU Computing

## 1. Project Overview

This experiment studies the impact of global memory access patterns and shared memory optimization on CUDA performance.

It implements and compares uncoalesced and coalesced matrix transpose operations using CUDA. It also implements naive matrix multiplication to evaluate GPU computational performance.

The experiment focuses on memory coalescing, shared memory, bank conflicts, execution time and effective memory bandwidth.

## 2. Objectives

- Understand global memory access patterns in CUDA.
- Implement uncoalesced matrix transpose.
- Optimize matrix transpose using shared memory.
- Understand memory coalescing and shared memory bank conflicts.
- Implement shared-memory padding to improve performance.
- Perform matrix multiplication using CUDA.
- Compare execution time and memory bandwidth.
- Verify computational correctness.

## 3. Technologies Used

- **CUDA C++:** GPU kernel implementation.
- **C++:** Host-side programming.
- **NVIDIA GeForce RTX 5060 Ti:** GPU execution.
- **NVCC:** CUDA compiler.
- **Python:** Performance chart generation.
- **Visual Studio Developer Command Prompt:** Build and execution environment.

## 4. Implementation Details

### A. Uncoalesced Matrix Transpose

Implements a basic matrix transpose where adjacent threads perform contiguous global memory reads but strided global memory writes.

This results in inefficient memory transactions and reduced bandwidth.

### B. Coalesced Matrix Transpose

Uses shared memory to optimize matrix transpose operations.

The implementation includes:
- 32 × 32 shared-memory tiles.
- Coalesced global memory reads and writes.
- Swapped block coordinates during output.
- Shared-memory padding using a 32 × 33 tile.
- Synchronization using `__syncthreads()`.

### C. Naive Matrix Multiplication

Implements CUDA matrix multiplication where each GPU thread calculates one output matrix element.

Each thread computes the dot product of a row of matrix A and a column of matrix B.

### D. Correctness Verification

The experiment verifies:
- Uncoalesced transpose output.
- Coalesced transpose output.
- Matrix multiplication output against CPU reference calculations.

All three implementations passed their correctness checks in the reported benchmark runs.

## 5. Experimental Setup

| Parameter | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| CUDA Architecture | sm_120 |
| Transpose Matrix | 4096 × 4096 |
| Matrix Multiplication | 1024 × 1024 |
| Thread Block | 32 × 32 |
| Grid Dimensions (Transpose) | 128 × 128 |
| Benchmark Runs | 3 |

## 6. Performance Results

### A. Matrix Transpose

| Configuration | Average Execution Time | Bandwidth |
|---|---:|---:|
| Uncoalesced | 0.809 ms | 165.93 GB/s |
| Coalesced | 0.444 ms | 302.71 GB/s |

**Average Speedup:** 1.83×

The coalesced implementation achieved approximately 82.4% higher effective memory bandwidth.

### B. Naive Matrix Multiplication

| Metric | Average Result |
|---|---:|
| Matrix Size | 1024 × 1024 |
| Execution Time | 1.530 ms |
| Performance | 1403.87 GFLOPS |
| Correctness | PASS |

## 7. Repository Structure

```text
Experiment_6/
│
├── src/
│   ├
