# SIMPLE ADI–TDMA: Multi-Block CUDA Version

The four original CPU files remain unchanged. The following files were added:

- `cuda_solver.cu`: CUDA C++ kernels executed on the GPU.
- `run_cuda.py`: launcher using CUDA Toolkit NVRTC just-in-time compilation and the CUDA Driver API.
- `verify_cuda.py`: recompiles the original CPU program and compares the complete staggered fields after the same number of iterations.
- `benchmark_cuda.py`: compares single-block and multi-block implementations sequentially, without overlapping performance tests.

This is neither a NumPy/CPU solver nor a CUDA simulator. Python handles configuration, launches, summary retrieval every 100 iterations, and final output; NumPy is used only for host buffers and output. CuPy, Numba, and MSVC are not required. An NVIDIA driver, CUDA Toolkit, Windows Python, and NumPy are required.

## Running Locally

### Nonuniform grids

`--rx` and `--ry` specify the stretching ratios in each direction (default: 1, uniform). Cell widths increase by a factor of $r$ per cell from each wall toward the center, as in the CPU version's `cavity_mesh.hpp`. `--nx`, `--ny`, `--rx`, and `--ry` can be set independently. The mesh is generated once on the host; all coefficients and residuals are subsequently calculated from its geometry arrays. Output filenames for stretched grids include `_rx=…_ry=…`; uniform-grid filenames are unchanged.

```powershell
& $py .\run_cuda.py --scheme quick --nx 81 --ny 81 --rx 1.0443 --ry 1.0443 --re 5000 --fixed-gamma 1 --alpha-u 0.5 --alpha-p 0.1 --anderson-depth 8 --anderson-interval 20 --tolerance 1e-8
```

Validation: on a uniform grid, the iteration count matched the GPU version before the changes, with field differences of approximately $10^{-16}$. For a nonuniform grid with $N=81$, $r=1.0443$, and Re=5000, the GPU and CPU versions required 9,152 and 9,151 iterations, respectively, with maximum relative field differences on the order of $10^{-12}$.

### Default parameters

`--alpha-u` defaults to 0.5 and `--alpha-p` defaults to 0.1.

### Anderson acceleration (validated QUICK configuration)

The validated CPU configuration uses full QUICK without continuation (`--fixed-gamma 1`), $\alpha_U=0.5$, $\alpha_P=0.1$, Anderson depth 8, and one proposal every 20 iterations. Run the GPU version with the same parameters:

```powershell
cd 'C:\Users\Ping\Documents\gdrive\My Drive\Computational_Fluid_Dynamics\assignment_3\ADI_TDMA_GPU'
$py = 'C:\Users\Ping\.local\share\opencode\scientific-python\Scripts\python.exe'

# QUICK, N=81, Re=5000 (measured: approximately 13,800 iterations and 90 seconds)
& $py .\run_cuda.py --scheme quick --nx 81 --ny 81 --re 5000 --backend multi --blocks 11 --threads 32 --line-lanes 8 --fixed-gamma 1 --alpha-u 0.5 --alpha-p 0.1 --anderson-depth 8 --anderson-interval 20 --tolerance 1e-8

# QUICK, N=161, Re=5000
& $py .\run_cuda.py --scheme quick --nx 161 --ny 161 --re 5000 --backend multi --blocks 21 --threads 32 --line-lanes 8 --fixed-gamma 1 --alpha-u 0.5 --alpha-p 0.1 --anderson-depth 8 --anderson-interval 20 --tolerance 1e-8

# MINMOD with the same settings (convergence not yet validated)
& $py .\run_cuda.py --scheme minmod --nx 81 --ny 81 --re 5000 --backend multi --blocks 11 --threads 32 --line-lanes 8 --fixed-gamma 1 --alpha-u 0.5 --alpha-p 0.1 --anderson-depth 8 --anderson-interval 20 --tolerance 1e-8
```

The configuration uses 11 blocks for N=81 and 21 blocks for N=161 (`ceil(N/8)`; the RTX 2060 has 30 SMs), with 32 threads and 8 line lanes per block. This matches the automatic selection but has not been performance-tuned; additional comparisons are needed to find the fastest configuration.

- `--anderson-depth 0` (default) disables Anderson acceleration and gives bitwise-identical behavior to the version before its addition (checked for 17x9 and 41x41).
- Anderson acceleration runs on the host: at the end of each proposal window, u, v, and p are downloaded; the proposal is calculated, uploaded, and evaluated against the original equation residuals using the GPU `evaluate` kernel. It is accepted only if the momentum residual decreases and the continuity residual does not increase significantly.
- Proposal windows match the CPU version: starting at 0, a proposal is made every `--anderson-interval` iterations; history is cleared and the window restarts at each stage change.
- The `anderson` field in `run_metrics.json` records accepted and rejected proposals and host-side field transfers.
- With Anderson enabled, host synchronization and field transfers occur every 20 iterations. Each iteration is therefore slower than a GPU-only iteration, but the reduced iteration count made the measured total runtime shorter.

### Quick start: 41x41, Re5000

Open PowerShell, change to the program directory, and run:

```powershell
cd 'C:\Users\Ping\Documents\gdrive\My Drive\Computational_Fluid_Dynamics\assignment_3\ADI_TDMA_GPU'

$py = 'C:\Users\Ping\.local\share\opencode\scientific-python\Scripts\python.exe'

& $py .\run_cuda.py --scheme minmod --nx 41 --ny 41 --re 5000 --backend multi --blocks 8 --threads 32 --line-lanes 8
```

This runs MINMOD on the local RTX 2060 using 8 blocks of 32 threads, 8 of which perform TDMA line solves in each block. Residuals are reported every 100 SIMPLE iterations. No prior benchmark or manual compilation is required; the launcher automatically compiles the CUDA kernels just in time.

### Switching to QUICK or changing the case

To use QUICK, change `--scheme minmod` to `--scheme quick`:

```powershell
& $py .\run_cuda.py --scheme quick --nx 41 --ny 41 --re 5000 --backend multi --blocks 8 --threads 32 --line-lanes 8
```

Use `--nx` and `--ny` to change the grid and `--re` to change the Reynolds number. For example, 321x321 at Re5000:

```powershell
& $py .\run_cuda.py --scheme minmod --nx 321 --ny 321 --re 5000 --backend multi --blocks 30 --threads 32 --line-lanes 16
```

| Parameter | Meaning |
|---|---|
| `--scheme minmod` / `quick` | Convection discretization scheme |
| `--nx`, `--ny` | Number of grid cells in the x and y directions |
| `--re` | Signed lid velocity in this model; its absolute value is the Reynolds number |
| `--backend multi` | Use the multi-block GPU solver |
| `--blocks` | Number of blocks; no source-code changes required |
| `--threads` | Total threads per block |
| `--line-lanes` | Threads per block responsible for TDMA line solves |

The block configurations above are candidates from short local tests and are not guaranteed to be optimal for every scheme and case. If `--blocks` is omitted or set to 0, the program selects a value based on the hardware and number of lines. Benchmark candidates are not yet applied automatically, so the N41 default is 6 blocks rather than the 8 manually specified in the example.

### Normal runs and output

A normal run does not require `--fixed-gamma` or `--metrics-only`, and does not execute the original `.cpp` files. By default, continuation gradually introduces the full higher-order correction.

Each run creates a separate results directory, `results/<timestamp>_<scheme>/`:

- `.plt`: Tecplot field and residual history.
- `final_state.dat`: complete velocity and pressure fields, including ghost cells.
- `run_metrics.json`: convergence status, iteration count, and runtime; use this file to confirm convergence.

CUDA device 0 is selected by default; the actual GPU is printed at startup. The development machine uses an RTX 2060 and CUDA Toolkit 12.1, with just-in-time compilation for `compute_75`. `--use_fast_math` is not used, and fused multiply-add is disabled to facilitate comparison with the original CPU implementation.

The original model uses `rho=mu=L=1`, so `--re 5000` specifies a lid velocity of 5000; it does not switch to a different scaling with viscosity 1/5000.

The default is `--backend multi`. The older single-block implementation remains available as `--backend single`. Both share the same discretization and line solvers, enabling comparisons at equal workloads. The multi-block implementation uses the Toolkit's `cooperative_groups.h` and still does not require MSVC.

## Algorithm and Data Residency

- Double precision, QUICK/MINMOD deferred correction, reflected ghost cells, under-relaxation, and ADI shifts follow the CPU implementation.
- Continuation stages use gamma = 0, 0.25, 0.5, 0.75, and 1. Intermediate stages use a residual threshold of `1e-4` and the final stage uses `1e-8`; both residuals must meet the threshold.
- Each SIMPLE momentum predictor uses 3 ADI cycles. Each pressure correction uses at most 200 cycles with a relative residual target of 0.005, including the reference cell.
- Each line is solved by one thread using Thomas forward elimination and back substitution, without PCR. Different lines run concurrently; the x direction is completed before the y direction begins.
- Fields, directional coefficients, and prefactorization results use contiguous storage. Forward elimination writes directly to the destination field rather than using a shared single-line `work.line` buffer.
- Cell-wise work is distributed across threads over the entire grid. Line solves use a smaller number of active line threads per block, avoiding assignment of all 41 lines to the first block.
- Directions are separated by valid cooperative grid synchronization using `cooperative_groups::this_grid().sync()`, not by treating `__syncthreads()` as cross-block synchronization or using a custom spin barrier.
- Assembly, TDMA, pressure reference shifting, corrections, boundaries, residuals, gamma transitions, and final convergence checks all run on the GPU.
- During normal iterations, 20 statistics are downloaded per launch (5 iterations by default), without host synchronization or data transfers for every pressure cycle; residuals are reported every 100 iterations. Early convergence stops on the device, and the host receives the actual stopping iteration. With Anderson enabled, full u, v, and p fields are additionally transferred every `--anderson-interval` iterations.
- The u, v, and p fields, including ghost cells, are downloaded at the end. The report history retains only every 100th iteration and the final entry; complete fields are not output at every iteration.

### Multi-block configuration and limitations

At startup, the program queries the hardware SM count and cooperative-launch support and checks the block count against the actual residency capacity of the compiled kernel. The local RTX 2060 reports 30 SMs and supports cooperative launches. Different blocks handle different data; they do not redundantly solve the same line.

This implementation does not split the work into many separate kernels. Cooperative launch allows multiple blocks to synchronize safely inside one kernel, reducing host launch overhead for pressure iterations while retaining device-side convergence checks for each cycle. Maximum and minimum values use a three-level warp, block, and grid reduction.

Pressure residuals are calculated from values that have not yet been overwritten but have had the same reference subtracted. The field is shifted only after reduction synchronization completes all neighboring-cell reads. This combines synchronization without changing reference handling or stopping criteria for each cycle.

`--blocks` sets the block count; by default it is selected from the grid and hardware. `--threads` accepts 32, 64, 128, or 256. `--line-lanes` accepts 4, 8, 16, or 32 line-solving threads per block; the remaining threads still participate in cell-wise work and synchronization. These are not SM counts; actual assignment is determined by the GPU scheduler.

Metrics also record the block count, hardware SM count, and a snapshot of SM IDs from the last launch. SM IDs need not be consecutive. The number of distinct IDs only demonstrates assignment to multiple SMs; it does not represent SM utilization over the entire run.

The target grid range is 11–321, with smaller boundary regression tests also retained. Line recurrences and global synchronization can offset gains on small grids. Speedups are not guaranteed for every N, block count, or GPU, and increasing the block count alone does not guarantee acceleration.

GPUs or drivers without cooperative-launch support report an explicit error; use `--backend single` manually. The program does not silently substitute unsafe synchronization.

Each kernel launch performs 5 SIMPLE iterations by default, with launches continuing until 100 iterations before summary retrieval. When either dimension reaches 161, this automatically decreases to 1 iteration per launch to reduce Windows display-driver timeout risk; summary transfers do not become more frequent. This is not a general-purpose large-grid or HPC solver.

## Output and Options

The default output directory is `results/<timestamp>_<scheme>/`. When `--output` is specified, the directory must not already exist, preventing previous results from being overwritten.

- `final_state.dat`: `SIMPLE_STAGGERED_V1` format, identical to the original CPU version.
- `*_cuda_adi_tdma_*.plt`: Tecplot ASCII field and residual history. Output is also written for an unconverged run if the field remains finite; check the metrics to determine success.
- `run_metrics.json`: convergence and failure reasons, timing, residuals, iteration counts, and transfer volumes.

`wall_seconds` is host wall-clock time for the iteration loop, including required summary synchronization and printing, but excluding just-in-time compilation and final field output. `compile_seconds` is reported separately. This is not pure GPU kernel timing.

Other options include `--max-iterations`, `--momentum-sweeps`, `--pressure-sweeps`, `--alpha-u`, `--alpha-p`, `--tolerance`, and `--stage-tolerance`. `--fixed-gamma 1` disables continuation, but direct use of the full higher-order terms at Re5000 is not guaranteed to converge.

`--metrics-only` is intended for short performance tests without downloading or writing the full fields. `--no-tecplot` still saves the checkpoint and metrics, skipping only the larger Tecplot text file.

Successful convergence returns 0. Reaching the iteration limit, a numerical error, or a CUDA error returns a nonzero code. Reaching the pressure inner-iteration limit is not mistaken for outer-iteration convergence.

## CPU/GPU Regression Validation

```powershell
& $py .\verify_cuda.py
& $py .\verify_cuda.py --striding-only --output .\results\verification_striding_new
```

The default compiler is `C:\mingw64\bin\g++.exe`. For each of the two schemes, tests cover 2x2 zero flow, 2x3, 17x9 and 9x17 reversed-lid cases, and 41x41 Re5000. Each case tests both default continuation and fixed gamma=1, for 20 cases total, avoiding validation of only the initial first-order upwind stage. Both CPU and GPU runs use at most 100 SIMPLE iterations and compare the actual stopping iteration and complete u, v, and p fields including ghost cells. Results are written to `results/verification/comparison.json`; if the directory already exists, use `--output` to specify a new location.

## Multi-Block Performance and Range Tests

```powershell
& $py .\benchmark_cuda.py
& $py .\verify_cuda.py --range-only --iterations 20 --output .\results\verification_range_new
```

By default, the benchmark runs the same 100 SIMPLE iterations at Re5000 and fixed gamma=1 for 11, 41, 81, 161, and 321 grids. It compares the single-block backend with 2, 4, 8, 16, and 30 blocks and checks pressure cycle counts and residual consistency. This is not a full convergence test; timing excludes just-in-time compilation and field output. Do not run other GPU work concurrently with the tests.

Multi-block results are in `results/benchmark_multiblock_tuning/REPORT.md`. `TEST_RESULTS.md` retains historical results from the first version and should not be confused with this benchmark.
