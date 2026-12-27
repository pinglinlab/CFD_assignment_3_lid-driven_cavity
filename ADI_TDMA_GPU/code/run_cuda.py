"""CUDA Toolkit/NVRTC host; only Python stdlib + NumPy are required.

All SIMPLE arithmetic, convergence tests and gamma transitions run on CUDA.
The host reads 20 doubles per launch, and full fields only when Anderson
acceleration proposes a state (every --anderson-interval iterations) or at output.
Anderson acceleration (CPU-verified algorithm, simple_anderson_acceleration.hpp)
is applied on the host; proposals are checked with the original residuals on the GPU.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

NS = 20  # number of scalar statistics slots, must match enum in cuda_solver.cu
I_ITER, I_STAGE, I_GAMMA, I_MOM, I_CONT, I_ERROR, I_DONE, I_STAGE_EVENT = 0, 1, 2, 3, 4, 8, 9, 17
I_EVAL_MOM, I_EVAL_CONT, I_RESIDUAL_GAMMA = 18, 19, 16


class Anderson:
    """Type-II Anderson mixing; direct port of simple_anderson_acceleration.hpp."""

    def __init__(self, depth):
        self.depth = depth
        self.start_state = None
        self.values, self.defects = [], []

    def start(self, state):
        self.start_state = state.copy()

    def clear(self):
        self.values, self.defects = [], []

    def propose(self, current):
        if self.depth <= 0 or self.start_state is None or self.start_state.size != current.size:
            return None
        self.values.append(current.copy())
        self.defects.append(current - self.start_state)
        if len(self.values) > self.depth + 1:
            self.values.pop(0)
            self.defects.pop(0)
        m = len(self.values) - 1
        if m == 0:
            return None
        df = [self.defects[k + 1] - self.defects[k] for k in range(m)]
        scale = max(float(np.dot(d, d)) for d in df)
        if not (scale > 0.0) or not math.isfinite(scale):
            return None
        matrix = np.empty((m, m))
        rhs = np.empty(m)
        for k in range(m):
            for l in range(m):
                matrix[k, l] = np.dot(df[k], df[l]) / scale
            matrix[k, k] += 1e-10  # relative Tikhonov regularization, as in the C++ version
            rhs[k] = np.dot(df[k], self.defects[-1]) / scale
        try:
            gamma = np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            return None
        magnitude = float(np.abs(gamma).sum())
        if not math.isfinite(magnitude):
            return None
        damping = 50.0 / magnitude if magnitude > 50.0 else 1.0
        proposed = current.copy()
        for k in range(m):
            proposed -= damping * gamma[k] * (self.values[k + 1] - self.values[k])
        return proposed if np.all(np.isfinite(proposed)) else None


class Cuda:
    def __init__(self):
        toolkit = Path(os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1"))
        self.toolkit = toolkit
        self.dll_directory = os.add_dll_directory(str(toolkit / "bin"))
        self.driver = ct.WinDLL("nvcuda.dll")
        candidates = sorted((toolkit / "bin").glob("nvrtc64_*.dll"))
        if not candidates:
            raise RuntimeError(f"NVRTC not found in {toolkit / 'bin'}")
        self.rtc = ct.WinDLL(str(candidates[-1]))
        self.allocations = []
        self.context = ct.c_void_p()
        self.module = ct.c_void_p()
        self.bindings = {}
        self.functions = {}
        self.bind(self.driver, "cuInit", [ct.c_uint])(0)
        device = ct.c_int()
        self.bind(self.driver, "cuDeviceGet", [ct.POINTER(ct.c_int), ct.c_int])(ct.byref(device), 0)
        name = ct.create_string_buffer(256)
        self.bind(self.driver, "cuDeviceGetName", [ct.c_void_p, ct.c_int, ct.c_int])(name, 256, device)
        self.name = name.value.decode()
        self.bind(self.driver, "cuCtxCreate_v2", [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int])(ct.byref(self.context), 0, device)
        self.major, self.minor = ct.c_int(), ct.c_int()
        attribute = self.bind(self.driver, "cuDeviceGetAttribute", [ct.POINTER(ct.c_int), ct.c_int, ct.c_int])
        attribute(ct.byref(self.major), 75, device)
        attribute(ct.byref(self.minor), 76, device)
        self.sm_count, self.cooperative = ct.c_int(), ct.c_int()
        attribute(ct.byref(self.sm_count), 16, device)
        attribute(ct.byref(self.cooperative), 95, device)

    def bind(self, dll, name, types):
        if name not in self.bindings:
            function = getattr(dll, name)
            function.argtypes = types
            function.restype = ct.c_int

            def checked(*args):
                code = function(*args)
                if code:
                    raise RuntimeError(f"{name}: CUDA error {code}")

            self.bindings[name] = checked
        return self.bindings[name]

    def compile(self, source, options):
        program = ct.c_void_p()
        self.bind(self.rtc, "nvrtcCreateProgram", [ct.POINTER(ct.c_void_p), ct.c_char_p, ct.c_char_p, ct.c_int, ct.c_void_p, ct.c_void_p])(
            ct.byref(program), source.encode(), b"cuda_solver.cu", 0, None, None)
        try:
            opts = (ct.c_char_p * len(options))(*(x.encode() for x in options))
            compile_program = self.rtc.nvrtcCompileProgram
            compile_program.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_char_p)]
            compile_program.restype = ct.c_int
            code = compile_program(program, len(options), opts)
            if code:
                size = ct.c_size_t()
                self.bind(self.rtc, "nvrtcGetProgramLogSize", [ct.c_void_p, ct.POINTER(ct.c_size_t)])(program, ct.byref(size))
                log = ct.create_string_buffer(size.value)
                self.bind(self.rtc, "nvrtcGetProgramLog", [ct.c_void_p, ct.c_void_p])(program, log)
                raise RuntimeError(log.value.decode())
            size = ct.c_size_t()
            self.bind(self.rtc, "nvrtcGetPTXSize", [ct.c_void_p, ct.POINTER(ct.c_size_t)])(program, ct.byref(size))
            ptx = ct.create_string_buffer(size.value)
            self.bind(self.rtc, "nvrtcGetPTX", [ct.c_void_p, ct.c_void_p])(program, ptx)
            self.bind(self.driver, "cuModuleLoadData", [ct.POINTER(ct.c_void_p), ct.c_void_p])(ct.byref(self.module), ptx)
        finally:
            self.bind(self.rtc, "nvrtcDestroyProgram", [ct.POINTER(ct.c_void_p)])(ct.byref(program))

    def malloc(self, size):
        pointer = ct.c_uint64()
        self.bind(self.driver, "cuMemAlloc_v2", [ct.POINTER(ct.c_uint64), ct.c_size_t])(ct.byref(pointer), size)
        self.allocations.append(pointer)
        self.bind(self.driver, "cuMemsetD8_v2", [ct.c_uint64, ct.c_ubyte, ct.c_size_t])(pointer, 0, size)
        return pointer

    def function(self, name):
        if name not in self.functions:
            function = ct.c_void_p()
            self.bind(self.driver, "cuModuleGetFunction", [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p])(
                ct.byref(function), self.module, name.encode())
            self.functions[name] = function
        return self.functions[name]

    def resident_blocks(self, name, threads):
        active = ct.c_int()
        self.bind(self.driver, "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                  [ct.POINTER(ct.c_int), ct.c_void_p, ct.c_int, ct.c_size_t])(
            ct.byref(active), self.function(name), threads, 0)
        return active.value * self.sm_count.value

    def launch(self, name, *args, blocks=1, threads=128, cooperative=False):
        function = self.function(name)
        pointers = (ct.c_void_p * len(args))(*(ct.cast(ct.byref(x), ct.c_void_p) for x in args))
        if cooperative:
            self.bind(self.driver, "cuLaunchCooperativeKernel", [ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_uint,
                      ct.c_uint, ct.c_uint, ct.c_uint, ct.c_uint, ct.c_void_p, ct.c_void_p])(
                function, blocks, 1, 1, threads, 1, 1, 0, None, pointers)
        else:
            self.bind(self.driver, "cuLaunchKernel", [ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_uint,
                  ct.c_uint, ct.c_uint, ct.c_uint, ct.c_uint, ct.c_void_p, ct.c_void_p, ct.c_void_p])(
                function, blocks, 1, 1, threads, 1, 1, 0, None, pointers, None)

    def download(self, pointer, shape):
        array = np.empty(shape, dtype=np.float64)
        self.bind(self.driver, "cuMemcpyDtoH_v2", [ct.c_void_p, ct.c_uint64, ct.c_size_t])(
            array.ctypes.data, pointer, array.nbytes)
        return array

    def upload(self, pointer, array):
        array = np.ascontiguousarray(array, dtype=np.float64)
        self.bind(self.driver, "cuMemcpyHtoD_v2", [ct.c_uint64, ct.c_void_p, ct.c_size_t])(
            pointer, array.ctypes.data, array.nbytes)

    def close(self):
        for pointer in reversed(self.allocations):
            self.bind(self.driver, "cuMemFree_v2", [ct.c_uint64])(pointer)
        self.allocations.clear()
        if self.module:
            self.bind(self.driver, "cuModuleUnload", [ct.c_void_p])(self.module)
        if self.context:
            self.bind(self.driver, "cuCtxDestroy_v2", [ct.c_void_p])(self.context)
            self.context = ct.c_void_p()


def write_outputs(output, args, fields, history, mesh):
    u, v, p = fields
    with (output / "final_state.dat").open("w", encoding="ascii") as stream:
        stream.write(f"SIMPLE_STAGGERED_V1 {args.nx} {args.ny} {args.re:.17e}\n")
        for field in fields:
            np.savetxt(stream, field, fmt="%.17e")
    if args.no_tecplot:
        return
    # Stretched meshes get rx/ry in the name so uniform results are never overwritten.
    stretch = "" if mesh.uniform else f"_rx={args.rx:g}_ry={args.ry:g}"
    path = output / f"{args.scheme}_cuda_adi_tdma_{args.nx}x{args.ny}{stretch}_Re={abs(args.re):g}.plt"
    with path.open("w", encoding="ascii") as stream:
        stream.write('VARIABLES = "x", "y", "velocity", "U", "V", "Iteration", "Momentum Residual", "Continuity Residual"\n')
        stream.write(f'ZONE T="{args.nx}x{args.ny}", I={args.nx}, J={args.ny}, F=POINT\n')
        for j in range(1, args.ny + 1):
            for i in range(1, args.nx + 1):
                uc = 0.5 * (u[j, i] + u[j, i+1])
                vc = 0.5 * (v[j, i] + v[j+1, i])
                stream.write(f"{mesh.xc[i]:.12e} {mesh.yc[j]:.12e} {math.hypot(uc,vc):.12e} {uc:.12e} {vc:.12e} 0 0 0\n")
        stream.write(f'ZONE T="Residual History", I={len(history)}, F=POINT\n')
        for row in history:
            stream.write(f"0 0 0 0 0 {row['iteration']} {row['momentum']:.17e} {row['continuity']:.17e}\n")


def stretched_axis(n, r):
    """One axis of cavity_mesh.hpp: cell widths grow by r per cell from each wall, symmetric, sum to 1."""
    if not (r > 0.0) or not math.isfinite(r):
        raise ValueError("stretching ratio must be finite and > 0")
    logr = math.log(r)
    reference = ((n - 1) // 2) * logr if logr > 0.0 else 0.0  # avoids overflow of r**d
    width = np.zeros(n + 2)
    for i in range(1, n + 1):
        width[i] = math.exp(min(i - 1, n - i) * logr - reference)
    width[1:n + 1] /= width[1:n + 1].sum()
    face = np.zeros(n + 1)  # face[k] lies between nodes k and k+1
    for i in range(1, n // 2 + 1):
        face[i] = face[i - 1] + width[i]
    face[n] = 1.0
    for i in range(n - 1, n // 2, -1):
        face[i] = 1.0 - face[n - i]
    if n % 2 == 0:
        face[n // 2] = 0.5
    center = np.zeros(n + 2)
    center[1:n + 1] = 0.5 * (face[0:n] + face[1:n + 1])
    center[0], center[n + 1] = -center[1], 2.0 - center[n]
    span = np.zeros(n + 2)  # distance between neighboring centers
    span[0], span[n] = width[1], width[n]
    for k in range(1, n):
        span[k] = 0.5 * (width[k] + width[k + 1])
    return width, face, center, span


class Mesh:
    """Geometry built once before the solve; rows are packed into one device buffer."""
    ROWS = ("DXP", "DYP", "SPANX", "SPANY", "UXN", "UXF", "UYN", "UYF", "VXN", "VXF", "VYN", "VYF")

    def __init__(self, nx, ny, rx, ry):
        self.nx, self.ny, self.rx, self.ry = nx, ny, rx, ry
        self.uniform = rx == 1.0 and ry == 1.0
        wx, fx, cx, sx = stretched_axis(nx, rx)
        wy, fy, cy, sy = stretched_axis(ny, ry)
        self.xc, self.yc = cx, cy

        def shifted(face, n):  # node k sits at face[k-1]
            node = np.zeros(n + 2)
            node[1:n + 2] = face[0:n + 1]
            return node

        def between(coord, n):  # face k lies between coord[k] and coord[k+1]
            out = np.zeros(n + 2)
            out[0:n + 1] = coord[0:n + 1]
            return out

        rows = dict(DXP=wx, DYP=wy, SPANX=sx, SPANY=sy,
                    UXN=shifted(fx, nx), UXF=between(cx, nx), UYN=cy.copy(), UYF=between(fy, ny),
                    VXN=cx.copy(), VXF=between(fx, nx), VYN=shifted(fy, ny), VYF=between(cy, ny))
        self.length = max(nx, ny) + 2
        self.geometry = np.zeros(len(self.ROWS) * self.length)
        for k, name in enumerate(self.ROWS):
            self.geometry[k * self.length:k * self.length + rows[name].size] = rows[name]

    def constants(self):
        out = {f"G_{name}": k for k, name in enumerate(self.ROWS)}
        out["GL"] = self.length
        return out


# Anderson packing follows the CPU version: interior u, v and pressure relative to p(1,1).
def pack_state(fields, nx, ny, scale):
    u, v, p = fields
    return np.concatenate([
        (u[1:ny+1, 2:nx+1] / scale).ravel(),
        (v[2:ny+1, 1:nx+1] / scale).ravel(),
        ((p[1:ny+1, 1:nx+1] - p[1, 1]) / scale**2).ravel(),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=41)
    parser.add_argument("--ny", type=int, default=41)
    parser.add_argument("--rx", type=float, default=1.0, help="x stretching ratio from the walls toward the middle; 1 = uniform")
    parser.add_argument("--ry", type=float, default=1.0, help="y stretching ratio from the walls toward the middle; 1 = uniform")
    parser.add_argument("--re", type=float, default=5000, help="signed lid speed; rho=mu=L=1, so Reynolds number = abs(value)")
    parser.add_argument("--scheme", choices=["minmod", "quick", "cds"], default="minmod")
    parser.add_argument("--max-iterations", type=int, default=1_000_000)
    parser.add_argument("--momentum-sweeps", type=int, default=3)
    parser.add_argument("--pressure-sweeps", type=int, default=200)
    parser.add_argument("--alpha-u", type=float, default=0.5)
    parser.add_argument("--alpha-p", type=float, default=0.1)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument("--stage-tolerance", type=float, default=1e-4)
    parser.add_argument("--fixed-gamma", type=float, default=None, help="disable continuation, use this weight")
    parser.add_argument("--anderson-depth", type=int, default=0, help="0: off; 8 is the verified CPU setting")
    parser.add_argument("--anderson-interval", type=int, default=20, help="iterations between Anderson proposals")
    parser.add_argument("--backend", choices=["multi", "single"], default="multi")
    parser.add_argument("--blocks", type=int, default=0, help="0: select from line count and SM count")
    parser.add_argument("--line-lanes", type=int, choices=[4, 8, 16, 32], default=8)
    parser.add_argument("--threads", type=int, choices=[32, 64, 128, 256], default=None)
    parser.add_argument("--metrics-only", action="store_true", help="benchmark without downloading/writing full fields")
    parser.add_argument("--no-tecplot", action="store_true", help="save checkpoint/metrics but skip the Tecplot text export")
    parser.add_argument("--batch-size", type=int, default=5, help="iterations per device launch")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if (args.nx < 2 or args.ny < 2 or not math.isfinite(args.re)
            or args.max_iterations < 1 or args.momentum_sweeps < 1 or args.pressure_sweeps < 1
            or not 1 <= args.batch_size <= 100 or args.blocks < 0
            or not 0 < args.alpha_u <= 1 or not 0 < args.alpha_p <= 1
            or not math.isfinite(args.tolerance) or args.tolerance <= 0
            or not math.isfinite(args.stage_tolerance) or args.stage_tolerance <= 0
            or (args.fixed_gamma is not None and not 0 <= args.fixed_gamma <= 1)
            or args.anderson_depth < 0 or args.anderson_interval < 1):
        parser.error("invalid grid, coefficient, tolerance, iteration count, batch size or Anderson setting")
    try:
        mesh = Mesh(args.nx, args.ny, args.rx, args.ry)
    except ValueError as exc:
        parser.error(str(exc))
    output = args.output or Path(__file__).parent / "results" / (time.strftime("%Y%m%d_%H%M%S_") + args.scheme)
    output.mkdir(parents=True, exist_ok=False)
    cuda = Cuda()
    try:
        multi = args.backend == "multi"
        if multi and not cuda.cooperative.value:
            raise RuntimeError("This GPU/driver does not support cooperative launch; use --backend single")
        threads = args.threads or (32 if multi else 128)
        blocks = (args.blocks or min(cuda.sm_count.value, math.ceil(max(args.nx, args.ny)/args.line_lanes))) if multi else 1
        if not multi and args.blocks not in (0, 1):
            raise ValueError("single backend requires one block")
        batch_size = min(args.batch_size, 1) if max(args.nx, args.ny) >= 161 else args.batch_size
        constants = dict(NX=args.nx, NY=args.ny, LID=repr(args.re), QUICK=int(args.scheme == "quick"), CDS=int(args.scheme == "cds"),
                         ALPHA_U=args.alpha_u, ALPHA_P=args.alpha_p, MOMENTUM_SWEEPS=args.momentum_sweeps,
                         PRESSURE_SWEEPS=args.pressure_sweeps, MAX_ITERATIONS=args.max_iterations,
                         TOLERANCE=args.tolerance, STAGE_TOLERANCE=args.stage_tolerance,
                         CONTINUATION=int(args.fixed_gamma is None), FIXED_GAMMA=args.fixed_gamma or 0.0,
                         MULTI=int(multi), GRID_BLOCKS=blocks, BLOCK_THREADS=threads, LINE_LANES=args.line_lanes,
                         **mesh.constants())
        options = ["--std=c++17", f"--gpu-architecture=compute_{cuda.major.value}{cuda.minor.value}",
                   "--fmad=false", "--include-path="+str(cuda.toolkit / "include")] + [f"-D{k}={v}" for k, v in constants.items()]
        compile_start = time.perf_counter()
        source = Path(__file__).with_name("cuda_solver.cu").read_text(encoding="utf-8")
        cuda.compile(source, options)
        compile_seconds = time.perf_counter() - compile_start
        resident_limit = cuda.resident_blocks("iterate", threads)
        if multi and blocks > resident_limit:
            raise ValueError(f"{blocks} cooperative blocks exceed resident limit {resident_limit}")
        cells = (args.nx+2) * (args.ny+2)
        arena = cuda.malloc(42 * cells * 8)
        stats = cuda.malloc((NS + blocks) * 8)
        geom = cuda.malloc(mesh.geometry.size * 8)
        cuda.upload(geom, mesh.geometry)
        cuda.launch("initialize", arena, stats, blocks=blocks, threads=threads, cooperative=multi)
        cuda.bind(cuda.driver, "cuCtxSynchronize", [])()

        depth, interval = args.anderson_depth, args.anderson_interval
        aa = Anderson(depth) if depth > 0 else None
        scale = abs(args.re) if args.re != 0 else 1.0
        aa_begin = 0
        aa_window_open = False
        accepted = rejected = downloads = field_transfers = 0
        history = []
        next_report = 100
        print(f"GPU={cuda.name}; FP64; scheme={args.scheme}; grid={args.nx}x{args.ny}; rx={args.rx:g}, ry={args.ry:g}; "
              f"Re={abs(args.re):g}; lid={args.re:g}", flush=True)
        print("CUDA Toolkit NVRTC; device-resident SIMPLE; one thread per TDMA line; report interval=100", flush=True)
        print(f"backend={args.backend}; SMs={cuda.sm_count.value}; blocks={blocks}; threads/block={threads}; "
              f"line lanes/block={args.line_lanes if multi else threads}; anderson depth={depth} interval={interval}", flush=True)

        def read_fields():
            nonlocal field_transfers
            field_transfers += 1
            return cuda.download(arena, (3, args.ny+2, args.nx+2))

        def write_fields(fields):
            nonlocal field_transfers
            field_transfers += 1
            cuda.upload(arena, fields)
            cuda.launch("applyBoundary", arena, blocks=blocks, threads=threads, cooperative=multi)
            cuda.bind(cuda.driver, "cuCtxSynchronize", [])()

        def read_stats():
            nonlocal downloads
            downloads += 1
            return cuda.download(stats, (NS + blocks,))

        def emit(state):
            row = dict(iteration=int(state[I_ITER]), stage=int(state[I_STAGE])+1, gamma=float(state[I_RESIDUAL_GAMMA]),
                       next_gamma=float(state[I_GAMMA]), momentum=float(state[I_MOM]), continuity=float(state[I_CONT]),
                       pressure_sweeps=int(state[7]), pressure_relative=float(state[6]),
                       elapsed_seconds=time.perf_counter()-start)
            history.append(row)
            print(f"Iteration {row['iteration']}: momentum={row['momentum']:.16e}, continuity={row['continuity']:.16e}, "
                  f"pressure sweeps={row['pressure_sweeps']}, pressure relative={row['pressure_relative']:.6e}, "
                  f"gamma={row['gamma']:g}, elapsed={row['elapsed_seconds']:.3f}s", flush=True)

        start = time.perf_counter()
        state = read_stats()
        emitted_at = -1
        while True:
            it = int(state[I_ITER])
            if state[I_ERROR] or state[I_DONE] or it >= args.max_iterations:
                break
            if aa is not None and it == aa_begin and not aa_window_open:
                aa.start(pack_state(read_fields(), args.nx, args.ny, scale))
                aa_window_open = True
            targets = [next_report, args.max_iterations]
            if aa is not None:
                targets.append(aa_begin + interval)
            target = min(t for t in targets if t > it)
            step = min(target - it, batch_size)
            cuda.launch("iterate", arena, stats, geom, ct.c_int(step), blocks=blocks, threads=threads, cooperative=multi)
            state = read_stats()
            it = int(state[I_ITER])
            if aa is not None and state[I_STAGE_EVENT]:
                # Same as the CPU version: gamma changed, so drop history and restart the window here.
                aa.clear()
                aa_begin, aa_window_open = it, False
            elif aa is not None and it == aa_begin + interval and not (state[I_ERROR] or state[I_DONE]):
                current = read_fields()
                base = pack_state(current, args.nx, args.ny, scale)
                proposal = aa.propose(base)
                if proposal is not None:
                    # Unpack the proposal into a full field array (same as CPU unpack).
                    trial = [f.copy() for f in current]
                    n_u, n_v = args.ny * (args.nx - 1), (args.ny - 1) * args.nx
                    trial[0][1:args.ny+1, 2:args.nx+1] = proposal[:n_u].reshape(args.ny, args.nx - 1) * scale
                    trial[1][2:args.ny+1, 1:args.nx+1] = proposal[n_u:n_u+n_v].reshape(args.ny - 1, args.nx) * scale
                    trial[2][1:args.ny+1, 1:args.nx+1] = proposal[n_u+n_v:].reshape(args.ny, args.nx) * scale**2
                    write_fields(trial)
                    cuda.launch("evaluate", arena, stats, geom, blocks=blocks, threads=threads, cooperative=multi)
                    cuda.bind(cuda.driver, "cuCtxSynchronize", [])()
                    candidate = read_stats()
                    cand_mom, cand_cont = float(candidate[I_EVAL_MOM]), float(candidate[I_EVAL_CONT])
                    mom, cont = float(state[I_MOM]), float(state[I_CONT])
                    if (math.isfinite(cand_mom) and math.isfinite(cand_cont)
                            and cand_mom < mom * (1.0 - 1e-6)
                            and cand_cont <= max(1e-10, 100.0 * cont)):
                        accepted += 1
                        # Report the accepted residuals, as the CPU version does.
                        candidate[I_MOM], candidate[I_CONT] = cand_mom, cand_cont
                        cuda.upload(stats, candidate)
                        state = candidate
                    else:
                        rejected += 1
                        write_fields(current)  # restore the pre-proposal fields
                aa_begin, aa_window_open = it, False
            if it >= next_report or state[I_ERROR] or state[I_DONE] or it >= args.max_iterations:
                emit(state)
                emitted_at = it
                while next_report <= it:
                    next_report += 100

        if emitted_at != int(state[I_ITER]):
            emit(state)
        solve_seconds = time.perf_counter()-start
        fields = None if args.metrics_only else cuda.download(arena, (3, args.ny+2, args.nx+2))
        sm_ids = cuda.download(ct.c_uint64(stats.value + NS*8), (blocks,)).astype(int).tolist()
        converged = bool(state[I_DONE]) and not bool(state[I_ERROR])
        reason = "linear_solve_or_nonfinite_failure" if state[I_ERROR] else "target_met" if converged else "iteration_guard"
        metrics = dict(gpu=cuda.name, backend="CUDA Toolkit NVRTC + Driver API", precision="float64", fmad=False,
                       toolkit=str(cuda.toolkit), compute_capability=f"{cuda.major.value}.{cuda.minor.value}",
                       source_sha256=hashlib.sha256(source.encode()).hexdigest(), compile_options=options,
                       execution_backend=args.backend, cooperative_blocks=blocks if multi else 0,
                       blocks=blocks, threads=threads, hardware_sm_count=cuda.sm_count.value,
                       last_launch_sm_ids=sm_ids, last_launch_distinct_sms=len(set(sm_ids)),
                       cooperative_resident_limit=resident_limit, effective_batch_size=batch_size,
                       anderson=dict(depth=depth, interval=interval, accepted=accepted, rejected=rejected,
                                     host_field_transfers=field_transfers),
                       converged=converged, reason=reason,
                       iterations=int(state[I_ITER]), momentum=float(state[I_MOM]), continuity=float(state[I_CONT]),
                       gamma=float(state[I_GAMMA]), pressure_cycles=int(state[13]), momentum_lines=int(state[14]),
                       pressure_lines=int(state[15]), wall_seconds=solve_seconds, compile_seconds=compile_seconds,
                       resident_bytes=42*cells*8+(NS+blocks)*8+(blocks+1)*8*int(multi),
                       stats_download_bytes=downloads*NS*8,
                       final_download_bytes=0 if args.metrics_only else 3*cells*8,
                       diagnostics_download_bytes=blocks*8,
                       parameters={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                       history=history)

        # JSON stays standards-compliant even on numerical failure.
        def sanitize(value):
            if isinstance(value, float) and not math.isfinite(value): return None
            if isinstance(value, dict): return {k: sanitize(v) for k, v in value.items()}
            if isinstance(value, list): return [sanitize(v) for v in value]
            return value
        (output / "run_metrics.json").write_text(json.dumps(sanitize(metrics), indent=2, allow_nan=False), encoding="utf-8")
        if fields is not None and np.isfinite(fields).all():
            write_outputs(output, args, fields, history, mesh)
        print(f"{reason}: {solve_seconds:.3f}s; output={output.resolve()}", flush=True)
        return 0 if converged else 1
    finally:
        cuda.close()


if __name__ == "__main__":
    raise SystemExit(main())
