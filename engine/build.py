"""Build a C32 engine for a specific CUDA architecture or for local devices."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
WINDOWS = os.name == "nt"


def compiler_env():
    if WINDOWS and not shutil.which("cl"):
        vc = Path(os.environ["ProgramFiles(x86)"]) / (
            "Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat")
        if not vc.exists():
            raise SystemExit("Run in an x64 Native Tools Command Prompt for Visual Studio.")
        output = subprocess.check_output(f'call "{vc}" >nul && set', shell=True, text=True)
        for line in output.splitlines():
            key, _, value = line.partition("=")
            if key:
                os.environ[key] = value
    if not shutil.which("nvcc"):
        raise SystemExit("Put the bin directory of your CUDA toolkit on PATH.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["single", "dual"], default="single")
    parser.add_argument("--arch", default="native", help="native, portable (CUDA 13), 70, 86, 89, 120, etc.")
    parser.add_argument("--avx2", action="store_true", help="AVX2 dual CPU tail on Linux")
    parser.add_argument("--batch", choices=range(1, 6), type=int,
                        help="dual cooperative grid width, default 5, reduce if residency fails")
    args = parser.parse_args()
    if args.arch not in ("native", "portable") and (not re.fullmatch(r"[0-9]{2,3}", args.arch) or int(args.arch) < 70):
        parser.error("use native or a compute capability such as 89 (minimum 70)")
    single = args.backend == "single"
    if args.avx2 and (single or WINDOWS):
        parser.error("--avx2 requires dual on Linux")
    if args.batch and single:
        parser.error("--batch requires dual")
    compiler_env()
    src = ROOT / "host" / args.backend
    out = ROOT / "bin"
    out.mkdir(exist_ok=True)
    arch = "sm_" + args.arch if args.arch.isdigit() else args.arch
    targets = ["-arch=" + arch]
    if arch == "portable":
        targets = [f"-gencode=arch=compute_{cc},code=sm_{cc}"
                   for cc in ("75", "80", "86", "89", "90", "120")]
        targets.append("-gencode=arch=compute_120,code=compute_120")
    defines = (src / "defines.txt").read_text().split()
    if args.batch:
        defines[defines.index("-DBATCH57=5")] = f"-DBATCH57={args.batch}"
    tail = src / ("tail116.cpp" if single else "tail171.cpp")
    cuda = ROOT / "cuda" / ("shared182.cu" if single else "paired.cu")
    suffix = ".exe" if WINDOWS else ""
    gpu_bin = args.backend + suffix
    cpu_bin = args.backend + "-tail" + suffix
    with tempfile.TemporaryDirectory(dir=out) as temp:
        def run(*command):
            subprocess.run(command, check=True, cwd=temp)

        extra = []
        if WINDOWS:
            flags = ["cl", "/nologo", "/EHs", "/O2", "/MD", "/std:c++17"]
            if single:
                run(*flags, "/c", src / "slots.cpp")
                extra.append("slots.obj")
            run(*flags, tail, *extra, "/Fe:" + cpu_bin)
            host = "-Xcompiler=/MD,/Zc:preprocessor" if not single else "-Xcompiler=/MD"
        else:
            flags = ["g++", "-O3", "-std=c++17", "-pthread"]
            if args.avx2:
                flags.append("-mavx2")
            if single:
                run(*flags, "-c", src / "slots.cpp")
                extra.append("slots.o")
            run(*flags, tail, *extra, "-o", cpu_bin)
            host = "-Xcompiler=-pthread"
        run("nvcc", host, "-std=c++17", "-O3", *targets,
            *defines, cuda, *extra, "-o", gpu_bin)
        for name in (cpu_bin, gpu_bin):
            (Path(temp) / name).replace(out / name)
    print(f"Built {args.backend} ({arch}) in {out}")


if __name__ == "__main__":
    main()
