"""Package logs, sources, profiler exports and generated code, excluding binaries."""
import argparse
from pathlib import Path
import tarfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("directory",type=Path)
p.add_argument("archive",type=Path)
args=p.parse_args()
with tarfile.open(args.archive,"w:gz") as tar:
    for path in args.directory.rglob("*"):
        # MindStudio's visualization file is profiling data, not a kernel binary.
        visualization_data = path.name == "visualize_data.bin"
        if not path.is_file() or path.suffix in (".tmp",".so",".o",".cubin") or (path.suffix == ".bin" and not visualization_data):
            continue
        relative=path.relative_to(args.directory)
        if "cache" in relative.parts:
            if path.suffix not in (".py",".json",".ttir") or path.stat().st_size > 2**20:
                continue
        in_profiler_dump = any(part.startswith(("PROF_","OPPROF_")) for part in relative.parts[:-1])
        if in_profiler_dump and path.suffix not in (".json",".csv",".txt",".png",".pdf") and not visualization_data:
            continue
        tar.add(path,arcname=Path(args.directory.name)/relative)
print(args.archive)
