"""Export compact tile-scan evidence without native binaries or raw trace dumps."""
import argparse
from pathlib import Path
import tarfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory', type=Path)
parser.add_argument('archive', type=Path)
args = parser.parse_args()
count = 0
with tarfile.open(args.archive, 'w:gz') as archive:
    for path in sorted(args.directory.rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(args.directory)
        keep = (len(relative.parts) == 1 and path.suffix in ('.json', '.jsonl', '.log', '.csv'))
        keep |= relative.parts[0] == 'cache' and path.suffix in ('.py', '.json', '.ttir')
        keep |= path.name in ('kernel_details.csv', 'operator_details.csv') and path.parent.name == 'ASCEND_PROFILER_OUTPUT'
        if keep:
            archive.add(path, arcname=Path(args.directory.name) / relative)
            count += 1
print(args.archive, count, 'files')
