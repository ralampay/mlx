#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
requirements_file="${script_dir}/requirements.txt"

if [[ ! -f "${requirements_file}" ]]; then
    echo "Requirements file not found: ${requirements_file}" >&2
    exit 1
fi

update_requirements_text=$(
    python - "${requirements_file}" <<'PY'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

requirements = []
for raw_line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    requirement = raw_line.strip()
    if requirement and not requirement.startswith("#") and "git+" in requirement:
        requirements.append(requirement)

if not requirements:
    sys.exit("No Git dependencies found in the requirements file.")

# Include Numba in the solve so its NumPy/llvmlite requirements are respected.
try:
    requirements.append(f"numba=={version('numba')}")
except PackageNotFoundError:
    pass

print("\n".join(requirements))
PY
)
mapfile -t update_requirements <<< "$update_requirements_text"

for requirement in "${update_requirements[@]}"; do
    echo "Updating ${requirement}"
done

python -m pip install --upgrade --force-reinstall "${update_requirements[@]}"
python -m pip check
