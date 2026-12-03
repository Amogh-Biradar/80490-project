#!/bin/sh
# Run the core experiment, optional extension, and both independent audits.
set -eu
project_dir=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
output_dir=${1:-"$project_dir/runs/reproduction"}
simulator=${2:-pybullet}
if [ "$#" -ge 2 ]; then
    shift 2
else
    shift "$#"
fi

python "$project_dir/scripts/run_experiment.py" --simulator "$simulator" --output "$output_dir" "$@"
python "$project_dir/scripts/audit_experiment.py" --output "$output_dir"
python "$project_dir/scripts/run_planning.py" --output "$output_dir"
python "$project_dir/scripts/audit_planning.py" --output "$output_dir"
