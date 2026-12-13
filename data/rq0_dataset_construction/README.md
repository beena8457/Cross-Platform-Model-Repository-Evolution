# rq0_dataset_construction: data

This directory contains the revised data files. Run the corresponding workflow
from the repository root with `python src/reproduce_revision.py --rq rq0`.
See the root README and `configs/revision_workflows.yaml` for inputs,
output locations and reproduction commands.
The file manifest lists each file and its checksum.

`community_descriptive_statistics_manuscript.csv` contains the reviewed descriptive
summary supplied for the manuscript activity table. It uses 74 GitHub repositories
for PRs and discussions, 77 for issues, and 142 HF repositories for each HF row.
The descriptive-table builder reads this summary; model-level paired tests retain
their separate input files and model-association unit.
