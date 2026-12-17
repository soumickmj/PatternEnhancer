#!/bin/bash
#PBS -N {name}
#PBS -l select={nodes}:ncpus={cpus}:mem={mem_mb}mb{select_extra}
#PBS -l walltime={time}
#PBS -o {logs}/{name}.out
#PBS -j oe
#PBS -v PATH,VIRTUAL_ENV,HF_HOME,HF_HUB_OFFLINE,PATTERNENHANCER_WEIGHTS,PATTERNENHANCER_WEIGHTS_PATH,PATTERNENHANCER_CACHE
{extra}
set -euo pipefail
cd "$PBS_O_WORKDIR"
{body}
