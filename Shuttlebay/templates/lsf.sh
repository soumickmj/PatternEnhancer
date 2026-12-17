#!/bin/bash
#BSUB -J {jobname}
#BSUB -n {slots}
#BSUB -R "span[ptile={cpus}]"
#BSUB -R "rusage[mem={mem_mb}]"
#BSUB -W {time}
#BSUB -o {logs}/{name}-{jobid}.out
{extra}
set -euo pipefail
{body}
