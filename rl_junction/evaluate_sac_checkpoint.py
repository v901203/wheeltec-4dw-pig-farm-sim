#!/usr/bin/env python3
"""Eight fixed cases, frozen deterministic SAC; no replay writes or updates."""
import argparse
from pathlib import Path
from evaluate_residual_validation import validation_cases
from train_residual_sac import validate_sac_checkpoint
from run_sac_smoke import evaluate

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    meta=validate_sac_checkpoint(a.checkpoint,a.bc)
    evaluate(a.bc,a.checkpoint,a.output,'sac',meta['steps'],'stabilized',plan=validation_cases())
