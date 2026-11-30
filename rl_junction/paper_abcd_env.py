"""Inject a frozen paper BC policy without editing contracted runtime sources."""
from pathlib import Path
from diagnostic_sac_env import DiagnosticSACEnv
from paper_abcd_models import PaperBCPolicy
from phase_junction_bc import digest


class PaperEnv(DiagnosticSACEnv):
    def __init__(self,anchor_bc,paper_bc,output,seed=0,cases=None):
        self.paper_bc_path=Path(paper_bc)
        self.paper_bc_hash=digest(paper_bc)
        policy=PaperBCPolicy(paper_bc)
        super().__init__(anchor_bc,output,seed,cases=cases,critic_mode='fresh')
        self.bc=policy

    def close(self):
        try:super().close()
        finally:
            if digest(self.paper_bc_path)!=self.paper_bc_hash:
                raise RuntimeError('Paper BC changed during rollout')
