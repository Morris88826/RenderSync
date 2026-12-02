"""Train RenderSync. Every experiment is a set of configs (see configs/README.md):

    python train.py fit -c configs/data/sa2f.yaml -c configs/sa2f/la0.yaml --trainer.logger.name sa2f_la0
    python train.py fit -c configs/data/avsm.yaml -c configs/avsm/la0.yaml --trainer.logger.name avsm_la0
    python train.py test -c ... --ckpt_path <checkpoint>

Multi-GPU: --trainer.devices "0,1" (DDP; the batch size in the data config is per GPU).

configs/default.yaml (trainer, W&B logger, checkpointing) is always loaded first. Runs are written to
logs/<W&B project>/<run id>/ (checkpoints/ and the resolved config.yaml).
"""
import os
import sys

# Multi-GPU (DDP): our machines need NCCL's GPU peer-to-peer transfers disabled (as in the research repo's
# train_avsm.sh). Set before torch starts; DDP worker processes inherit it. Export NCCL_P2P_DISABLE=0 to override.
os.environ.setdefault("NCCL_P2P_DISABLE", "1")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]     # rendersync package, third_party/

from pytorch_lightning.cli import LightningCLI, SaveConfigCallback  # noqa: E402


class SaveConfigToRunDir(SaveConfigCallback):
    """Saves the resolved config next to the run's checkpoints instead of one shared logs/config.yaml."""

    def setup(self, trainer, pl_module, stage: str) -> None:
        if self.already_saved:
            return
        logger = trainer.logger
        run_dir = os.path.join(logger.save_dir, logger.name, str(logger.version)) if logger else trainer.default_root_dir
        if trainer.is_global_zero:
            os.makedirs(run_dir, exist_ok=True)
            self.parser.save(self.config, os.path.join(run_dir, "config.yaml"), skip_none=False, overwrite=True)
        self.already_saved = trainer.strategy.broadcast(True)


def main():
    default_config = os.path.join(ROOT, "configs", "default.yaml")
    LightningCLI(
        save_config_callback=SaveConfigToRunDir,
        parser_kwargs={cmd: {"default_config_files": [default_config]} for cmd in ("fit", "validate", "test")},
    )


if __name__ == "__main__":
    main()
