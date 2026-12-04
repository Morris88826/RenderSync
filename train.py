"""Train RenderSync. Every experiment is a set of configs (see configs/README.md):

    python train.py fit -c configs/data/sa2f.yaml -c configs/sa2f/la0.yaml --trainer.logger.name sa2f_la0
    python train.py fit -c configs/data/avsm.yaml -c configs/avsm/la0.yaml --trainer.logger.name avsm_la0
    python train.py test -c ... --ckpt_path <checkpoint>

Multi-GPU: --trainer.devices "0,1" (DDP; the batch size in the data config is per GPU).

configs/default.yaml (trainer, W&B logger, checkpointing) is always loaded first. Runs are written to
logs/<W&B project>/<run name>-<id>/ (checkpoints/ and the resolved config.yaml), e.g. logs/RenderSync/avsm_la200-k3x9q2ab.
The run name is --trainer.logger.name if given, else built from the configs (avsm/la200.yaml + ablation/no_sync.yaml
-> avsm_la200-no_sync). The folder name is also the W&B run id. To resume a run, pass its folder name as
--trainer.logger.version (with --ckpt_path).
"""
import os
import secrets
import string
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


def run_name_from_configs(paths) -> str:
    """configs/avsm/la200.yaml + configs/ablation/no_sync.yaml -> avsm_la200-no_sync (data/ and default skipped)."""
    parts = []
    for path in paths or []:
        path = os.path.normpath(str(path))
        group, stem = os.path.basename(os.path.dirname(path)), os.path.splitext(os.path.basename(path))[0]
        if group == "data" or stem == "default":
            continue
        parts.append(stem if group == "ablation" else f"{group}_{stem}")
    return "-".join(parts) or "run"


class CLI(LightningCLI):
    def before_instantiate_classes(self) -> None:
        """Run folder / W&B run id = <run name>-<random id> instead of W&B's bare random id."""
        cfg = self.config.get(self.config.subcommand) if self.config.get("subcommand") else self.config
        logger = cfg.trainer.get("logger") if cfg else None
        if not logger or not hasattr(logger, "init_args") or "Wandb" not in str(logger.class_path):
            return
        args = logger.init_args
        if args.get("version") or args.get("id"):          # resuming / explicit id: keep it
            return
        name = args.get("name") or run_name_from_configs(cfg.get("config"))
        args.name = name
        # DDP re-launches this script once per GPU: every rank must pick the same id, so rank 0 passes it on
        rid = os.environ.get("RENDERSYNC_RUN_ID")
        if rid is None:
            rid = "".join(secrets.choice(string.ascii_lowercase + string.digits) for _ in range(8))
            os.environ["RENDERSYNC_RUN_ID"] = rid
        args.version = f"{name}-{rid}"


def main():
    default_config = os.path.join(ROOT, "configs", "default.yaml")
    CLI(
        save_config_callback=SaveConfigToRunDir,
        parser_kwargs={cmd: {"default_config_files": [default_config]} for cmd in ("fit", "validate", "test")},
    )


if __name__ == "__main__":
    main()
