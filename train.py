"""Training entry point.

    python train.py fit -c configs/data/sa2f.yaml -c configs/sa2f/la0.yaml
    python train.py fit -c configs/data/avsm.yaml -c configs/avsm/la0.yaml
    python train.py test -c ... --ckpt_path <checkpoint>

configs/default.yaml is always loaded first. Runs are saved to logs/<W&B project>/<run name>-<id>/.
Use --trainer.devices "0,1" for multi-GPU (batch size is per GPU). To resume, pass the run's folder name as
--trainer.logger.version together with --ckpt_path.
"""
import os
import secrets
import string
import sys

# NCCL P2P does not work on our machines; export NCCL_P2P_DISABLE=0 to enable it
os.environ.setdefault("NCCL_P2P_DISABLE", "1")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from pytorch_lightning.cli import LightningCLI, SaveConfigCallback  # noqa: E402


class SaveConfigToRunDir(SaveConfigCallback):
    """Save the resolved config in the run folder."""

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
    """Run name from the config files, e.g. avsm/la200.yaml + ablation/no_sync.yaml -> avsm_la200-no_sync."""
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
        """Use <run name>-<random id> as run folder and W&B id."""
        cfg = self.config.get(self.config.subcommand) if self.config.get("subcommand") else self.config
        logger = cfg.trainer.get("logger") if cfg else None
        if not logger or not hasattr(logger, "init_args") or "Wandb" not in str(logger.class_path):
            return
        args = logger.init_args
        if args.get("version") or args.get("id"):          # resuming
            return
        name = args.get("name") or run_name_from_configs(cfg.get("config"))
        args.name = name
        # DDP starts one process per GPU, all ranks need the same id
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
