import hydra
from omegaconf import OmegaConf, DictConfig
from cs336_basics.training import Training
import modal

image = (modal.Image.debian_slim(python_version="3.12")
         .uv_sync(uv_project_dir='.', frozen=True)
         .add_local_python_source('cs336_basics', copy=False))

app = modal.App("cs336-1", image=image)


@app.function(gpu="B200",
              timeout=2700,
              max_containers=1,
              volumes={'/cs336-1': modal.Volume.from_name("cs336-1-vol", create_if_missing=False)},
              secrets=[modal.Secret.from_name("wandb-secret")],
              env={
                  # 'WANDB_MODE': 'offline',
                  'WANDB_DIR': '/cs336-1/runs/wandb'
              })
def train(cfg_dict: dict, version: str):
    assert version == 'ephemeral' or version == 'v2.1'
    Training(OmegaConf.create(cfg_dict)).train()


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    cfg_dict = OmegaConf.to_container(cfg)

    if cfg.remote:
        with app.run(detach=True):
            train.spawn(cfg_dict, 'ephemeral')
        # modal.Function.from_name('cs336-1', 'train').spawn(cfg_dict, 'v2.1')
    else:
        train.local(cfg_dict, 'v2.1')


if __name__ == "__main__":
    main()
