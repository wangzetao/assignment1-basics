import torch
from typing import Optional, BinaryIO, IO, Any
import numpy as np
import numpy.typing as npt
import os
from cs336_basics import layers, optim
import time
import wandb
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo


def get_batch(
        dataset: npt.NDArray, batch_size: int, context_length: int, device: torch.device,
        rng: np.random.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    if rng is None:
        rng = np.random.default_rng()
    idx = rng.integers(0, dataset.shape[0] - context_length, batch_size)
    idx = idx[:, None] + np.arange(context_length)
    return torch.from_numpy(dataset[idx]).to(device, dtype=torch.int), torch.from_numpy(dataset[idx + 1]).to(device,
                                                                                                             dtype=torch.int)


def save_checkpoint(
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        iteration: int,
        out: str | os.PathLike | BinaryIO | IO[bytes],
):
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'iteration': iteration}, out)


def save_checkpoint_safe(
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        iteration: int,
        out: str,
):
    save_checkpoint(model, optimizer, iteration, out + 'tmp')
    os.replace(out + 'tmp', out)


def load_checkpoint(
        src: str | os.PathLike | BinaryIO | IO[bytes],
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
) -> int:
    data = torch.load(src, map_location="cpu")
    model.load_state_dict(data['model'])
    if optimizer is not None:
        optimizer.load_state_dict(data['optimizer'])
    return data['iteration']


class Training:
    def __init__(self, cfg: DictConfig):
        self.start = time.perf_counter()
        timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("-%Y%m%d-%H%M%S")
        self.output_dir = cfg.dir + cfg.output + (timestamp if cfg.output_timestamp else '') + '/'
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, self.output_dir + "config.yaml")
        # print(OmegaConf.to_yaml(cfg))
        cfg_dict = OmegaConf.to_container(
            cfg, resolve=True, throw_on_missing=True
        )
        # Optional: avoid logging W&B metadata (like entity/project) as part of the run config
        cfg_dict.pop("wandb", None)
        self.run = wandb.init(
            # Set the wandb entity where your project will be logged (generally your team name).
            entity=cfg.wandb.entity,
            # Set the wandb project where this run will be logged.
            project=cfg.wandb.project,
            # Track hyperparameters and run metadata.
            config=cfg_dict,
            reinit="finish_previous",
        )
        self.cfg = cfg
        torch.set_float32_matmul_precision(cfg.f32mm_precision)
        torch.manual_seed(cfg.seed)
        self.train_data = np.load(cfg.dir + cfg.data.train, 'r')
        self.valid_data = np.load(cfg.dir + cfg.data.valid, 'r')
        self.device = torch.device(
            cfg.device if cfg.device is not None
            else "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        self.train_rng = np.random.default_rng(seed=cfg.seed ** 2)
        self.valid_rng = np.random.default_rng(seed=cfg.seed ** 3)
        self.model = layers.TransformerLM(**cfg.model, device=self.device)
        self.model_compiled = torch.compile(self.model, backend='aot_eager') if cfg.compile else self.model
        self.opt = optim.AdamW(self.model.parameters(), 0, **cfg.optimizer)
        self.it = 0
        self.best_valid_loss = np.inf
        if cfg.resume is not None:
            self.load(cfg.resume)

    def load(self, name: str):
        print(f'loading from {name}')
        self.it = load_checkpoint(f"{self.output_dir}{name}.pt", self.model, self.opt)
        self.model_compiled = torch.compile(self.model) if self.cfg.compile else self.model

    def save(self, name: str):
        save_checkpoint_safe(self.model, self.opt, self.it, f"{self.output_dir}{name}.pt")

    def get_lr(self):
        warmup = OmegaConf.select(self.cfg, "lr.warmup_iters",
                                  default=round(self.cfg.lr.warmup_ratio * self.cfg.schedule.iter))
        cosine = OmegaConf.select(self.cfg, "lr.cosine_iters",
                                  default=round(self.cfg.lr.cosine_ratio * self.cfg.schedule.iter))
        return optim.get_lr_cosine_schedule(self.it, self.cfg.lr.max_lr, self.cfg.lr.max_lr * self.cfg.lr.min_lr_ratio,
                                            warmup, cosine)

    def train_step(self):
        self.model.train()
        self.opt.set_lr(self.get_lr())
        self.opt.zero_grad()
        x, y_targets = get_batch(self.train_data, self.cfg.schedule.batch_size,
                                 self.cfg.model.context_length, self.device, self.train_rng)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                            enabled=OmegaConf.select(self.cfg, 'autocast', default=False)):
            logits = self.model_compiled(x)
            assert torch.all(torch.isfinite(logits)).item()
            loss = optim.cross_entropy(logits, y_targets)
            assert torch.all(torch.isfinite(loss)).item()
            loss.backward()
        norm = optim.gradient_clipping(self.model.parameters(), self.cfg.grad_max_l2_norm)
        self.opt.step()
        self.it += 1
        return loss, norm

    def valid(self, update=False):
        self.model.eval()
        with torch.no_grad():
            loss = 0
            batches = self.cfg.schedule.valid_batches
            for _ in range(batches):
                x, y_targets = get_batch(self.valid_data, self.cfg.schedule.batch_size,
                                         self.cfg.model.context_length, self.device, self.valid_rng)
                logits = self.model_compiled(x)
                loss += optim.cross_entropy(logits, y_targets).item()
            loss /= batches
        if self.it >= 0.8 * self.cfg.schedule.iter and loss < self.best_valid_loss:
            self.best_valid_loss = loss
            if update:
                self.save("best")
        return loss

    def get_tokens_seen(self):
        return self.it * self.cfg.schedule.batch_size * self.cfg.model.context_length

    def train(self):
        self.model.train()
        train_loss = 0
        avg_norm = 0
        cnt = 0
        self.run.log({'valid/loss': self.valid(False), 'tokens_seen': self.get_tokens_seen()}, step=self.it)
        timeout = OmegaConf.select(self.cfg, "schedule.timeout", default=float("inf"))
        if timeout <= 0:
            timeout = float("inf")
        iters = float("inf") if timeout != float("inf") else OmegaConf.select(self.cfg, "schedule.iter",
                                                                              default=float("inf"))
        while self.it < iters:
            # print(self.it)
            loss, norm = self.train_step()
            train_loss += loss
            avg_norm += norm
            cnt += 1
            tle = time.perf_counter() - self.start > timeout
            if self.it % self.cfg.schedule.log_interval == 0 or tle:
                avg_train_loss = (train_loss / cnt).item()
                self.run.log({'train/loss': avg_train_loss,
                              'train/norm': avg_norm / cnt,
                              'train/lr': self.get_lr(),
                              'tokens_seen': self.get_tokens_seen()}, step=self.it)
                if np.isnan(avg_train_loss):
                    print('ERROR: train_loss is NaN')
                    break
                train_loss = 0
                avg_norm = 0
                cnt = 0
            if self.it % self.cfg.schedule.valid_interval == 0 or tle:
                self.run.log({'valid/loss': self.valid(True)}, step=self.it)
            if self.it % self.cfg.schedule.save_interval == 0:
                self.save('latest')
            if self.it % self.cfg.schedule.milestone_interval == 0:
                self.save(f'{self.it:06d}')
            if tle:
                break
        # res = self.valid(batches=4*self.config['training']['valid_batches'])
        # self.logger.log({'score': res})
        self.run.finish()
        # return res
