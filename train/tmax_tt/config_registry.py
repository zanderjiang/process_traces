"""SFT of ibm-granite/granite-4.1-3b-base on the TMax v1.1 agent traces (process_traces plan configs/tmax_v1.1.toml), on the
team's trainer: torchtitan's native Granite model (trainstation PR 36) driven by PR 42's scripts/granite_sft_tt
(run.sh, tt_train.py, export_native.py). Pinned checkout: trainstation-project/torchtitan @ cddbec48 (PR 42).

    bash scripts/granite_sft_tt/run.sh <RUN> tmax_tt:granite_3b_tmax_sft      (this package next to granite_tt)

``granite_3b_tmax_sft``
    One trajectory per document, every assistant turn trained (loss_mask from process_traces sft build), documents up to
    131,072 tokens packed into rows of 131,072 tokens with PR 36's cost-balanced packing (positions restart at every
    document, so neither attention nor a label crosses documents), made resumable in tmax_tt/data.py. One row per
    GPU per step: 1,048,576 tokens per step on 8 GPUs. Loss: summed cross-entropy over the step's supervised tokens /
    their global count (token mean).
    Hyperparameters of PR 42's three-domain run: AdamW lr 1e-5, betas 0.9/0.95, weight decay 0.01, 60 warmup steps,
    cosine to 0.1x. Held-out loss on SFT_TMAX_DIR/heldout every SFT_VAL_FREQ steps.

Environment (config functions take no CLI arguments):
  SFT_ASSETS          HF folder of the starting checkpoint: PR 37 make_model_dir.sh output (granite-4.1-3b-base weights,
                      tokenizer with <|im_start|>/<|im_end|>, Granite 4.2 chat template)
  SFT_TMAX_DIR        process_traces sft build output: train/*.parquet, heldout/*.parquet, stats.json
  SFT_NUM_GPUS (8)    data-parallel ranks (one row each per step)
  SFT_EPOCHS (3)      sets SFT_STEPS when it is not given: epochs x steps per epoch (from stats.json and SFT_PACK_FILL)
  SFT_PACK_FILL (0.998)  share of a row the packing fills (measured on r13 by simulating the packer: 99.8%)
  SFT_STEPS           total optimizer steps (sets the LR schedule length); stop early with SFT_STOP_AT_STEP (tt_train.py)
  SFT_LR (1e-5), SFT_WARMUP (60), SFT_SEED (42)
  SFT_CKPT_INTERVAL   checkpoint interval in steps (default: half an epoch); SFT_KEEP_CKPTS (0 = keep all)
  SFT_VAL_FREQ        held-out loss every N steps (default: a quarter epoch); SFT_VAL_STEPS (default: the held-out
                      tokens / tokens per step, rounded down: 5 for r13, about 90% of the set, the same rows every time)
  SFT_FAST (1)        torch.compile, FSDP parameters kept unsharded between forward and backward (PR 36);
                      run with FAST=1 in run.sh (HipKittens attention) for the fast path, FAST=0 SFT_FAST=0 for stock
  SFT_NO_AC_LAYERS (20)  leading blocks without activation recompute (PR 36 granite_3b_sft_bal: 20 of 40 at 128K)
"""

import json
import math
import os

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import FirstFitPackingConfig, GrainDataLoader
from torchtitan.components.data.pretokenized import pretokenized_sft_dataset
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optimizer import default_adamw, LRSchedulersContainer
from torchtitan.components.validate import Validator
from torchtitan.config import TrainingConfig
from torchtitan.distributed.activation_checkpoint import RegionAC
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.granite import model_registry
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer

from tmax_tt.data import ResumableBalancedPackedSFTDataLoader

SEQ_LEN = 131072


def _env(name: str, default):
    return type(default)(os.environ.get(name, default))


def _assets() -> str:
    path = os.environ.get("SFT_ASSETS", "")
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(f"SFT_ASSETS={path!r} is not an HF model folder")
    return path


def _data() -> tuple[str, dict]:
    d = os.environ.get("SFT_TMAX_DIR", "")
    for sub in ("train", "heldout"):
        if not os.path.isdir(os.path.join(d, sub)):
            raise FileNotFoundError(f"SFT_TMAX_DIR={d!r} has no {sub}/ (process_traces sft build output)")
    with open(os.path.join(d, "stats.json")) as f:
        return d, json.load(f)


def granite_3b_tmax_sft() -> Trainer.Config:
    data_dir, stats = _data()
    ngpu = _env("SFT_NUM_GPUS", 8)
    per_step = SEQ_LEN * ngpu
    # a document of n tokens gives n - 1 input positions
    train_positions = stats["train_total"]["tokens"] - stats["train_total"]["rows"]
    held_positions = stats["heldout"]["tokens"] - stats["heldout"]["rows"]
    steps_per_epoch = math.ceil(train_positions / (per_step * _env("SFT_PACK_FILL", 0.998)))
    steps = _env("SFT_STEPS", _env("SFT_EPOCHS", 3) * steps_per_epoch)
    model_spec = model_registry("3b", seq_len=SEQ_LEN)
    heldout = GrainDataLoader.Config(
        dataset=FirstFitPackingConfig(dataset=pretokenized_sft_dataset(data_dir, split="heldout")),
        shuffle=False,
        repeat=True,
    )
    config = Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model_spec)),
        ),
        hf_assets_path=_assets(),
        model_spec=model_spec,
        optimizer=default_adamw(lr=_env("SFT_LR", 1e-5), weight_decay=0.01),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=_env("SFT_WARMUP", 60), decay_type="cosine", min_lr_factor=0.1
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=SEQ_LEN,
            num_tokens_per_train_step=per_step,
            max_context_length=SEQ_LEN,
            max_norm=1.0,
            steps=steps,
            # Varlen document metadata is dynamic (no max_num_documents).
            disable_cuda_graphs=True,
        ),
        dataloader=ResumableBalancedPackedSFTDataLoader.Config(dataset_path=data_dir, seed=_env("SFT_SEED", 42)),
        validator=Validator.Config(
            enable=True,
            freq=_env("SFT_VAL_FREQ", max(1, steps_per_epoch // 4)),
            # torchtitan refuses repeat=False under data parallelism, hence a fixed step count over a repeating,
            # unshuffled loader. floor(): rows hold at most per_step tokens, so no held-out row is seen twice.
            steps=_env("SFT_VAL_STEPS", max(1, held_positions // per_step)),
            dataloader=heldout,
        ),
        metrics=MetricsProcessor.Config(log_freq=1),
        checkpoint=CheckpointManager.Config(
            enable=True,
            initial_load_in_hf=True,
            initial_load_model_only=True,
            interval=_env("SFT_CKPT_INTERVAL", max(1, steps_per_epoch // 2)),
            keep_latest_k=_env("SFT_KEEP_CKPTS", 0),
            last_save_model_only=False,
        ),
        activation_checkpoint=RegionAC.Config(
            save_regions=["attention.inner_attention"],
            num_layers_no_ac=_env("SFT_NO_AC_LAYERS", 20),
        ),
    )
    if _env("SFT_FAST", 1):
        config.compile.enable = True
        config.parallelism.fsdp_reshard_after_forward = "never"
    return config
