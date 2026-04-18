"""Training script for NanoLLM."""
import os
import sys
import pickle
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nano_llm.config import ModelConfig, TrainConfig
from nano_llm.model import NanoLLM
from nano_llm.optimizer import AdamW, clip_grad_norm
from nano_llm.data_loader import DataLoader

np.random.seed(0)  # legacy seed for reproducibility
rng = np.random.default_rng(42)


def get_lr(step: int, cfg: TrainConfig) -> float:
    """Linear warmup then cosine decay to 10% of peak lr."""
    if step < cfg.warmup_iters:
        return cfg.lr * step / cfg.warmup_iters
    progress = (step - cfg.warmup_iters) / (cfg.total_iters - cfg.warmup_iters)
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return cfg.lr * (0.1 + 0.9 * cosine)


@np.errstate(over="ignore", invalid="ignore")
def estimate_loss(model, loaders: dict, eval_iters: int) -> dict:
    losses = {}
    for split, loader in loaders.items():
        split_losses = []
        for _ in range(eval_iters):
            x, y = loader.next_batch()
            _, loss = model.forward(x, y)
            split_losses.append(loss)
        losses[split] = float(np.mean(split_losses))
    return losses


def main():
    mcfg = ModelConfig()
    tcfg = TrainConfig()

    os.makedirs(tcfg.checkpoint_dir, exist_ok=True)

    # data
    train_loader = DataLoader(
        os.path.join(tcfg.data_dir, "train.npy"),
        tcfg.batch_size, tcfg.context_len, rng,
    )
    val_loader = DataLoader(
        os.path.join(tcfg.data_dir, "val.npy"),
        tcfg.batch_size, tcfg.context_len, rng,
    )

    model = NanoLLM(mcfg, rng)
    opt   = AdamW(
        model.parameters(),
        lr=tcfg.lr,
        beta1=tcfg.beta1,
        beta2=tcfg.beta2,
        weight_decay=tcfg.weight_decay,
    )
    print(f"Parameters: {model.num_params():,}")

    best_val = float("inf")
    pbar = tqdm(range(1, tcfg.total_iters + 1), desc="train")
    for step in pbar:
        lr = get_lr(step, tcfg)

        x, y = train_loader.next_batch()
        model.zero_grad()
        _, loss = model.forward(x, y)
        model.backward()
        grads = model.gradients()
        gnorm = clip_grad_norm(grads, tcfg.grad_clip)
        opt.step(grads, lr_override=lr)

        if step % tcfg.eval_interval == 0 or step == tcfg.total_iters:
            ev = estimate_loss(model, {"train": train_loader, "val": val_loader}, tcfg.eval_iters)
            pbar.write(
                f"step {step:5d} | train {ev['train']:.4f} | val {ev['val']:.4f} "
                f"| lr {lr:.2e} | gnorm {gnorm:.3f}"
            )
            if ev["val"] < best_val:
                best_val = ev["val"]
                ckpt = {
                    "step": step,
                    "params": {k: v.copy() for k, v in model.parameters().items()},
                    "val_loss": best_val,
                }
                with open(os.path.join(tcfg.checkpoint_dir, "best.pkl"), "wb") as f:
                    pickle.dump(ckpt, f)

    print(f"Done. Best val loss: {best_val:.4f}")


if __name__ == "__main__":
    main()
