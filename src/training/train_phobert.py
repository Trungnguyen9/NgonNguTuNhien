"""Script fine-tuning và đánh giá mô hình 3: PhoBERT (vinai/phobert-base-v2)."""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.optim import AdamW
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from config import PHOBERT_MODEL_DIR, PHOBERT_RESULTS_DIR, get_config
from src.data.preprocessing import load_processed_splits, run_preprocessing_pipeline
from src.evaluation.evaluate import compute_classification_metrics, save_evaluation_artifacts
from src.models.phobert import PhobertParaphraseModel, resolve_device
from src.utils.logger import get_default_log_file, get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__, log_file=get_default_log_file("train_phobert"))


def _plot_training_history(history: List[Dict[str, Any]], output_path: Path) -> None:
    """Vẽ biểu đồ train loss, val loss và val F1 theo từng epoch."""
    df = pd.DataFrame(history)
    if df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(df["epoch"], df["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(df["epoch"], df["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title("PhoBERT Loss theo Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(df["epoch"], df["val_f1"], marker="o", color="green", label="Val F1-score")
    axes[1].plot(df["epoch"], df["val_accuracy"], marker="^", color="blue", linestyle="--", label="Val Accuracy")
    axes[1].set_title("PhoBERT Validation Metrics theo Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def _evaluate_loader(model: Any, loader: Any, device: torch.device, use_amp: bool) -> Dict[str, Any]:
    """Đánh giá loss và trả về nhãn dự đoán + xác suất lớp 1 trên DataLoader."""
    model.eval()
    total_loss = 0.0
    total_steps = 0
    all_labels: List[int] = []
    all_preds: List[int] = []
    all_probs_p1: List[float] = []

    for batch in loader:
        labels = batch["labels"].numpy().tolist()
        batch_dev = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(**batch_dev)
            loss = outputs.loss
            logits = outputs.logits

        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1).tolist()

        total_loss += float(loss.item())
        total_steps += 1
        all_labels.extend(labels)
        all_preds.extend(preds)
        all_probs_p1.extend(probs[:, 1].tolist())

    avg_loss = total_loss / max(total_steps, 1)
    return {
        "loss": avg_loss,
        "y_true": all_labels,
        "y_pred": all_preds,
        "probs_p1": all_probs_p1,
    }


def train_and_evaluate_phobert(
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    max_length_override: int | None = None,
) -> Dict[str, Any]:
    """Fine-tune PhoBERT trên train, theo dõi validation với early stopping, đánh giá cuối cùng trên test."""
    cfg = get_config()
    set_seed(cfg.random_seed)
    mcfg = cfg.model.get("phobert", {})
    pcfg = cfg.data.get("preprocessing", {})

    pretrained_name = mcfg.get("pretrained_model_name", "vinai/phobert-base-v2")
    max_length = int(max_length_override or mcfg.get("max_length", 192))
    batch_size = int(batch_size_override or mcfg.get("batch_size", 8))
    eval_batch_size = int(mcfg.get("eval_batch_size", 16))
    grad_accum = int(mcfg.get("gradient_accumulation_steps", 2))
    learning_rate = float(mcfg.get("learning_rate", 2e-5))
    weight_decay = float(mcfg.get("weight_decay", 0.01))
    warmup_ratio = float(mcfg.get("warmup_ratio", 0.1))
    num_epochs = int(epochs_override or mcfg.get("num_epochs", 4))
    patience = int(mcfg.get("early_stopping_patience", 2))
    num_workers = int(mcfg.get("num_workers", 0))

    device = resolve_device(prefer_gpu=True)
    fp16_cfg = mcfg.get("fp16", "auto")
    use_amp = (device.type == "cuda") if fp16_cfg == "auto" else bool(fp16_cfg and device.type == "cuda")

    logger.info(
        "Thiết bị huấn luyện PhoBERT: %s | fp16=%s | batch_size=%d | grad_accum=%d | max_length=%d | epochs=%d",
        device,
        use_amp,
        batch_size,
        grad_accum,
        max_length,
        num_epochs,
    )
    if device.type == "cuda":
        logger.info("GPU đang dùng: %s (VRAM: %.2f GB)", torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 1e9)

    try:
        splits = load_processed_splits()
    except FileNotFoundError:
        splits = run_preprocessing_pipeline()

    train_df = splits["train"]
    val_df = splits["validation"]
    test_df = splits["test"]

    phobert = PhobertParaphraseModel(
        pretrained_model_name=pretrained_name,
        max_length=max_length,
        use_word_segmentation=bool(pcfg.get("use_word_segmentation_phobert", True)),
        lowercase=bool(pcfg.get("lowercase_for_phobert", False)),
        device=device,
    )
    logger.info("Đang tải pretrained model & tokenizer '%s'...", pretrained_name)
    phobert.init_from_pretrained()

    train_loader = phobert.build_dataloader(
        train_df["sentence1_phobert"],
        train_df["sentence2_phobert"],
        train_df["label"],
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = phobert.build_dataloader(
        val_df["sentence1_phobert"],
        val_df["sentence2_phobert"],
        val_df["label"],
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = phobert.build_dataloader(
        test_df["sentence1_phobert"],
        test_df["sentence2_phobert"],
        test_df["label"],
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    # Optimizer với weight decay chuẩn cho Transformer (không decay bias & LayerNorm)
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in phobert.model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in phobert.model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=learning_rate)

    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_training_steps = max(steps_per_epoch * num_epochs, 1)
    warmup_steps = int(total_training_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: List[Dict[str, Any]] = []
    best_val_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    start_time = time.time()

    train_config_snapshot = {
        "pretrained_model_name": pretrained_name,
        "max_length": max_length,
        "batch_size": batch_size,
        "eval_batch_size": eval_batch_size,
        "gradient_accumulation_steps": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "num_epochs": num_epochs,
        "early_stopping_patience": patience,
        "fp16": use_amp,
        "device": str(device),
        "random_seed": cfg.random_seed,
    }

    for epoch in range(1, num_epochs + 1):
        phobert.model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        epoch_start = time.time()

        pbar = tqdm(enumerate(train_loader, start=1), total=len(train_loader), desc=f"Epoch {epoch}/{num_epochs}")
        for step, batch in pbar:
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            try:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = phobert.model(**batch_dev)
                    loss = outputs.loss / grad_accum

                scaler.scale(loss).backward()
                running_loss += float(outputs.loss.item())

                if step % grad_accum == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(phobert.model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                pbar.set_postfix({"loss": f"{running_loss / step:.4f}"})
            except torch.cuda.OutOfMemoryError:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                logger.error(
                    "CUDA OutOfMemoryError tại epoch %d step %d! "
                    "Hãy giảm batch_size hoặc max_length trong configs/model_config.yaml.",
                    epoch,
                    step,
                )
                raise

        avg_train_loss = running_loss / max(len(train_loader), 1)
        val_eval = _evaluate_loader(phobert.model, val_loader, device=device, use_amp=use_amp)
        val_metrics_epoch = compute_classification_metrics(
            val_eval["y_true"], val_eval["y_pred"], model_name="PhoBERT Fine-tuned", split_name="validation"
        )

        epoch_time = time.time() - epoch_start
        epoch_record = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 6),
            "val_loss": round(val_eval["loss"], 6),
            "val_accuracy": val_metrics_epoch["accuracy"],
            "val_precision": val_metrics_epoch["precision"],
            "val_recall": val_metrics_epoch["recall"],
            "val_f1": val_metrics_epoch["f1_score"],
            "val_macro_f1": val_metrics_epoch["macro_f1"],
            "epoch_seconds": round(epoch_time, 2),
        }
        history.append(epoch_record)
        logger.info(
            "Epoch %d/%d (%.1fs) | train_loss=%.4f | val_loss=%.4f | val_acc=%.4f | val_f1=%.4f",
            epoch,
            num_epochs,
            epoch_time,
            avg_train_loss,
            val_eval["loss"],
            val_metrics_epoch["accuracy"],
            val_metrics_epoch["f1_score"],
        )

        if val_metrics_epoch["f1_score"] > best_val_f1:
            best_val_f1 = val_metrics_epoch["f1_score"]
            best_epoch = epoch
            epochs_no_improve = 0
            phobert.save(PHOBERT_MODEL_DIR, extra_config={"training_config": train_config_snapshot, "best_epoch": best_epoch, "best_val_f1": best_val_f1})
            logger.info("Đã lưu checkpoint tốt nhất tại epoch %d (val_f1=%.4f) -> %s", epoch, best_val_f1, PHOBERT_MODEL_DIR)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info("Early stopping kích hoạt sau %d epoch không cải thiện val_f1.", patience)
                break

    total_time = time.time() - start_time

    # Giải phóng bộ nhớ GPU trước khi nạp lại checkpoint tốt nhất để đánh giá
    del phobert
    if device.type == "cuda":
        torch.cuda.empty_cache()

    best_model = PhobertParaphraseModel.load(PHOBERT_MODEL_DIR, device=device)

    val_final = _evaluate_loader(best_model.model, val_loader, device=device, use_amp=use_amp)
    val_metrics = compute_classification_metrics(
        val_final["y_true"], val_final["y_pred"], model_name="PhoBERT Fine-tuned", split_name="validation"
    )
    val_metrics["best_epoch"] = best_epoch
    save_evaluation_artifacts(val_metrics, PHOBERT_RESULTS_DIR, prefix="val")

    test_final = _evaluate_loader(best_model.model, test_loader, device=device, use_amp=use_amp)
    test_metrics = compute_classification_metrics(
        test_final["y_true"], test_final["y_pred"], model_name="PhoBERT Fine-tuned", split_name="test"
    )
    test_metrics["best_epoch"] = best_epoch
    test_metrics["total_train_seconds"] = round(total_time, 2)
    save_evaluation_artifacts(test_metrics, PHOBERT_RESULTS_DIR, prefix="test")

    PHOBERT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (PHOBERT_RESULTS_DIR / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "training_config": train_config_snapshot,
                "best_epoch": best_epoch,
                "best_val_f1": best_val_f1,
                "total_train_seconds": round(total_time, 2),
                "history": history,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    _plot_training_history(history, PHOBERT_RESULTS_DIR / "training_history.png")

    pred_df = test_df[["id", "sentence1", "sentence2", "label"] + (["type"] if "type" in test_df.columns else [])].copy()
    pred_df["pred"] = test_final["y_pred"]
    pred_df["score"] = test_final["probs_p1"]
    pred_df.to_parquet(PHOBERT_RESULTS_DIR / "test_predictions.parquet", index=False)

    logger.info(
        "Hoàn tất PhoBERT (%.1fs, best_epoch=%d) | Test Acc=%.4f | Prec=%.4f | Rec=%.4f | F1=%.4f | Macro F1=%.4f",
        total_time,
        best_epoch,
        test_metrics["accuracy"],
        test_metrics["precision"],
        test_metrics["recall"],
        test_metrics["f1_score"],
        test_metrics["macro_f1"],
    )
    return {"validation": val_metrics, "test": test_metrics, "history": history}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune PhoBERT cho Vietnamese Paraphrase Detection.")
    parser.add_argument("--epochs", type=int, default=None, help="Số epoch ghi đè cấu hình.")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size ghi đè cấu hình.")
    parser.add_argument("--max-length", type=int, default=None, help="Max sequence length ghi đè cấu hình.")
    args = parser.parse_args()

    results = train_and_evaluate_phobert(
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        max_length_override=args.max_length,
    )
    print(
        "Test metrics:",
        {k: v for k, v in results["test"].items() if k not in ("classification_report_dict", "classification_report_text")},
    )


if __name__ == "__main__":
    main()

