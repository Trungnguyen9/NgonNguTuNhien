"""Mô hình 3: PhoBERT Fine-tuning (vinai/phobert-base-v2) cho bài toán Paraphrase Detection."""

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from config import LABEL_MAP, PHOBERT_MODEL_DIR
from src.data.preprocessing import preprocess_for_phobert, validate_sentence_pair


class ParaphrasePairDataset(Dataset):
    """PyTorch Dataset cho cặp câu tiếng Việt đã được tách từ cho PhoBERT."""

    def __init__(
        self,
        sentences_a: List[str],
        sentences_b: List[str],
        tokenizer: Any,
        max_length: int = 192,
        labels: Optional[List[int]] = None,
    ) -> None:
        self.sentences_a = sentences_a
        self.sentences_b = sentences_b
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.labels = labels

    def __len__(self) -> int:
        return len(self.sentences_a)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        encoded = self.tokenizer(
            self.sentences_a[idx],
            self.sentences_b[idx],
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        if self.labels is not None:
            encoded["labels"] = int(self.labels[idx])
        return encoded


def resolve_device(prefer_gpu: bool = True) -> torch.device:
    """Tự động chọn CUDA GPU nếu khả dụng, ngược lại dùng CPU."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class PhobertParaphraseModel:
    """Wrapper quản lý PhoBERT tokenizer, model, inference và save/load."""

    def __init__(
        self,
        pretrained_model_name: str = "vinai/phobert-base-v2",
        max_length: int = 192,
        use_word_segmentation: bool = True,
        lowercase: bool = False,
        device: Optional[torch.device] = None,
    ) -> None:
        self.pretrained_model_name = pretrained_model_name
        self.max_length = int(max_length)
        self.use_word_segmentation = bool(use_word_segmentation)
        self.lowercase = bool(lowercase)
        self.device = device or resolve_device()

        self.tokenizer: Any = None
        self.model: Any = None

    def init_from_pretrained(self) -> "PhobertParaphraseModel":
        """Tải pretrained PhoBERT tokenizer và sequence classification head (2 nhãn)."""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.pretrained_model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.pretrained_model_name,
                num_labels=2,
                id2label={0: LABEL_MAP[0], 1: LABEL_MAP[1]},
                label2id={LABEL_MAP[0]: 0, LABEL_MAP[1]: 1},
            )
        except OSError as exc:
            err_msg = str(exc)
            if "gated repo" in err_msg.lower() or "401" in err_msg:
                raise PermissionError(
                    f"Model '{self.pretrained_model_name}' trên Hugging Face yêu cầu xác thực (gated repo). "
                    "Hãy truy cập trang model trên Hugging Face để chấp nhận điều khoản sử dụng, sau đó chạy "
                    "`.\\.venv\\Scripts\\hf.exe auth login` (hoặc đặt biến môi trường `HF_TOKEN`) trước khi fine-tune."
                ) from exc
            raise
        self.model.to(self.device)
        return self

    def build_dataloader(
        self,
        sentences_a: Iterable[str],
        sentences_b: Iterable[str],
        labels: Optional[Iterable[int]] = None,
        batch_size: int = 16,
        shuffle: bool = False,
        num_workers: int = 0,
    ) -> DataLoader:
        """Tạo PyTorch DataLoader với dynamic padding."""
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer chưa được khởi tạo.")
        dataset = ParaphrasePairDataset(
            sentences_a=list(sentences_a),
            sentences_b=list(sentences_b),
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            labels=list(labels) if labels is not None else None,
        )
        collator = DataCollatorWithPadding(tokenizer=self.tokenizer, return_tensors="pt")
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=collator,
            pin_memory=(self.device.type == "cuda"),
        )

    @torch.no_grad()
    def predict_from_preprocessed(
        self,
        sentences_a: Iterable[str],
        sentences_b: Iterable[str],
        batch_size: int = 32,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Dự đoán nhãn (0/1) và xác suất softmax lớp 1 (Paraphrase) trên văn bản đã tiền xử lý."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Mô hình PhoBERT chưa được tải hoặc huấn luyện.")

        self.model.eval()
        loader = self.build_dataloader(sentences_a, sentences_b, labels=None, batch_size=batch_size, shuffle=False)

        all_preds: List[np.ndarray] = []
        all_p1: List[np.ndarray] = []

        for batch in loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            outputs = self.model(**batch)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
            preds = np.argmax(probs, axis=-1)
            all_preds.append(preds)
            all_p1.append(probs[:, 1])

        return np.concatenate(all_preds), np.concatenate(all_p1)

    @torch.no_grad()
    def predict_pair(self, raw_sentence_a: str, raw_sentence_b: str) -> Dict[str, Any]:
        """Dự đoán cặp câu tiếng Việt thô bất kỳ (dùng tiền xử lý riêng của PhoBERT)."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Mô hình PhoBERT chưa được tải hoặc huấn luyện.")

        clean_a, clean_b = validate_sentence_pair(raw_sentence_a, raw_sentence_b)
        proc_a = preprocess_for_phobert(
            clean_a,
            use_word_segmentation=self.use_word_segmentation,
            lowercase=self.lowercase,
        )
        proc_b = preprocess_for_phobert(
            clean_b,
            use_word_segmentation=self.use_word_segmentation,
            lowercase=self.lowercase,
        )

        self.model.eval()
        encoded = self.tokenizer(
            proc_a,
            proc_b,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        logits = self.model(**encoded).logits
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        label = int(np.argmax(probs))
        p0 = float(probs[0])
        p1 = float(probs[1])
        pred_conf = float(probs[label])

        return {
            "model": "PhoBERT Fine-tuned",
            "label": label,
            "label_name": LABEL_MAP[label],
            "confidence": round(pred_conf, 4),
            "prob_paraphrase": round(p1, 4),
            "prob_non_paraphrase": round(p0, 4),
            "score_type": "softmax_probability",
            "is_calibrated_probability": False,
            "preprocessed_a": proc_a,
            "preprocessed_b": proc_b,
            "explanation": (
                f"PhoBERT gán xác suất Softmax: Paraphrase = {p1:.4f}, Non-paraphrase = {p0:.4f}. "
                f"Dự đoán nhãn {label} ({LABEL_MAP[label]}) với độ tin cậy lớp dự đoán = {pred_conf:.4f}."
            ),
        }

    def save(self, model_dir: Optional[Path] = None, extra_config: Optional[Dict[str, Any]] = None) -> Path:
        """Lưu checkpoint tốt nhất (weights, tokenizer và cấu hình) vào thư mục đích."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Không có model/tokenizer để lưu.")

        target_dir = Path(model_dir) if model_dir is not None else PHOBERT_MODEL_DIR
        target_dir.mkdir(parents=True, exist_ok=True)

        self.model.save_pretrained(target_dir)
        self.tokenizer.save_pretrained(target_dir)

        cfg_payload: Dict[str, Any] = {
            "pretrained_model_name": self.pretrained_model_name,
            "max_length": self.max_length,
            "use_word_segmentation": self.use_word_segmentation,
            "lowercase": self.lowercase,
        }
        if extra_config:
            cfg_payload.update(extra_config)

        with (target_dir / "phobert_config.json").open("w", encoding="utf-8") as f:
            json.dump(cfg_payload, f, ensure_ascii=False, indent=2)

        return target_dir

    @classmethod
    def load(cls, model_dir: Optional[Path] = None, device: Optional[torch.device] = None) -> "PhobertParaphraseModel":
        """Tải PhoBERT đã fine-tune từ đĩa."""
        target_dir = Path(model_dir) if model_dir is not None else PHOBERT_MODEL_DIR
        cfg_path = target_dir / "phobert_config.json"
        if not target_dir.exists() or not cfg_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy checkpoint PhoBERT tại {target_dir}. Hãy chạy huấn luyện PhoBERT trước."
            )

        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)

        resolved_device = device or resolve_device()
        instance = cls(
            pretrained_model_name=cfg.get("pretrained_model_name", "vinai/phobert-base-v2"),
            max_length=int(cfg.get("max_length", 192)),
            use_word_segmentation=bool(cfg.get("use_word_segmentation", True)),
            lowercase=bool(cfg.get("lowercase", False)),
            device=resolved_device,
        )
        instance.tokenizer = AutoTokenizer.from_pretrained(target_dir)
        instance.model = AutoModelForSequenceClassification.from_pretrained(target_dir)
        instance.model.to(resolved_device)
        instance.model.eval()
        return instance

