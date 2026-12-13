"""CLI thống nhất điều phối từng giai đoạn trong pipeline VietPara."""

import argparse
import sys

from src.data.inspect_dataset import inspect_dataset
from src.data.load_dataset import download_and_save_raw_dataset
from src.data.preprocessing import run_preprocessing_pipeline
from src.evaluation.compare_models import run_model_comparison
from src.inference.predictor import predict_paraphrase
from src.training.train_phobert import train_and_evaluate_phobert
from src.training.train_tfidf_cosine import train_and_evaluate_tfidf_cosine
from src.training.train_tfidf_svm import train_and_evaluate_tfidf_svm


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CLI điều phối dự án VietPara.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_dl = subparsers.add_parser("download", help="Tải dataset ViePAWS vào data/raw/.")
    p_dl.add_argument("--force", action="store_true")

    p_insp = subparsers.add_parser("inspect", help="Khảo sát dataset và tạo reports/dataset_analysis.md.")
    p_insp.add_argument("--force", action="store_true")

    p_prep = subparsers.add_parser("preprocess", help="Chạy tiền xử lý dữ liệu vào data/processed/.")
    p_prep.add_argument("--force", action="store_true")

    subparsers.add_parser("train-cosine", help="Huấn luyện và đánh giá TF-IDF + Cosine Similarity.")
    subparsers.add_parser("train-svm", help="Huấn luyện và đánh giá TF-IDF + SVM.")

    p_pho = subparsers.add_parser("train-phobert", help="Fine-tune và đánh giá PhoBERT.")
    p_pho.add_argument("--epochs", type=int, default=None)
    p_pho.add_argument("--batch-size", type=int, default=None)
    p_pho.add_argument("--max-length", type=int, default=None)

    subparsers.add_parser("compare", help="So sánh các mô hình đã huấn luyện và tạo báo cáo.")

    p_pred = subparsers.add_parser("predict", help="Dự đoán nhanh một cặp câu.")
    p_pred.add_argument("--model", choices=["tfidf_cosine", "tfidf_svm", "phobert"], default="tfidf_svm")
    p_pred.add_argument("--sent-a", required=True)
    p_pred.add_argument("--sent-b", required=True)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "download":
        download_and_save_raw_dataset(force_download=args.force)
    elif args.command == "inspect":
        inspect_dataset(force_download=args.force)
    elif args.command == "preprocess":
        run_preprocessing_pipeline(force_reprocess=args.force)
    elif args.command == "train-cosine":
        train_and_evaluate_tfidf_cosine()
    elif args.command == "train-svm":
        train_and_evaluate_tfidf_svm()
    elif args.command == "train-phobert":
        try:
            train_and_evaluate_phobert(
                epochs_override=args.epochs,
                batch_size_override=args.batch_size,
                max_length_override=args.max_length,
            )
        except PermissionError as exc:
            print(f"[AUTH REQUIRED] {exc}", file=sys.stderr)
            sys.exit(2)
    elif args.command == "compare":
        run_model_comparison()
    elif args.command == "predict":
        res = predict_paraphrase(args.sent_a, args.sent_b, model_key=args.model)
        print(res)


if __name__ == "__main__":
    main()

