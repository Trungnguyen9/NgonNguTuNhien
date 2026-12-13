import pandas as pd

from src.audit.audit_dataset import jaccard, normalize_text, run_audit


def test_normalize_text_and_jaccard():
    assert normalize_text("  Tiếng\tVIỆT!!!  ") == "tiếng việt"
    assert jaccard("Anh ta đi Hà Nội", "Anh ta đến Hà Nội") == 4 / 6


def test_run_audit_is_read_only_and_creates_outputs(tmp_path):
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    rows = [
        {"id": "a", "sentence1": "Hôm nay trời đẹp.", "sentence2": "Hôm nay trời đẹp.", "label": 0, "type": "p", "jac_score": 100.0, "bleu_score": 100.0},
        {"id": "b", "sentence1": "Nam gặp Minh.", "sentence2": "Minh gặp Nam.", "label": 1, "type": "np__role_permutation", "jac_score": 100.0, "bleu_score": 100.0},
    ]
    for split in ("train", "validation", "test"):
        pd.DataFrame(rows).to_csv(raw_dir / f"{split}.csv", index=False, encoding="utf-8-sig")

    before = {p.name: p.read_bytes() for p in raw_dir.glob("*.csv")}
    counts = run_audit(raw_dir, tmp_path)
    after = {p.name: p.read_bytes() for p in raw_dir.glob("*.csv")}

    assert before == after
    assert counts["train"] == 2
    audit_dir = tmp_path / "data" / "audit"
    assert (audit_dir / "data_quality_report.md").exists()
    assert (audit_dir / "suspicious_samples.csv").exists()
    assert (audit_dir / "duplicate_samples.csv").exists()

    human = pd.read_csv(audit_dir / "human_review_template.csv")
    assert "reviewer_label" in human.columns
    assert human["reviewer_label"].isna().all()
