"""Gộp results/*_test.json thành bảng so sánh (markdown) + biểu đồ."""
import json
from pathlib import Path

from data import ROOT

rows = [json.loads(p.read_text()) for p in sorted((ROOT / "results").glob("*_test.json"))]
rows = [r for r in rows if r.get("data", "fiqa") == "fiqa"]  # điểm FinQA xem ở runs/INDEX.md
rows.sort(key=lambda r: r["nDCG@10"])
print(f"| Model | nDCG@10 | MRR@10 | P@1 |\n|---|---|---|---|")
for r in rows:
    print(f"| {r['name']} | {r['nDCG@10']:.4f} | {r['MRR@10']:.4f} | {r['P@1']:.4f} |")
if rows:
    print(f"\nGiới hạn trên do retriever (Recall@50): {rows[0]['recall@50_upper_bound']:.3f}  (n={rows[0]['n_questions']} câu hỏi test)")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = ["nDCG@10", "MRR@10", "P@1"]
    w = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(8, 4))
    for j, m in enumerate(metrics):
        ax.bar([i + j * w for i in range(len(rows))], [r[m] for r in rows], w, label=m)
    ax.set_xticks([i + w for i in range(len(rows))])
    ax.set_xticklabels([r["name"] for r in rows], rotation=20, ha="right")
    ax.set_ylabel("score (test)")
    ax.legend(ncol=len(metrics), loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "comparison.png", dpi=150)
    print("đã lưu results/comparison.png")
except ImportError:
    pass
