# RetinaGuard AI — Research Paper Training & Evaluation Pipeline

## How to Run Training + Generate Real IEEE Paper Graphs (Free GPU in 15–20 mins)

1. Open [Google Colab](https://colab.research.google.com/) and upload `RetinaGuard_Phase2_Training_And_Paper_Benchmarks.ipynb`.
2. Switch runtime: **Runtime → Change runtime type → T4 GPU**.
3. Provide the **APTOS 2019 Blindness Detection** dataset (`train.csv` + `train_images/`) via either Google Drive or your Kaggle API `kaggle.json` in Cell 2.
4. Click **Runtime → Run all**.

## What This Pipeline Produces Automatically inside `paper_outputs/`:
- `fig1_confusion_matrix.png` — 5×5 Confusion Matrix (300 DPI)
- `fig2_model_ablation_qwk.png` — `EfficientNet-B0` vs `+CLAHE` vs `ResNet-50` vs `DenseNet-121` comparison
- `fig3_roc_pr_curves.png` — One-vs-Rest ROC curves & AUC for all 5 DR stages
- `fig4_uncertainty_deferral_curve.png` — Selective Accuracy & QWK gain when high-uncertainty scans are deferred to an eye specialist
- `paper_metrics_summary.json` — Exact numbers to fill your IEEE research paper Results tables
- `effnet_b0_clahe_best.pth` — Fine-tuned CLAHE weights you can load into `ai-service/`!
