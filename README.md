# TCKD: Adaptive Teacher Modality Selection for Knowledge Distillation

**Boosting Multimodal Model Performance**

Official PyTorch implementation of **“Adaptive Teacher Modality Selection for Knowledge Distillation: Boosting Multimodal Model Performance (TCKD)”** by **Mengxuan Wang** and **Hongjie Jiang**.

TCKD addresses **dominant-modality bias** by ranking modality importance (via an MCI-based criterion) to automatically pick a **teacher modality**, then transferring knowledge from **strong → weak** modalities with a **two-stage** training pipeline (teacher warm-up → cross-modal distillation).

> **Important note**: This repository currently provides **IEMOCAP** as the **only fully supported example** dataset and training script. Other datasets will require adapting the data loaders and configuration.  
> **重要说明**：当前仓库仅提供 **IEMOCAP** 的示例代码，其他数据集需要你自行适配。

---

## ✨ Key Features
- **Adaptive teacher selection**: MCI-based modality ranking chooses the most informative modality as the teacher.
- **Two-stage training**: Teacher warm-up for stability, followed by soft-target distillation to uplift weak modalities.
- **Modality imbalance mitigation**: Improves weak modalities **without degrading** the strong one.
- **Plug-and-play**: Works with common multimodal backbones; IEMOCAP example provided.

---

## 🧩 Environment & Installation
```bash
conda create -n TCKD python=3.11 -y
conda activate TCKD
pip install -r requirements.txt
```

---

## 📦 Data Preparation (IEMOCAP example)
We follow the preprocessing pipeline of **[GCNet](https://github.com/zeroQiaoba/GCNet)**.

1) **Obtain IEMOCAP** (respect license & terms).  
2) **Preprocess modalities**
   - Convert video (mp4) → audio (wav):
     ```bash
     python data/mp4_to_wav.py
     ```
   - Extract acoustic features:
     ```bash
     # Filterbank (FBank)
     python data/extract_fbank.py
     # Or spectrogram
     python data/extract_spec.py
     ```
   - Extract textual tokens:
     ```bash
     python data/extract_token.py
     ```
   - Extract visual features / frames:
     ```bash
     python data/video_preprocessing.py
     ```
3) **Generate label list & splits**
   ```bash
   # Class labels / stats
   python data/gen_stat.py
   # Dataset splits/lists (replace with your dataset name if adapted)
   python data/gen_{dataset_name}_txt.py
   ```

> For other datasets, mirror the IEMOCAP folder structure and implement the corresponding data readers.

---

## 🚀 Training (IEMOCAP)
Example command:
```bash
python train_IEMO_TCKD.py \
  --batch_size 16 \
  --gradient_accumulation_steps 40 \
  --savedir ./saved/IEMOCAP \
  --name iemo_fbank \
  --task IEMOCAP \
  --task_type classification \
  --model IB_AVT \
  --patience 5 \
  --lr 5e-05 \
  --seed 1 \
  --noise 0.0
```

**Common flags**
- `--model`: backbone / fusion variant (e.g., `IB_AVT`).  
- `--seed`: set for reproducibility.  
- `--patience`: early stopping patience.  
- `--gradient_accumulation_steps`: effective batch size scaling.  
- `--noise`: optional input noise for robustness experiments.

> Tip: For fair comparison, run multiple seeds and report **mean ± std** (optionally add paired tests).

---

## 📝 Method at a Glance
- **Stage 1 — Teacher warm-up**: supervised training for the selected teacher modality to obtain calibrated soft targets.  
- **Stage 2 — Cross-modal KD**: distill teacher logits to student modalities (strong→weak) with a temperature-scaled KL term.  
- **MCI for teacher selection**: compute **Marginal Contribution Importance** to rank modalities and pick the teacher automatically.

---

## 📂 Repository Structure (simplified)
```
.
├── data/                      # Preprocessing scripts (audio/text/visual)
├── datasets/                  # Dataset readers (IEMOCAP example)
├── models/                    # Backbones and fusion modules
├── train_IEMO_TCKD.py         # IEMOCAP training entry
├── requirements.txt
└── README.md
```

---

## 📚 Citation
If you find this repository helpful, please consider citing:
```bibtex
@misc{tckd2025,
  title   = {Adaptive Teacher Modality Selection for Knowledge Distillation: Boosting Multimodal Model Performance},
  author  = {Wang, Mengxuan and Jiang, Hongjie},
  year    = {2025},
  note    = {PyTorch implementation},
}
```
*(Update once an official publication/DOI is available.)*

---

## 🙏 Acknowledgments
- Preprocessing steps adapted from **[GCNet](https://github.com/zeroQiaoba/GCNet)**.
- Thanks to the open-source community for tools and datasets used in this project.

---




