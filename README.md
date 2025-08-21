### 项目简介

TCKD 是一个用于多模态情感识别（文本/语音/视频）的研究代码库，包含 IEMOCAP 数据集训练脚本与模型实现（`TCKD_AVT`）。核心训练入口为 `train_IEMO_TCKD.py`。

### 环境依赖

- Python 3.8+
- PyTorch 与 torchvision（请根据本机 CUDA 版本从官网安装）
- 其他依赖：
  - numpy, scikit-learn, tqdm, tensorboard
  - pytorch_pretrained_bert（老版本 BERT 库）

示例安装命令：

```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
# 按官方指引安装 PyTorch/torchvision（需根据你的 CUDA 版本）
# 例如 CPU 版：
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install numpy scikit-learn tqdm tensorboard pytorch_pretrained_bert
```

### 预训练模型与数据

- BERT：项目已内置 `bert-base-uncased/`，其中包含 `vocab.txt` 等文件；如需不同路径，请通过参数 `--bert_model` 指定。
- 数据：默认任务为 IEMOCAP，数据准备与拆分在 `dataset/IEMOCAP/` 下（示例 txt 已提供）。如需自行预处理，可参考 `prepross/` 目录脚本。

目录结构（节选）：

```text
TCKD/
  backbone/                 # 视觉/音频骨干网络
  bert-base-uncased/        # 预训练 BERT 资源
  data/                     # 数据加载与处理
  dataset/IEMOCAP/          # IEMOCAP 划分文件
  models/                   # 模型实现与注册（含 TCKD_AVT）
  prepross/                 # 预处理脚本
  utils/                    # 日志/工具函数
  train_IEMO_TCKD.py        # 训练入口
```

### 训练与验证

最小示例（按需修改路径与参数）：

```bash
python train_IEMO_TCKD.py \
  --dataset IEMOCAP \
  --task IEMOCAP \
  --data_path /absolute/path/to/IEMOCAP \
  --bert_model ./bert-base-uncased \
  --batch_size 16 \
  --max_epochs 100 \
  --savedir /absolute/path/to/save_dir \
  --name exp_tckd_iemo \
  --seed 123 \
  --lr 1e-4 \
  --beta 0.5 \
  --Temp 1
```

关键参数说明：
- **--data_path**: IEMOCAP 数据根目录。
- **--bert_model**: BERT 模型目录（含 `vocab.txt`、`tokenizer.json`、`pytorch_model.bin` 等）。
- **--savedir**: 训练输出保存路径；内部会创建 `logs/`、`tensorboard/`、`checkpoint.pt`、`model_best.pt` 等。
- **--beta/--Temp**: 知识蒸馏与温度系数相关超参。

训练过程中：
- 验证集指标与互信息（MI）统计会写入 TensorBoard：`<savedir>/<name>/logs/tensorboard`。
- 最优权重会保存为 `model_best.pt`，可供测试或复现结果。

### 推理/测试

训练脚本在最后会对测试集评估一次并记录日志。也可以在训练结束后手动加载最优权重进行评估（参考 `utils/utils.py` 中的 `load_checkpoint` 与 `model_eval` 实现）。

### 常见问题

- 若遇到 BERT 加载问题，确认 `--bert_model` 路径内文件完整；或改用 HuggingFace 新版 `transformers` 并相应调整代码。
- 大文件（模型权重、检查点、原始数据）建议不要提交到 Git，见下文 `.gitignore` 建议。

### 许可

本仓库包含部分来自 Facebook 代码的实现，遵循其上游 LICENSE 要求。请在学术研究用途下使用，勿用于商业目的。


