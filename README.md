# AutoOsu

osu!mania 4K 自动制谱模型（两阶段生成：CNN+BiGRU 预测音符放置 onsets，自回归单向 GRU 在 256 种四轨动作组合里挑选具体键位）。

## 环境

项目使用独立的 Python 3.12 `.venv`（torch 2.11.0+cu130 / torchaudio 2.11.0+cu130 / torchcodec 1.0.0+cu130，支持本机 FFmpeg 9 解码 MP3 及 GPU 推理）。

```bash
# 激活环境
source .venv/bin/activate
# 或直接用解释器路径，无需激活
.venv/bin/python infer.py
```

## 预训练权重说明

原仓库的 `checkpoints/` 文件名与实际内容不完全对应，已整理如下：

| 文件 | `--model` 值 | 说明 |
|---|---|---|
| `checkpoints/default_epoch179.pt` | `default` | `OsuModel`，epoch 179（原 `osu_model_v1.pt`） |
| `checkpoints/default_epoch113.pt` | `default` | `OsuModel`，epoch 113（原 `osu_model_v2.pt`，文件名 v2 有误导性） |
| `checkpoints/control_epoch179.pt` | `control` | `ControlModel`，epoch 179（对照实验：NS 阶段不看音频特征） |
| `checkpoints/np_pred_epoch179.pt` | `np_pred` | `OsuModelNpPred`，epoch 179（从 git 提交 `f5332bd` 恢复，NS 阶段只看 NP 概率） |

## 推理生成谱面

编辑 `inference_config.yaml`（或用命令行覆盖参数）：

```bash
.venv/bin/python infer.py \
  model=default \
  checkpoint=checkpoints/default_epoch179.pt \
  audio_fn=/path/to/song.mp3 \
  bpm=150.0 \
  offset=401.0 \
  difficulty=2.2 \
  output_title="My Song" \
  output_version="AutoOsu"
```

参数要点：
- `bpm` / `offset`（毫秒）：模型显式使用拍相位 `beat_phase` 和小节拍位 `beat_num` 作为输入特征，**BPM 与 offset 必须准确**（offset 取第一个小节第一拍的时间），否则音符踩不准拍。
- `difficulty`：有效区间约 `1.0 ~ 4.5`，数值越大音符越密（训练时把星级按 `0.2` 缩放作为输入）。实测在 88 秒歌曲上 `difficulty=1.5` 约 220 键、`2.2` 约 460 键、`3.5` 约 780 键。
- `device`：`auto`（默认，有 GPU 用 GPU）/ `cpu` / `cuda`。
- `output_dir`：`.osz` 输出目录（默认 `outputs/`），生成结果可直接拖入 osu!lazer（mania 模式）游玩。

## 训练（需自备数据集）

训练要求 `.pt` 格式的预处理数据位于 `osu_dataset/beatmap/4keys/` 和 `osu_dataset/audio/`（由 `convert.py` 从本地 `.osu` 与音频转换生成）。数据文件命名需符合 `{setId}-{星级×100}-{键数}.osu`（例如 `108577-145-4.osu`）。

```bash
.venv/bin/python convert.py --beatmap_in <目录> --audio_in <目录> --beatmap_out <输出目录> --audio_out <输出目录>
.venv/bin/python train.py experiment_config.train=True experiment_config.save_checkpoint=True
```
