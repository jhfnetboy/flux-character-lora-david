# 训练 David 角色 LoRA —— 本地 Apple Silicon 全流程

> 目标：让本地 FLUX 出图时，**跨多张图保持同一个 David 角色形象**（漫画/线稿风），
> 解决扩散模型"每次生成的脸都不一样"的问题。零云成本，全程在 Mac 上跑。
>
> 工作目录：`~/lora-david/`　基模：`FLUX.2-klein-4B`（本地 4-bit MLX 权重）　工具：`mflux-train`

---

## 0. 原理一句话

LoRA（Low-Rank Adaptation）= 给大模型加一小撮可训练的"补丁"权重（这里 rank=16，文件几 MB）。
用 5–10 张同一个角色的图微调，模型就"记住"这个角色。出图时挂上 LoRA + 触发词 `dvdcto`，
就能在新姿势/新场景里复现同一张脸 —— 比靠 prompt 描述稳得多。

---

## 1. 前置环境

| 项 | 值 |
|---|---|
| 训练工具 | `mflux`（MLX，Apple Silicon），`mflux-train` 命令 |
| venv | `~/venvs/ml`（`source ~/venvs/ml/bin/activate`） |
| 基模权重 | `~/.omlx/models/FLUX.2-klein-4B-mflux-4bit`（本地，**不用再下 15GB**） |
| 校验 | `mflux-train --help` 里 `--base-model` 选项含 `flux2-klein-4b` |

---

## 2. 数据集准备（最关键）

LoRA 质量 ≈ 数据质量。要点：**同一角色、同一画风、姿势多样、背景干净、去掉无关元素**。

### 2.1 目录结构（`mflux-train` 的"自动发现"约定）
```
~/lora-david/data/
├── david-01.png   david-01.txt   # 每张图配一个同名 .txt 描述
├── david-02.png   david-02.txt
├── ...
└── preview.txt                   # 必需：训练中途生成预览图用的验证 prompt
```
- 自动发现：data 目录里每张图 + 同名 `.txt` caption 自动成为一条训练样本。
- `preview*.txt`：监控用，**至少一个**，否则报错。

### 2.2 我们的做法
从 cos72-tour 已有的**漫画/线稿风** David 面板里裁出角色区（去掉图解/标签干扰），共 6 张：
```bash
P=/Users/jason/Dev/aastar/cos72-tour/public/panels
# gravity West 把右侧图解裁掉，只留左边的 David；统一高 1024
magick "$P/arch-stack.png"  -gravity West -crop "52%x100%+0+0" +repage -resize x1024 data/david-01.png
# ...（arch-flow / arch-relations / feature-06 / feature-07 / feature-08 同理）
```
caption 用**触发词 + 画风 + 可变姿势**（把"会变的东西"写进 caption，触发词只绑"不变的角色"）：
```
dvdcto, a loose hand-drawn COMIC CARTOON man, simple ink line-art sketch style (not realistic, no shading),
wide-brim bucket hat, mirrored aviator sunglasses, khaki multi-pocket utility vest over white tee,
light stubble, white background, pointing
```
> 经验：
> - **画风要统一**。第一次误用了"精致写实"的 5 张 → LoRA 会学成写实；换成线稿漫画 6 张才对。
> - caption 里写清"comic / ink line-art / not realistic"，强化漫画风。
> - 裁掉图里的文字/箭头/其他人物，避免 LoRA 学进杂物。

---

## 3. 训练配置 `config.json`

```jsonc
{
  "model": "flux2-klein-4b",                                  // ① 见下方"坑1"
  "model_path": "/Users/jason/.omlx/models/FLUX.2-klein-4B-mflux-4bit",  // ② 本地权重，免下载
  "data": "data/",                                            // 相对 config 所在目录
  "seed": 42,
  "steps": 8,            // 预览图的去噪步数（klein 蒸馏版用 8 步）
  "guidance": 1.0,       // 蒸馏版固定 1.0
  "quantize": null,      // 权重已是 4-bit
  "low_ram": true,
  "max_resolution": 768, // 训练分辨率；768 比 1024 省显存/更快
  "training_loop": { "num_epochs": 60, "batch_size": 1, "timestep_low": 1, "timestep_high": 8 },
  "optimizer":     { "name": "AdamW", "learning_rate": 1e-4 },
  "checkpoint":    { "output_path": "train", "save_frequency": 20 },  // 每 20 epoch 存一次
  "monitoring":    { "plot_frequency": 1, "generate_image_frequency": 20 }, // 每 20 epoch 出预览图
  "lora_layers": { "targets": [ /* flux2 专用层路径，见 mflux flux2 README 模板 */ ] }
}
```
`lora_layers.targets` 用 flux2 官方模板（`transformer_blocks.{block}.attn.to_q/k/v/...`、
`single_transformer_blocks.{block}.attn.to_qkv_mlp_proj` 等，rank 16）。
完整模板见：`$(python3 -c "import mflux,os;print(os.path.dirname(mflux.__file__))")/models/flux2/README.md`

### ⚠️ 两个必踩的坑

**坑 1：`mflux-train` 只读 config，完全忽略命令行的 `--model`/`--base-model`。**
架构由 config 里的 **`model` 字段名**决定：
- 直接写本地路径 → 解析不出架构 → 报 `ValueError: Flux1 training is no longer supported.`
- 正解：`"model": "flux2-klein-4b"`（会解析成 `black-forest-labs/FLUX.2-klein-4B`，`is_flux2=True`），
  本地权重单独用 **`"model_path"`** 字段给。这样既走 flux2 训练、又不触发 15GB 下载。

**坑 2：`preview*.txt` 必需**，没有会报"Monitoring requires at least one data/preview*.txt"。

---

## 4. 跑训练

```bash
cd ~/lora-david
source ~/venvs/ml/bin/activate
mflux-train --config config.json --dry-run     # 先验证配置（✅ Training config validated.）
mflux-train --config config.json | tee train.log
```
- 进度：`num_epochs(60) × 图数(6) = 360` 次迭代。
- 本机实测 **~35–50s/迭代**（768px / 4B），总计约 **3–4 小时**（想快：降 `max_resolution` 到 512、减 `num_epochs`）。
- 训练中产物：
  - `train/preview/0000NNN_preview_image_preview.png` —— 每 20 epoch 用 `preview.txt` 出一张，**肉眼看 LoRA 学得怎样**。
  - `train/` 下的 checkpoint（含 LoRA 权重，`.safetensors`）。

---

## 5. 用训出来的 LoRA 出图

```bash
source ~/venvs/ml/bin/activate
mflux-generate-flux2 \
  --model /Users/jason/.omlx/models/FLUX.2-klein-4B-mflux-4bit \
  --base-model flux2-klein-4b \
  --lora-paths  ~/lora-david/train/<最终的 lora>.safetensors \
  --lora-scales 1.0 \
  --steps 8 --guidance 1.0 --width 1280 --height 720 \
  --prompt "dvdcto, loose hand-drawn comic cartoon man, bucket hat, mirrored aviator sunglasses, khaki vest, light stubble, giving a thumbs up, white background, no text" \
  --output /tmp/david-lora-test.png
```
- **必带触发词 `dvdcto`** + 画风词（comic / line-art）。
- `--lora-scales` 调强度：0.6–1.0，太高会过拟合（背景/构图也被带跑）。
- 换 `--seed` 出不同姿势；角色脸应保持一致。

---

## 6. 接进 hybrid-panel 流水线（终极形态）

`~/.claude/skills/hybrid-panel/`（FLUX 无文字出画 + SVG 精确叠字）的 `panel_gen.py`
在 `generate_art()` 里给 mflux 命令加上 `--lora-paths/--lora-scales`，spec 里加 `"lora": "...safetensors"`，
即可得到：**角色一致（LoRA）+ 文字精确（SVG 叠字）+ 零云成本** 的漫画面板。
这就是研究报告里的最终推荐管线。

---

## 7. 调参速查

| 现象 | 调整 |
|---|---|
| 角色不像 | 加图（10–20 张）、提 `num_epochs`、`lora-scales` 调到 1.0 |
| 过拟合（构图/背景被带跑、只会复刻训练图） | 降 `num_epochs`、`lora-scales` 降到 0.6–0.8、caption 写更全 |
| 画风跑偏（变写实） | 训练图全换成目标画风；caption 强调画风词 |
| 太慢 | `max_resolution` 512；减 `num_epochs`；关其他占显存的程序 |
| 显存不够 | `low_ram: true`、`max_resolution` 降、`-q 4` |

---

## 8. 文件清单

```
~/lora-david/
├── README.md          # 本文档
├── config.json        # 训练配置
├── data/              # 数据集（6 张漫画 David + caption + preview.txt）
├── train/             # 训练产物（checkpoint + 预览图）
└── train.log          # 训练日志
```
相关：研究结论见 memory `reference_hybrid_panel_skill`；出图流水线见 `~/.claude/skills/hybrid-panel/`。

---

# 附：完全可复现的工程步骤（从零开始，逐条命令）

> 本节是"换一台干净 Mac 也能照着跑通"的工程清单。本次实测环境：**Apple M1 Max / 64GB RAM / macOS / Python 3.12.13**。

## 实测版本（写文时）

| 工具 | 版本 / 来源 | 作用 |
|---|---|---|
| Python | 3.12.13（venv：`~/venvs/ml`） | 运行环境 |
| **mflux** | 0.17.5（`pip install mflux`） | MLX 训练/出图框架（含 `mflux-train`） |
| 基模 | **FLUX.2-klein-4B（4-bit MLX，约 4.3GB 本地）** | 被微调的底模 |
| ImageMagick | 7.1.2（`brew install imagemagick`，命令 `magick`） | 裁图/压缩 |
| rsvg-convert | 2.62.1（`brew install librsvg`） | hybrid-panel 叠字用（训练本身不需要） |
| mdt | `~/Dev/tools/model-download-tool/mdt.py`（别名 `mdt`） | 下模型的小工具（也可用 `hf`） |

## 步骤 0 — 系统依赖

```bash
# Homebrew 工具
brew install imagemagick librsvg

# Python 虚拟环境（本次复用已有的 ~/venvs/ml）
python3 -m venv ~/venvs/ml
source ~/venvs/ml/bin/activate
pip install --upgrade pip
pip install mflux            # 实测 0.17.5；含 mflux-train / mflux-generate-flux2
```

## 步骤 1 — 下载基础模型（约 4.3GB，一次性）

本次用的是已量化好的 4-bit MLX 版（省显存、能直接训）。二选一：

```bash
# 方式 A：项目自带的 mdt 工具（flux-gen skill 用的就是它）
mdt download Runpod/FLUX.2-klein-4B-mflux-4bit
# → 落到 ~/.omlx/models/FLUX.2-klein-4B-mflux-4bit

# 方式 B：huggingface 直接拉
source ~/venvs/ml/bin/activate
hf download Runpod/FLUX.2-klein-4B-mflux-4bit \
  --local-dir ~/.omlx/models/FLUX.2-klein-4B-mflux-4bit
```

校验：`ls ~/.omlx/models/FLUX.2-klein-4B-mflux-4bit` 应有 `transformer/ vae/ text_encoder/ tokenizer/ config.json`。

> ⚠️ **不要**在训练 config 里把 `model` 写成这个本地路径（会被当成老架构报错）。本地权重要用 `model_path` 字段给，`model` 写模型名 `flux2-klein-4b`（见步骤 3「坑 1」）。

## 步骤 2 — 准备数据集（本次的真实命令）

```bash
mkdir -p ~/lora-david/data && cd ~/lora-david
P=/Users/jason/Dev/aastar/cos72-tour/public/panels   # 漫画风 David 的来源面板

# 从每张面板裁出"左半边的 David"（gravity West 去掉右侧图解），统一高 1024
magick "$P/arch-stack.png"     -gravity West -crop "52%x100%+0+0" +repage -resize x1024 data/david-01.png
magick "$P/arch-flow.png"      -gravity West -crop "46%x100%+0+0" +repage -resize x1024 data/david-02.png
magick "$P/arch-relations.png" -gravity West -crop "50%x100%+0+0" +repage -resize x1024 data/david-03.png
magick "$P/feature-06.png"     -gravity West -crop "50%x100%+0+0" +repage -resize x1024 data/david-04.png
magick "$P/feature-07.png"     -gravity West -crop "44%x100%+0+0" +repage -resize x1024 data/david-05.png
magick "$P/feature-08.png"     -gravity West -crop "50%x100%+0+0" +repage -resize x1024 data/david-06.png

# 每张图配一句同名 .txt（触发词 dvdcto + 画风 + 该图姿势）
base="dvdcto, a loose hand-drawn COMIC CARTOON man, simple ink line-art sketch style (not realistic, no shading), wide-brim bucket hat, mirrored aviator sunglasses, khaki multi-pocket utility vest over white tee, light stubble, white background"
printf '%s, pointing\n'          "$base" > data/david-01.txt
printf '%s, gesturing\n'         "$base" > data/david-02.txt
printf '%s, presenting\n'        "$base" > data/david-03.txt
printf '%s, holding a box\n'     "$base" > data/david-04.txt
printf '%s, handing something\n' "$base" > data/david-05.txt
printf '%s, swapping blocks\n'   "$base" > data/david-06.txt
printf '%s, waving hello\n'      "$base" > data/preview.txt   # ← preview.txt 必需
```

> 自己复现时把 `$P` 换成你自己的角色图来源；关键是**画风统一 + 背景干净 + 去掉文字/杂物 + 姿势多样**。

## 步骤 3 — 写 `config.json`

完整文件见同目录 `config.json`。最易错的两行：

```jsonc
"model": "flux2-klein-4b",                                            // 坑1：写"名字"，据此判定 flux2 架构
"model_path": "/Users/jason/.omlx/models/FLUX.2-klein-4B-mflux-4bit", // 本地权重走这里，免 15GB 下载
```
`lora_layers.targets` 直接抄 flux2 官方模板（rank 16）：
```bash
# 模板出处（可直接 cat 出来抄）：
cat "$(python3 -c 'import mflux,os;print(os.path.dirname(mflux.__file__))')/models/flux2/README.md"
```

## 步骤 4 — 训练（先 dry-run 再正式）

```bash
cd ~/lora-david
source ~/venvs/ml/bin/activate
mflux-train --config config.json --dry-run        # 期望输出：✅ Training config validated.
mflux-train --config config.json | tee train.log  # 正式开训
```
- 迭代数 = `num_epochs(60) × 图数(6) = 360`。
- M1 Max 实测 ~35–65 s/迭代（768px/4B），总计约 **3–4 小时**。
- 中途产物：`train/preview/0000NNN_*.png`（每 20 epoch 一张预览，肉眼看进度）、`train/checkpoints/0000NNN_checkpoint.zip`（含 LoRA 权重）。
- 后台跑法（关终端也不断）：`nohup mflux-train --config config.json > train.log 2>&1 &`，看进度 `tr '\r' '\n' < train.log | tail`。

## 步骤 5 — 用训出来的 LoRA 出图

```bash
source ~/venvs/ml/bin/activate
# 取最终/某个 checkpoint 里的 LoRA（zip 里是 .safetensors，可先解压取出）
mflux-generate-flux2 \
  --model /Users/jason/.omlx/models/FLUX.2-klein-4B-mflux-4bit \
  --base-model flux2-klein-4b \
  --lora-paths  ~/lora-david/train/<checkpoint里的lora>.safetensors \
  --lora-scales 1.0 \
  --steps 8 --guidance 1.0 --width 1280 --height 720 \
  --prompt "dvdcto, loose hand-drawn comic cartoon man, bucket hat, mirrored aviator sunglasses, khaki vest, light stubble, giving a thumbs up, white background, no text" \
  --output /tmp/david-lora-test.png
```
必带触发词 `dvdcto` + 画风词；`--lora-scales` 0.6–1.0 调强度；换 `--seed` 出不同姿势。

## 步骤 6 — 整条命令时间线（本次实际发生）

| # | 命令 | 结果 |
|---|---|---|
| 1 | `mflux-train --help` | 确认支持 `--base-model flux2-klein-4b` |
| 2 | `cat .../flux2/README.md` | 取 flux2 的 LoRA 层模板 |
| 3 | 6×`magick ... -crop` + `printf` | 生成数据集（坑：先误用写实图，换漫画图重做） |
| 4 | `mflux-train --config config.json --dry-run` | 第一次报 `Flux1 not supported` → 改 `model`/`model_path`（坑1） |
| 5 | `mflux-train --config config.json` | dry-run 通过 → 正式训练，出预览图 |

完整逐步过程见同目录 `train.log`，演变图见 `progression/`。

---

# 训练结果（2026-06-25 完成）

- **训练完成**：360/360 迭代，最终 loss ≈ 0.20（稳定）。耗时约 3.5 小时（M1 Max）。
- **最终 LoRA 权重**：`~/lora-david/lora/david-comic-lora.safetensors`（从 `train/checkpoints/0000360_checkpoint.zip` 的 `adapter.safetensors` 提取）。
- **验证**：用该 LoRA + 触发词 `dvdcto` 生成了**训练集里没有的全新姿势**（坐在笔记本前打字 / 竖大拇指），稳定复现出同一个 David（渔夫帽+墨镜+马甲+淡胡茬+线稿漫画风）。证明跨图角色一致性达成。见 `progression/result-newpose-*.png`。
- **已知瑕疵 & 调优方向**：
  - 训练裁图里残留了少量图解/文字碎片，导致出图偶尔带杂乱小方块/线条。→ 改进：裁图时只留纯白底的角色、彻底去掉图解文字。
  - 线稿偏潦草（因为训练样本就是松散速写风，符合预期）。想更干净可：`--lora-scales` 降到 0.7–0.8、或补几张更干净的样本再训。
  - 仍不会写字（扩散模型通病）→ 最终出图走 hybrid-panel，文字用 SVG 代码叠。

## 接入 hybrid-panel（最终管线）
在 `~/.claude/skills/hybrid-panel/panel_gen.py` 的出图命令加：
`--lora-paths ~/lora-david/lora/david-comic-lora.safetensors --lora-scales 0.9`，
prompt 带 `dvdcto`，即得：**角色一致(LoRA) + 文字精确(SVG叠字) + 零成本** 的漫画面板。
