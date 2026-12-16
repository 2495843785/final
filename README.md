# NumPy OpenCLIP 图文双向检索

本项目是《Python程序设计》课程的 OpenCLIP ViT-B/32 实验。程序加载课程提供的模型权重，用 NumPy 执行图像和文本 Transformer 的前向计算。输入一句描述可以从图库中找图，输入一张图片可以在候选文字中匹配描述和标题。

完成版补齐了 TODO-01 至 TODO-09 的 45 处计算，覆盖图像分块、多头注意力、Transformer 残差块、EOT 池化、余弦相似度和对称对比损失。在随包提供的演示图库中，以文搜图和以图搜文各通过 5 个案例。代码地址在实验报告正文末处

## 安装与运行

### 1. 准备环境

在含有 [test.py](test.py) 的项目根目录打开 PowerShell 或终端。项目的模型计算使用 NumPy，图片读取、尺寸调整及裁剪使用 Pillow，分词和文件读写使用 Python 标准库。

```powershell
python --version
python -m pip install numpy Pillow
```

本项目在 Windows 64 位、Python 3.14.0、NumPy 2.5.5 和 Pillow 12.3.0 环境通过验收。

### 2. 放置课程权重

将课程提供的 `openclip.npz` 放在 [clip.py](clip.py) 和 [test.py](test.py) 的同一目录。默认加载逻辑按 `clip.py` 的位置查找权重。这个文件约 613 MB，包含图文模型参数、元数据和 BPE 合并规则，需要单独放入解压后的项目。

在项目根目录运行以下命令。两个检查均返回 `True` 时，可以继续运行验收。

```powershell
Test-Path -LiteralPath '.\test.py'
Test-Path -LiteralPath '.\openclip.npz'
```

### 3. 跑一次项目验收

```powershell
python test.py --check
```

脚本会加载权重和 10 组演示图文，计算自己的特征，并用 `demo_data/reference.npz` 中的教师参考结果核对代码。验收完成后可看到以下输出。

```text
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921942248535493e-05
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

首次启动需要读取权重并建立演示图库特征。本机实测初始化约 15 秒，耗时随机器与文件缓存而变化。后续交互查询会复用已建立的图库特征。

## 双向检索怎么用

### 交互模式

```powershell
python test.py
```

出现 `你 >` 后，输入 `a person riding a bicycle` 会返回图库中相似度最高的图片路径。粘贴本机有效的图片文件路径，会返回相似度最高的 `caption` 和 `headline`。也可以用 `text:` 或 `image:` 前缀指定查询方向。输入 `q` 结束。

### 单次查询与导出

以下命令分别演示文本查询和图片查询。图片路径相对于项目根目录。

```powershell
python test.py --text "a person riding a bicycle"
python test.py --image "demo_data/images/n24_0001e992-dc11-5150-88f8-950f63d314c1.jpg"
```

实测文本查询返回 `n24_03abf0c4-9202-55fc-abf2-2e2f3427b322.jpg`，上面的图片查询返回标题 *Celebrating America, Scoop by Frosty Scoop*。两条查询都在随包演示图库上运行。

需要保留检索结果时，可加入 `--output`。程序会在指定目录下按查询方向分别建立 `text` 或 `image` 子目录。

```powershell
python test.py --text "a person riding a bicycle" --output results
```

| 导出文件 | 内容 |
| --- | --- |
| `results/text/01.jpg` | 排在首位的结果所对应的图片 |
| `results/text/01.txt` | 对应描述和标题 |
| `results/text/results.json` | 得分、文章 ID、图片路径、描述、标题与文章来源网址 |

## 项目文件

| 文件 | 职责 |
| --- | --- |
| [preprocess_image.py](preprocess_image.py) | 图像缩放、中心裁剪、通道归一化与张量布局 |
| [preprocess_text.py](preprocess_text.py) | 文本清理、字节级 BPE、特殊标记、截断与填充 |
| [image_encoder.py](image_encoder.py) | 图像分块、通用注意力、Transformer 残差块和图像编码 |
| [text_encoder.py](text_encoder.py) | 因果文本 Transformer、EOT 池化及文本向量投影 |
| [clip.py](clip.py) | 权重加载、图文编码入口、余弦相似度、排序和对比损失 |
| [test.py](test.py) | 教师参考验收、演示图库以及命令行和交互查询 |
| [demo_data/cases.json](demo_data/cases.json) | 十组演示图文、查询方向和预期文章 ID |
| [demo_data/reference.npz](demo_data/reference.npz) | 教师提供的词元 ID 和独立 FP32 参考向量 |
| [demo_data/images/](demo_data/images/) | 演示图库中的十张本地图片 |
| [data.csv](data.csv) | 两万条原始图片记录与相应的文字及来源信息 |

## 实现原理

图像和文本编码器分别输出 512 维单位向量。程序将 N 张图片的向量组织为 `[N, 512]`，将 M 条文本的向量组织为 `[M, 512]`，再用 `images @ texts.T` 得到 `[N, M]` 的余弦得分。以文搜图取对应的一列，以图搜文取对应的一行，最后按得分从高到低排列候选。下表中的 B 表示一批待编码的图片或文本的数量。

```mermaid
flowchart TD
    I["图片"] --> V["视觉编码器"]
    T["文字"] --> L["文本编码器"]
    V -->|512 维图像向量| S["计算余弦相似度矩阵"]
    L -->|512 维文本向量| S
    S --> R["按查询方向排序"]
```

| 阶段 | 核心处理 | 输出形状 |
| --- | --- | --- |
| 图像预处理 | 将 RGB 图片缩放并中心裁剪到 224×224，按通道归一化 | `[B, 3, 224, 224]` |
| 视觉词元构造 | 切分 49 个 32×32 的小块，展平和投影后加入 CLS 与位置向量 | `[B, 50, 768]` |
| 视觉编码 | 通过 12 层视觉 Transformer，提取 CLS 并投影、归一化 | `[B, 512]` |
| 文本预处理 | 使用 BPE 生成 ID，加入起始与结束标记，截断或填充至 77 位 | `[B, 77]` |
| 文本编码 | 通过 12 层因果文本 Transformer，提取首个 EOT 并投影、归一化 | `[B, 512]` |

在多头注意力中，图像侧使用 12 个头，文本侧使用 8 个头，每个头的宽度为 64。注意力采用按行减最大值的 softmax；文本侧通过因果掩码限制每个位置只能访问自身和之前的词元。每个 Transformer 块先运行归一化和注意力，再运行归一化与前馈网络，两个分支各自带有残差连接。

对比损失以同下标的图文作为正确配对。程序用模型的温度系数缩放余弦得分，分别计算以图搜文和以文搜图的交叉熵，再求两者的平均值。普通检索直接使用余弦得分排序。

### 九项练习与代码位置

| 练习 | 方法 | 实现要点 |
| --- | --- | --- |
| TODO-01 | `ImageEncoder.patchify` | 分离图像网格轴和块内像素轴，按行优先生成 49 个小块 |
| TODO-02 | `MultiHeadAttention.split_heads` | 将特征宽度拆成多个头，并调整头轴与序列轴的位置 |
| TODO-03 | `MultiHeadAttention.__call__` | 计算 Q/K/V、缩放注意力、稳定 softmax 和输出投影 |
| TODO-04 | `TransformerBlock.__call__` | 连接预归一化、注意力、前馈网络和两次残差相加 |
| TODO-05 | `ImageEncoder.embed` | 投影图像小块、拼接 CLS 并叠加位置向量 |
| TODO-06 | `ImageEncoder.__call__` | 执行视觉 Transformer，从 CLS 得到归一化图像向量 |
| TODO-07 | `TextEncoder.__call__` | 执行因果注意力，从首个 EOT 得到归一化文本向量 |
| TODO-08 | `CLIP.similarity` | 用矩阵乘法计算图文余弦得分 |
| TODO-09 | `CLIP.contrastive_loss` | 缩放得分并计算两个方向的交叉熵 |

### 在 Python 代码中调用

在项目根目录创建自己的脚本时，可以复用 `CLIP` 编码接口。下例使用一张图片和两条文本，得到一个 `(1, 2)` 的得分矩阵。

```python
from pathlib import Path

from clip import CLIP

model = CLIP()
image = Path("demo_data/images/n24_0001e992-dc11-5150-88f8-950f63d314c1.jpg")
image_features = model.encode_image(image)
text_features = model.encode_text(["a person riding a bicycle", "a photo of ice cream"])
scores = model.similarity(image_features, text_features)
print(scores.shape)
print(model.rank(scores[0]))
```

## 测试结果

`python test.py --check` 会核对词元序列、两路编码结果、对比损失和候选排序。向量检查采用相对容差 `5e-4`、绝对容差 `5e-5`。检索案例以首位候选的文章 ID 是否匹配预期 ID 为准。

| 检查项目 | 实测结果 |
| --- | --- |
| 分词结果 | 10 条文本的全部词元 ID 与教师参考一致 |
| 图像向量 | 最大绝对误差约 `4.13e-7` |
| 文本向量 | 最大绝对误差约 `2.76e-7` |
| 对称对比损失 | 约 `1.29e-5`，有限且非负 |
| 以文搜图 | 5/5 |
| 以图搜文 | 5/5 |

这些结果对应课程选定的 10 个演示案例。全库检索性能需要使用更大图库和独立查询集另行测量。

## 演示数据与两万条全库模式

`demo_data/` 保存可直接运行的演示图片、图文配对和教师参考。`data.csv` 列出 20,000 条图片记录，包括 `article_id`、`image_url`、`image_path`、`headline`、`caption` 和 `image_sha256` 等字段，可用于识别图片、对应描述和检查已恢复的文件。

默认检索在演示图库运行。要切换到全库模式，应先取得课程提供的完整图片、全库候选清单和教师预计算特征。下表的路径均相对于**项目根目录的上一级**。

| 全库材料 | 说明 |
| --- | --- |
| `datasets/sources.csv` | 候选清单，包含文章 ID、标题、描述及图片相对路径 |
| `datasets/` | 存放清单中 `image_path` 对应的实际图片 |
| `openclip_teacher/runs/current/gallery.npz` | 包含 `image_embeddings` 和 `text_embeddings`，两组向量的顺序须与候选清单一致 |

完整材料配置好后，可以在原项目目录运行全库查询。

```powershell
python test.py --full-gallery --text "a person riding a bicycle"
```

## 常见问题

| 现象 | 处理方法 |
| --- | --- |
| 找不到 `test.py` | 在含有 `test.py` 的项目根目录打开终端，再运行命令。 |
| 找不到 `openclip.npz` | 检查权重是否已经解压，文件名是否准确，以及它是否与 `clip.py` 同目录。 |
| 提示缺少 `numpy` 或 `PIL` | 在运行脚本的同一个终端执行 `python -m pip install numpy Pillow`。 |
| 输入图片路径却返回文本查询结果 | 检查路径是否存在，也可在交互提示下使用 `image:` 指定查询方向。 |
| 全库模式报清单或向量文件缺失 | 先用默认的 10 项图库验证代码，再按全库材料表补齐对应路径。 |

## 课程材料

本实现基于课程提供的 NumPy OpenCLIP 学生实验框架、微调权重和教师参考数据。提交仓库时，将 `README.md` 和源码放在同一层，并保留 `demo_data/` 供老师运行演示与验收。
