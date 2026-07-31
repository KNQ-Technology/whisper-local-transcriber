# 本地 Whisper 音频转写项目交接文档

## 1. 文档说明

本文档用于说明 `whisper_local_transcriber` 项目的用途、运行环境、执行方式、输出格式和维护方法，方便后续接手本地音频转写任务。

本项目主要用于将中文体育节目或比赛解说音频转写为带时间信息的文本，供后续内容整理和分析使用。

## 2. 项目概况

项目入口是 [`解说提取_足球.py`](解说提取_足球.py)，核心能力包括：

- 使用本地 `faster-whisper` 模型进行音频转写
- 支持中文音频识别
- 输出带毫秒级起止时间的分段文本
- 使用体育专有名词词典进行转写结果纠错
- 通过快速模型扫描当前音频中的专有名词
- 将筛选出的词语作为主模型的 hotwords
- 输出完整文本、时间明细和转写审计记录

当前项目是本地脚本，不是 Web 服务，也没有独立的前端界面。音频文件需要提前保存在本地，运行命令直接处理指定的音频路径。

## 3. 项目文件

```text
whisper_local_transcriber/
├── 解说提取_足球.py                         # 主程序和全部转写逻辑
├── whisper_terms.json                       # 专有名词纠错词典和体育词库
├── test_local_transcription.py              # 单元测试
├── .gitignore                                # GitHub 上传忽略规则
├── trans_output/                            # 转写结果和运行日志
├── *.stdout.log / *.stderr.log              # 历史运行日志
└── WHISPER_LOCAL_TRANSCRIBER_HANDOVER.md    # 本交接文档
```

### 3.1 主程序

[`解说提取_足球.py`](解说提取_足球.py) 负责：

1. 读取命令行参数和环境变量。
2. 加载 `faster-whisper` 模型。
3. 读取音频并生成带时间戳的分段文本。
4. 加载专有名词词典和本期词库。
5. 对识别结果执行词典纠错。
6. 保存全文、明细和精修记录。

### 3.2 专有名词词典

[`whisper_terms.json`](whisper_terms.json) 包含两部分：

- `terms`：错误识别结果到正确写法的映射，例如人名、球队名、教练名和战术术语
- `vocabulary`：用于 hotwords 筛选的体育词汇和专有名词

如果转写结果中出现稳定的专有名词错误，应优先在该文件中增加纠错映射，而不是直接修改主程序。

### 3.3 输出目录

`trans_output/` 保存历史转写结果、审计记录和运行日志。正式使用时建议按音频或任务建立单独输出目录，避免与历史结果混在一起。

## 4. 运行环境

当前已验证环境：

| 项目 | 当前版本或配置 |
| --- | --- |
| 操作系统 | Windows |
| Python | 3.13.9 |
| `faster-whisper` | 1.2.1 |
| `ctranslate2` | 4.8.1 |
| 默认语言 | `zh` |
| 默认设备 | `cuda` |
| 默认计算类型 | `int8_float16` |
| 主模型 | `large-v3` |
| 快速扫描模型 | `large-v3-turbo` |

项目当前没有 `requirements.txt`，因此接手时需要单独确认依赖是否已经安装。至少需要：

```powershell
python -m pip install faster-whisper
```

## 5. 从拿到项目到完成部署

### 5.1 解压项目

进入项目目录：

```powershell
cd D:\whisper_local_transcriber
```

### 5.2 确认 Python 环境

```powershell
python --version
python -m pip --version
```

如果 `python` 命令不可用，需要先安装 Python，并确保安装时勾选加入 PATH。

### 5.3 安装运行依赖

```powershell
python -m pip install --upgrade pip
python -m pip install faster-whisper
```

安装完成后可以确认核心依赖：

```powershell
python -c "import faster_whisper; print('faster-whisper is ready')"
```

### 5.4 获取模型

项目默认使用两个模型：

- `large-v3`：完整音频主转写模型
- `large-v3-turbo`：两阶段流程中的快速扫描模型

联网的目标机器可以将模型下载到项目的 `models/` 目录：

```powershell
New-Item -ItemType Directory -Force .\models | Out-Null
python -c "from faster_whisper.utils import download_model; print(download_model('large-v3', output_dir=r'.\models\large-v3'))"
python -c "from faster_whisper.utils import download_model; print(download_model('large-v3-turbo', output_dir=r'.\models\large-v3-turbo'))"
```

下载完成后，目录结构应类似：

```text
whisper_local_transcriber/
├── models/
│   ├── large-v3/
│   │   ├── config.json
│   │   ├── model.bin
│   │   ├── tokenizer.json
│   │   └── vocabulary.json 或 vocabulary.txt
│   └── large-v3-turbo/
│       ├── config.json
│       ├── model.bin
│       ├── tokenizer.json
│       └── vocabulary.json 或 vocabulary.txt
```

也可以在联网机器上下载 `models/`，再将该目录单独复制到离线目标机器。

### 5.5 验证本地模型

```powershell
python -c "from faster_whisper import WhisperModel; WhisperModel(r'.\models\large-v3', device='cpu', compute_type='int8', local_files_only=True); print('large-v3 is ready')"
python -c "from faster_whisper import WhisperModel; WhisperModel(r'.\models\large-v3-turbo', device='cpu', compute_type='int8', local_files_only=True); print('large-v3-turbo is ready')"
```

如果目标机器使用 GPU，可以将验证命令中的 `device='cpu'` 改为 `device='cuda'`。

### 5.6 执行短音频验证

```powershell
python "解说提取_足球.py" `
  --audio "D:\audio\sample.mp3" `
  --output-dir ".\trans_output\smoke_test" `
  --model ".\models\large-v3" `
  --fast-model ".\models\large-v3-turbo"
```

确认生成 `*_全文.txt`、`*_明细.txt` 和 `*_精修记录.json` 后，才认为部署完成。

### 5.7 离线部署

离线部署包需要包含源码、`whisper_terms.json`、测试文件、交接文档和本地 `models/` 目录。运行时使用本地模型路径：

```powershell
python "解说提取_足球.py" `
  --audio "D:\audio\commentary.mp3" `
  --output-dir ".\trans_output" `
  --model ".\models\large-v3" `
  --fast-model ".\models\large-v3-turbo"
```

如果使用 `--single-pass`，只需要准备 `large-v3`。模型文件通常是数 GB 级，建议作为单独的模型压缩包交付，不要和普通源码包混在一起。

CUDA 运行时由脚本自动查找 Python 环境下的以下目录：

```text
nvidia/cublas/bin
nvidia/cudnn/bin
nvidia/cuda_nvrtc/bin
```

如果使用 GPU 时加载模型失败，需要先检查 NVIDIA 驱动、CUDA 运行库和当前 Python 环境是否匹配。

## 6. 音频转写流程

默认情况下，脚本执行两阶段流程：

```text
音频文件
    -> large-v3-turbo 快速扫描
    -> 根据扫描文本筛选本期专有名词
    -> large-v3 对完整音频进行主转写
    -> 使用本期词库作为 hotwords
    -> 应用 whisper_terms.json 中的纠错映射
    -> 保存全文、带时间明细和精修记录
```

需要注意：当前命令行流程中，第二阶段是对完整音频重新转写，并没有使用窗口覆盖替换首轮结果。代码和测试中保留了低置信度窗口相关逻辑，但当前 `main()` 流程不会按窗口执行局部精修。

## 7. 基本使用方法

### 7.1 进入项目目录

```powershell
cd C:\Users\14899\Documents\whisper_local_transcriber
```

### 7.2 使用 GPU 执行两阶段转写

建议显式指定输入和输出路径：

```powershell
python "解说提取_足球.py" `
  --audio "D:\audio\nba_commentary.mp3" `
  --output-dir "C:\Users\14899\Documents\whisper_local_transcriber\trans_output"
```

默认参数为：

- 主模型：`large-v3`
- 快速扫描模型：`large-v3-turbo`
- 设备：`cuda`
- 计算类型：`int8_float16`
- 语言：`zh`
- 词典：项目目录下的 `whisper_terms.json`

### 7.3 使用 CPU 执行转写

如果当前机器没有可用 GPU，可以指定 CPU：

```powershell
python "解说提取_足球.py" `
  --audio "D:\audio\nba_commentary.mp3" `
  --output-dir "C:\Users\14899\Documents\whisper_local_transcriber\trans_output" `
  --device cpu `
  --compute-type int8
```

CPU 模式通常会明显慢于 GPU 模式，长音频运行前应确认处理时间和磁盘空间。

### 7.4 单阶段转写

如果只需要使用主模型完整转写，不进行 `large-v3-turbo` 词库扫描：

```powershell
python "解说提取_足球.py" `
  --audio "D:\audio\nba_commentary.mp3" `
  --single-pass
```

单阶段模式仍然会加载 `whisper_terms.json`，并在转写完成后执行词典纠错，但不会执行快速模型扫描。

## 8. 命令行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--audio` | 当前脚本中的默认音频路径 | 本地音频文件路径 |
| `--output-dir` | 项目目录下的 `trans_output` | 输出目录 |
| `--model` | `large-v3` | 完整主文本模型 |
| `--fast-model` | `large-v3-turbo` | 两阶段流程中的快速扫描模型 |
| `--device` | `cuda` | `cuda` 或 `cpu` |
| `--compute-type` | `int8_float16` | CTranslate2 计算类型 |
| `--language` | `zh` | 音频语言代码 |
| `--terms` | `whisper_terms.json` | 专有名词纠错词典路径 |
| `--vocab` | 空 | 可选的本期词库 JSON 路径 |
| `--max-hotwords` | `20` | 单次最多使用的动态专名数量 |
| `--term-similarity` | `0.75` | 专有名词近似匹配阈值 |
| `--single-pass` | 未开启 | 跳过快速模型扫描 |

`--low-logprob` 和 `--refine-padding-ms` 是为旧流程保留的兼容参数，当前流程不会按低置信度窗口执行局部覆盖精修。

## 9. 音频路径注意事项

脚本中的默认音频路径是：

```text
C:\Users\14899\Downloads\football_audio_public\尼克斯马刺G1中文解说.mp3
```

该路径只适用于原开发环境，接手后不应依赖默认值。运行时建议始终显式传入 `--audio`。

支持的具体音频格式取决于 `faster-whisper` 底层解码环境。常用格式包括：

- `.mp3`
- `.wav`
- `.m4a`
- `.mp4`

如果某个音频无法读取，应先确认文件本身可播放，并检查本机音频解码依赖。

## 10. 输出文件说明

假设输入文件名为 `nba_commentary.mp3`，脚本会生成类似以下文件：

```text
nba_commentary_local_abc123456789_全文.txt
nba_commentary_local_abc123456789_明细.txt
nba_commentary_local_abc123456789_精修记录.json
```

### 10.1 全文文件

`_全文.txt` 包含：

- 原音频文件名
- 音频总时长，单位为毫秒
- 拼接后的完整转写文本

中文文本默认不在分段之间添加空格。

### 10.2 明细文件

`_明细.txt` 按转写分段保存内容，格式类似：

```text
说话人Unknown | 11700ms-15160ms | 欢迎大家来到今天的足球第一视角
```

字段包括：

- 说话人
- 起始时间
- 结束时间
- 当前分段文本

当前项目没有真正执行说话人分离，所有分段默认标记为 `Unknown`。解说员分工和互动需要在转写结果基础上继续人工或下游分析。

### 10.3 精修记录文件

`_精修记录.json` 用于记录本次转写的处理信息，主要包括：

- `episode_vocabulary`：本期筛选出的动态词库
- `refinement_windows`：精修窗口记录，当前流程通常为空
- `refinement_records`：窗口精修记录，当前流程不执行窗口覆盖
- `dictionary_changes`：词典纠错及出现次数
- `workflow`：扫描模型、主模型和主流程信息

## 11. 词典维护方法

### 11.1 增加固定纠错

在 `whisper_terms.json` 的 `terms` 对象中增加“错误识别结果 -> 正确写法”：

```json
{
  "terms": {
    "错误名称": "正确名称"
  }
}
```

程序会在保持时间戳不变的情况下，对转写文本执行替换，并将替换次数记录到 `_精修记录.json`。

### 11.2 增加体育术语

可以将新的战术表达、球员姓名、球队名称或赛事名称添加到 `vocabulary` 数组中。两阶段流程会根据快速扫描文本，从总词库中筛选本期最相关的词语，再传给主模型。

### 11.3 词典维护注意事项

- 错误词应尽量写完整，避免短词替换误伤其他词语。
- 程序会优先处理较长的错误词。
- 修改后应检查输出文本，确认替换没有引入新的语义错误。
- 人名、球队名和战术术语建议保留统一写法。

## 12. 测试

在项目目录执行：

```powershell
python -m unittest -v
```

当前测试结果：

```text
Ran 20 tests
OK
```

测试主要覆盖：

- 全文和时间明细输出
- CUDA 运行库目录查找
- 两阶段词库筛选流程
- hotwords 构建
- 词典纠错
- 精修审计记录
- 输出文件保存

测试不会执行真实的大模型音频转写，因此测试通过不代表当前机器一定能够成功处理长音频。接手后建议使用一段短音频做一次真实运行验证。

## 13. 常见问题排查

### 13.1 找不到音频

错误通常来自默认路径不存在。运行时显式指定：

```powershell
--audio "实际音频文件路径"
```

### 13.2 未安装 `faster-whisper`

执行：

```powershell
python -m pip install faster-whisper
```

并确认安装到了当前运行脚本所使用的 Python 环境。

### 13.3 CUDA 模型加载失败

按以下顺序检查：

1. 是否有可用的 NVIDIA GPU。
2. NVIDIA 驱动是否正常。
3. `faster-whisper` 和 `ctranslate2` 是否安装在当前 Python 环境。
4. Python 环境下的 CUDA DLL 目录是否存在。
5. 尝试使用 CPU 模式确认脚本逻辑是否正常：

```powershell
--device cpu --compute-type int8
```

### 13.4 转写速度过慢或显存不足

可以尝试：

- 使用 `--single-pass` 减少一次模型扫描
- 使用较小的模型
- 使用 CPU 的 `int8` 模式
- 将长音频拆分后分别转写

调整模型后应重新检查人名、球队名和战术术语的识别质量。

### 13.5 专有名词识别错误

优先执行以下处理：

1. 查看 `_精修记录.json` 中的 `dictionary_changes`。
2. 将稳定出现的错误写法加入 `whisper_terms.json`。
3. 重新转写并检查全文和明细文件。

## 14. 交接范围与已知限制

当前可交接内容：

- 本地音频输入
- GPU 或 CPU 转写
- 中文带时间戳文本输出
- 两阶段词库筛选流程
- 体育专有名词纠错
- 全文、明细和 JSON 审计文件输出
- 单元测试和基础问题排查

当前限制：

- 项目没有独立依赖锁定文件，环境需要手动确认
- 模型文件默认不随源码交付；联网时可以自动下载，离线部署需要单独交付本地模型目录
- 默认音频路径绑定原开发机器，不适合直接复用
- 没有说话人分离，输出中的说话人均为 `Unknown`
- 当前 CLI 不执行低置信度窗口的局部精修
- 长音频处理时间和显存占用取决于模型、设备和音频长度
- 转写结果仍需要人工抽查，尤其是人名、球队名、比分和战术术语

## 15. 交接清单

- [ ] 确认接手机器上的 Python 环境
- [ ] 安装并确认 `faster-whisper`
- [ ] 获取并确认 `large-v3` 模型
- [ ] 如果使用两阶段流程，获取并确认 `large-v3-turbo` 模型
- [ ] 确认 GPU/CUDA 环境，或确认 CPU 模式可运行
- [ ] 使用短音频完成一次真实转写验证
- [ ] 确认 `--audio` 和 `--output-dir` 使用绝对路径
- [ ] 检查全文、明细和精修记录是否生成
- [ ] 了解 `whisper_terms.json` 的纠错词典和词库结构
- [ ] 执行 20 项单元测试
- [ ] 对最终转写结果抽查人名、球队名、比分和术语
