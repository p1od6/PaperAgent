# PaperAgent

用中文读论文、比较方法、接着上文追问。点击回答中的引用，可以在右侧打开原始 PDF，查看高亮的依据；选中一段原文，还可以就这段话提问。

选中原文后点击“划线批注”，或点击回答引用旁的“存笔记”保存结论与依据。在阅读侧栏打开“本篇笔记”，可以编辑批注、跳回原文，也可以导出 Markdown。

## 启动网页

准备 Git、Python 3.11 或更新版本，以及 DeepSeek API Key。论文检索在本机运行，模型问答会使用 API 额度。

**macOS / Linux** 在终端运行下面三行。**Windows** 先在管理员 PowerShell 运行 `wsl --install -d Ubuntu-24.04`，按提示重启并打开 Ubuntu。在 Ubuntu 中运行 `sudo apt update && sudo apt install -y git python3 python3-venv`，再执行同样三行。

```bash
git clone https://github.com/DaoshanGui/PaperAgent.git
cd PaperAgent
python3 start.py
```

首次启动会安装依赖、提示输入密钥并打开网页。以后在项目目录运行 `python3 start.py` 即可，macOS 也可双击 `start.command`。网页地址是 [127.0.0.1:8000](http://127.0.0.1:8000)。使用时保持终端打开，按 `Ctrl+C` 停止。

## 导入论文并提问

1. 在“论文库”拖入 PDF、Markdown 或 TXT，点击“更新检索索引”。首次建索引需要联网下载模型。
2. 显示“已加入检索”后，在“问答空间”提问，例如“这篇论文是怎么做实验的？”，再问“哪一段支持这个结论？”
3. 想找更多文献时，开启“联网模式”，输入“从 arXiv 找两篇相关论文并导入”。

在左侧 **个人档案** 可以查看、修改或删除跨会话使用的回答偏好、身份背景、研究方向和当前研究问题。也可以在聊天里说“以后回答先给结论”或“我的研究方向是长对话记忆”。只想临时调整时，说“这次回答简短一点”。

填好“当前研究问题”并开启阅读关联提示后，阅读器会用已配置的模型检查正在看的原文。遇到相关段落时，展开“与当前研究问题的关联”，点击“定位原句”即可核对。

## 示例论文与终端

要试用项目提供的 [20 篇示例论文](corpus/selected_papers.md)，先完成一次网页启动，再在项目目录运行：

```bash
source .venvs/paperagent/bin/activate
python -m corpus.acquire_selected
python -m corpus.build_index --cache-dir .cache/models --device cpu --batch-size 8
python nano_claude.py --model deepseek-flash
```

试问“Self-RAG 的核心贡献是什么？”。输入 `/corpus` 检查索引状态，`/trace` 查看回答过程，`/help` 查看其他命令。示例库显示 `missing`、`incomplete` 或 `stale` 时，重新执行上面的下载和建索引命令。

## 评测与设计

50 道验证题上，混合检索加重排序的段落 Recall@5 为 **39.98%**。在固定论文证据的 220 轮问答中，优化后平均每轮 API Token 减少 **33.39%**。见[评测指南与指标说明](docs/evaluation.md)和[会话记忆设计](docs/memory.md)。
