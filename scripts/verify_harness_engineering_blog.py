import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
POST_REL = "_posts/2026-08-24-blog-harness-engineering-self-improvement.md"
POST = ROOT / POST_REL
SOURCE_URL = "https://lilianweng.github.io/posts/2026-07-04-harness/"
SOURCE_FAQ = "https://lilianweng.github.io/faq/"
ASSET_ROOT_REL = "assets/images/posts/harness-engineering-self-improvement"
ASSET_ROOT = ROOT / ASSET_ROOT_REL

EXPECTED = {
    "title": "面向自我改进的 Harness 工程",
    "date": "2026-08-24",
    "permalink": "/posts/2026-08-24-blog-harness-engineering-self-improvement/",
}

REQUIRED_TAGS = {
    "llm",
    "agent",
    "harness-engineering",
    "self-improvement",
    "ai-systems",
}

REQUIRED_HEADINGS = [
    "## Harness 设计模式",
    "### 模式一：工作流自动化",
    "### 模式二：将文件系统用作持久记忆",
    "### 模式三：子智能体与后台任务",
    "### 案例研究：Coding Agent Harness",
    "### Harness 层与核心智能，孰轻孰重？",
    "## Harness 优化",
    "### 上下文工程",
    "### 工作流设计",
    "### 自我改进的 Harness",
    "### 演化搜索",
    "### 与模型权重联合优化",
    "## 未来挑战",
    "## 引用方式",
    "## 附录：一些实用的 benchmark",
    "## 参考文献",
    "## 补充思考",
]

EXPECTED_IMAGES = [
    "openai-agent-loop.png",
    "coding-harness-loop.png",
    "ace.png",
    "mce.png",
    "meta-harness-outer-loop.png",
    "meta-harness.png",
    "ai-scientist.png",
    "autodata.png",
    "adas.png",
    "aflow.png",
    "aflow-exp.png",
    "STOP-algo.png",
    "STOP-patterns.png",
    "harness-update.png",
    "self-harness.png",
    "alphaevolve.png",
    "alphaevolve-plot.png",
    "SIA.png",
]


def require(condition, message):
    if not condition:
        raise SystemExit(message)


require(POST.exists(), f"missing post: {POST_REL}")
source = POST.read_text(encoding="utf-8")
front_match = re.match(r"\A---\s*\n(?P<front>.*?)\n---\s*\n", source, re.DOTALL)
require(front_match is not None, "post must start with valid front matter")
front = front_match.group("front")
body = source[front_match.end():]


def front_value(key):
    match = re.search(rf"(?m)^{re.escape(key)}:\s*(.*?)\s*$", front)
    require(match is not None, f"front matter missing {key}")
    return match.group(1).strip().strip("\"'")


for key, expected in EXPECTED.items():
    require(front_value(key) == expected, f"front matter {key} must be {expected}")

require(front_value("sourceurl") == SOURCE_URL, "front matter sourceurl must point to the original post")

tags_match = re.search(r"(?ms)^tags:\s*\n(?P<tags>(?:\s+-\s+[^\n]+\n?)+)", front)
require(tags_match is not None, "front matter must contain a tag list")
tags = {
    tag.strip().strip("\"'")
    for tag in re.findall(r"(?m)^\s+-\s+(.+?)\s*$", tags_match.group("tags"))
}
require(tags == REQUIRED_TAGS, f"tags must equal {sorted(REQUIRED_TAGS)}")

for heading in REQUIRED_HEADINGS:
    require(heading in body, f"missing heading: {heading}")

require(len(source) >= 24000, "faithful translation must contain at least 24000 characters")
require(SOURCE_URL in body[:1200], "the original post link must be prominent at the top")
require(body.count(SOURCE_URL) >= 2, "original source URL must appear at the top and in the citation")
require(SOURCE_FAQ in body[:1800], "the translation notice must link the author's translation FAQ")
require("本文按原文顺序整理" in body[:1200], "post must briefly explain how the source is presented")
require("本地待发布稿" not in body, "published article still shows a draft notice")
require("Lilian Weng" in body[:600], "post must identify Lilian Weng at the top")
for forbidden in ["Lilian Weng 原文忠实翻译与分析", "原文忠实翻译", "忠实翻译与分析", "非官方中文逐段译文"]:
    require(forbidden not in source, f"post must not use promotional translation label: {forbidden}")
require("```mermaid" not in body, "faithful translation must use the original figures instead of replacement diagrams")

image_refs = re.findall(
    rf"!\[[^\]]*\]\(/({re.escape(ASSET_ROOT_REL)}/[^)]+\.png)\)",
    body,
)
require(len(image_refs) == len(EXPECTED_IMAGES), "post must embed exactly 18 original figures")
require(len(set(image_refs)) == len(EXPECTED_IMAGES), "every original figure must be embedded once")
for image_name in EXPECTED_IMAGES:
    path = ASSET_ROOT / image_name
    require(path.exists(), f"missing original figure asset: {path.relative_to(ROOT)}")
    require(path.stat().st_size > 1000, f"figure asset is unexpectedly small: {path.relative_to(ROOT)}")
    rel = f"{ASSET_ROOT_REL}/{image_name}"
    require(rel in image_refs, f"post must embed original figure: {image_name}")

require("| 工具组 | 工具定义 |" in body, "post must preserve the coding-agent tool table")
require("| 文件系统 |" in body and "| 智能体委派 |" in body, "tool table must preserve all endpoint rows")
require("c_s^*=\\arg\\max" in body, "post must preserve the MCE bi-level optimization equation")
require("\\hat{u}(I)" in body and "I_t=I_{t-1}" in body, "post must preserve the STOP equations")
require("@article{weng2026harness" in body, "post must preserve the original BibTeX citation")

reference_section = body.split("## 参考文献", 1)[1].split("## 补充思考", 1)[0]
reference_ids = set(re.findall(r"(?m)^\s*(\d+)\.\s", reference_section))
require(reference_ids == {str(i) for i in range(1, 40)}, "post must preserve all 39 numbered references")
require(body.index("## 补充思考") > body.index("## 参考文献"), "additional thoughts must follow the source material")
require("以下为我的补充思考，不属于原文内容" in body.split("## 补充思考", 1)[1][:300], "source boundary must be explicit")

print("Harness engineering faithful translation verification passed")
