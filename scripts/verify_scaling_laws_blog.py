import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
POST_REL = "_posts/2026-08-24-blog-scaling-laws-carefully.md"
POST = ROOT / POST_REL
SOURCE_URL = "https://lilianweng.github.io/posts/2026-06-24-scaling-laws/"
SOURCE_FAQ = "https://lilianweng.github.io/faq/"
ASSET_ROOT_REL = "assets/images/posts/scaling-laws-carefully"
ASSET_ROOT = ROOT / ASSET_ROOT_REL

EXPECTED = {
    "title": "Scaling Laws：谨慎解读",
    "date": "2026-08-24",
    "permalink": "/posts/2026-08-24-blog-scaling-laws-carefully/",
}

REQUIRED_TAGS = {
    "llm",
    "scaling-laws",
    "pretraining",
    "machine-learning",
    "compute",
}

REQUIRED_HEADINGS = [
    "## 早期探索：机器学习损失的可预测性",
    "## 数据无限区间的 Scaling Laws",
    "### Kaplan 等人的 Scaling Laws",
    "### Chinchilla Scaling Laws",
    "#### 方法一：固定模型规模，改变 token 预算",
    "#### 方法二：IsoFLOP 曲线",
    "#### 方法三：参数化拟合",
    "### 调和 Kaplan 与 Chinchilla",
    "### 为什么是幂律？",
    "## 数据受限区间的 Scaling Laws",
    "## 现实中拟合 Scaling Laws 的棘手之处",
    "### 玩具模拟",
    "## 引用方式",
    "## 参考文献",
    "## 补充思考",
]

EXPECTED_IMAGES = [
    "hestness-1.png",
    "hestness-2.png",
    "rosenfeld-1.png",
    "rosenfeld-2.png",
    "kaplan-1.png",
    "kaplan-2.png",
    "animal.png",
    "chinchilla-1.png",
    "chinchilla-2.png",
    "chinchilla-3.png",
    "chinchilla-4.png",
    "pearce-1.png",
    "hernandez-1.png",
    "muennighoff-1.png",
    "lovelace-1.png",
    "lovelace-2.png",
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

require(len(source) >= 22000, "the Chinese article must contain the complete source material")
require(SOURCE_URL in body[:1200], "the original post link must be prominent at the top")
require(body.count(SOURCE_URL) >= 2, "original source URL must appear at the top and in the citation")
require(SOURCE_FAQ in body[:1800], "the translation notice must link the author's translation FAQ")
require("本文按原文顺序整理" in body[:1200], "post must briefly explain how the source is presented")
require("本地待发布稿" not in body, "published article still shows a draft notice")
require("Lilian Weng" in body[:600], "post must identify Lilian Weng at the top")
for forbidden in ["Lilian Weng 原文忠实翻译与分析", "原文忠实翻译", "忠实翻译与分析", "非官方中文逐段译文"]:
    require(forbidden not in source, f"post must not use unwanted translation label: {forbidden}")

image_refs = re.findall(
    rf"!\[[^\]]*\]\(/({re.escape(ASSET_ROOT_REL)}/[^)]+\.png)\)",
    body,
)
require(len(image_refs) == len(EXPECTED_IMAGES), "post must embed exactly 16 source figures")
require(len(set(image_refs)) == len(EXPECTED_IMAGES), "every source figure must be embedded once")
for image_name in EXPECTED_IMAGES:
    path = ASSET_ROOT / image_name
    require(path.exists(), f"missing source figure asset: {path.relative_to(ROOT)}")
    require(path.stat().st_size > 1000, f"figure asset is unexpectedly small: {path.relative_to(ROOT)}")
    rel = f"{ASSET_ROOT_REL}/{image_name}"
    require(rel in image_refs, f"post must embed source figure: {image_name}")

require("| 符号 | 含义 |" in body, "post must preserve the notation table")
require("| $N$ |" in body and "| $\\epsilon$ |" in body, "notation table must preserve every row")
require("\\hat{L}(N,D)" in body, "post must preserve the Kaplan equation")
require("\\text{Huber}_\\delta" in body, "post must preserve the Chinchilla fitting equation")
require("P \\cdot R_D^\\delta" in body, "post must preserve the data-limited overfitting penalty")
require("482.01 \\cdot N^{-0.3478}" in body, "post must preserve the toy-simulation ground truth")
require("@article{weng2026scaling" in body, "post must preserve the original BibTeX citation")

reference_section = body.split("## 参考文献", 1)[1].split("## 补充思考", 1)[0]
reference_ids = set(re.findall(r"(?m)^\s*(\d+)\.\s", reference_section))
require(reference_ids == {str(i) for i in range(1, 16)}, "post must preserve all 15 numbered references")
require(body.index("## 补充思考") > body.index("## 参考文献"), "additional thoughts must follow the source material")
require("以下为我的补充思考，不属于原文内容" in body.split("## 补充思考", 1)[1][:300], "source boundary must be explicit")

print("Scaling Laws blog verification passed")
