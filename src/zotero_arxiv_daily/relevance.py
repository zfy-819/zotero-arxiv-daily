import json

from loguru import logger
from tqdm import tqdm

PROMPT = """你是学术文献筛选助手。研究者的研究兴趣如下：
{interest}

请判断下面这篇新论文是否属于该研究兴趣范围。

标题：{title}
摘要：{abstract}

判定规则：
- 相关：涉及内容平台、创作者与消费者之间的策略互动，包括创作者供给、消费者异质性、冲动消费、定价与溢价、Hotelling 或其他空间竞争模型，以及 GenAI 对内容生产、推荐、质量和市场结构的影响。
- 低相关：仅研究图像识别、目标检测、视频生成技术、机器人控制、硬件部署、纯语言模型训练技巧，且没有平台、市场、创作者或消费者行为含义。

只输出一行 JSON，不要输出任何其他文字：{{"relevant": true 或 false, "reason": "不超过15字"}}
"""


def filter_by_interest(papers, client, config):
    """用 LLM 判断候选论文是否落在研究兴趣范围内，返回保留的论文列表。"""
    interest = config.executor.get("interest")
    if not interest:
        return papers
    kept = []
    for p in tqdm(papers, desc="relevance filter"):
        try:
            resp = client.chat.completions.create(
                model=config.llm.generation_kwargs.model,
                messages=[{"role": "user", "content": PROMPT.format(
                    interest=interest,
                    title=p.title,
                    abstract=p.abstract[:3000],
                )}],
                temperature=0,
                max_tokens=120,
            )
            txt = (resp.choices[0].message.content or "").strip()
            data = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
            if data.get("relevant"):
                kept.append(p)
            else:
                logger.info(f"filtered out: {p.title[:60]} | {data.get('reason', '')}")
        except Exception as e:
            logger.warning(f"relevance check failed, keep by default: {e}")
            kept.append(p)
    logger.info(f"relevance filter: {len(papers)} -> {len(kept)}")
    return kept
