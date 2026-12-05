import re

from health_qa.application.graph_qa import (
    FOOD_DISEASE_QUESTION, FOOD_DISEASE_QUESTION_REVERSED, FOOD_QUESTION, PRODUCER_QUESTION,
)
from health_qa.domain.health_graph import DietPreference


AVOID_FOOD = re.compile(
    r"忌(?:吃|食|口)|饮食禁忌|不(?:能|可以|宜|适合|建议)(?:吃|食用)"
    r"|(?:避免|限制)(?:吃|食用|摄入)|(?:食物|食品)(?:要|应|需要)?(?:避免|限制)"
    r"|(?:避免|限制)(?:哪些|什么)(?:食物|食品)"
)
SUITABLE_FOOD = re.compile(
    r"(?<!不)(?:宜|适合|推荐|建议|可以|能)(?:吃|食用)"
    r"|吃(?:什么|哪些)(?:食物|食品)?(?:比较)?好"
)
STUDY_DETAIL = re.compile(
    r"(?:怎样|怎么|如何)(?:被)?(?:评估|测量|衡量|计算|统计|分组|抽样|招募|纳入|判定)"
    r"|(?:什么|哪种|何种|哪套)(?:方法|量表|设备|指标|标准|问卷)"
    r"|(?:比例|人数|样本量|阈值|时间点|置信区间|评分范围)[^，。！？；]{0,8}(?:多少|是多少|是什么)"
)
DRUG_APPROVAL_NUMBER = re.compile(r"(?<![A-Z0-9])[A-Z]{1,2}\d{8}(?![A-Z0-9])", re.I)


# 判断问题是否明确索要研究方法、量表等细节，返回布尔值。
def requests_study_detail(question: str) -> bool:
    return bool(STUDY_DETAIL.search(question))


# 为厂商资料不足产出具体核对提示。问题与厂商无关时返回 None。
def missing_producer_hint(question: str) -> str | None:
    compact = re.sub(r"\s+", "", question)
    if not PRODUCER_QUESTION.fullmatch(compact):
        return None
    if DRUG_APPROVAL_NUMBER.search(compact):
        return "现有资料不足以确认该批准文号对应的厂商。请核对产品包装或说明书上的批准文号。"
    return "现有资料不足以确认厂商。请提供产品包装或说明书上标注的完整批准文号，以便核对。"


# 从明确问法识别宜吃或忌吃方向。识别不到时返回 None。
def explicit_diet_preference(question: str) -> DietPreference | None:
    avoid = AVOID_FOOD.search(question)
    suitable = SUITABLE_FOOD.search(question)
    if avoid and suitable:
        return None
    for pattern in (FOOD_QUESTION, FOOD_DISEASE_QUESTION, FOOD_DISEASE_QUESTION_REVERSED):
        if match := pattern.fullmatch(question):
            return "avoid" if match["avoid"] else "suitable"
    if avoid:
        return "avoid"
    if suitable:
        return "suitable"
    return None
