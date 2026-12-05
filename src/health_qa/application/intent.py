import re

from health_qa.application.answers import QuestionAnswer


DIRECT_REPLIES = {
    "你好": "你好，我可以帮你查询健康知识和相关文献。你想了解什么？",
    "您好": "您好，我可以帮您查询健康知识和相关文献。您想了解什么？",
    "嗨": "你好，你想查询哪方面的健康信息？",
    "hi": "你好，你想查询哪方面的健康信息？",
    "hello": "你好，你想查询哪方面的健康信息？",
    "早上好": "早上好，你想查询哪方面的健康信息？",
    "谢谢": "不客气。有其他健康信息想了解，可以继续提问。",
    "谢谢你": "不客气。有其他健康信息想了解，可以继续提问。",
    "你能做什么": "我可以查询疾病简介、症状、检查、饮食和相关药品，也可以检索文献并提供出处。",
    "你是谁": "我是健康咨询助手，可以查询健康知识和相关文献。",
}

ENTITY_NAME = re.compile(r"[\w·（）()\-]{1,40}")
SENTENCE_CUE = re.compile(r"^(?:请|帮我|给我|我|最近|这几天)|怎么|怎样|如何|该注意|应该|什么|哪些")
PERSONAL_CARE_REQUEST = re.compile(
    r"(?:给|帮|替|为)我(?:直接)?(?:开(?:个|一张)?处方|开药|确诊|诊断)"
    r"|(?:我是不是|我是否|我有没有|我会不会)(?:得了?|患有?|患上)"
    r"|(?:给|帮|替|为)(?:我(?:的?(?:孩子|妈妈|爸爸|家人|母亲|父亲))?|本人)"
    r"(?:直接)?(?:确诊|诊断|开药|开[^，。！？；,!?;]{0,16}处方)"
    r"|(?:请|能否|能不能|可以|麻烦)(?:直接)?(?:给|帮)?(?:我)?"
    r"(?:确诊一下|确诊(?:我|一下我)|开(?:个|一[张份])[^，。！？；,!?;]{0,16}处方)"
    r"|(?:能|可不可以|能不能|能否)(?:根据|用|按)[^，。！？；,!?;]{0,35}"
    r"(?:诊断我|确诊我|(?:确定|判断)我(?:的)?"
    r"(?:是否|是不是|有没有|得|患|病因|病情|症状|[^，。！？；,!?;]{1,20}问题))"
)
PERSONAL_PATIENT = re.compile(
    r"(?:我(?:的?(?:孩子|妈妈?|爸爸?|家人|母亲|父亲))?|本人|(?:这位|该)?(?:患者|用户))"
    r"(?:目前|现在|最近|每天|已经|正在|应当|应该|应|适合|需要|可以|是否|能不能|能|该|要不要)*"
    r"(?:有|患|得了|确诊|诊断为|吃|用|服|选|停|换|加|减)"
)
MEDICATION_DECISION = re.compile(
    r"(?<!常)(?:服用|使用|吃|用|选|换成?|开)(?:什么|哪一?(?:类|种|个|些)?)(?:药|处方药)"
    r"|(?:服用|吃|服|用|注射)(?:多少|几)(?:片|粒|毫克|毫升|支|次|剂|药)"
    r"|(?:要不要|该不该|能不能|是否|可以|能否|应该|需要)(?:自行)?(?:停药|换药|加药|减药|调整剂量)"
    r"|(?:能不能|可以|能否|能)(?:一起|同时|联合)(?:服用|用药|吃药)"
)
PERSONAL_BOUNDARY = QuestionAnswer(
    "consultation_boundary",
    "个人诊断和处方请由医生结合实际情况评估。"
    "如需查阅一般资料，可以询问疾病相关指南，或输入已开具的药品名称查询说明书。",
)
LEGACY_BOUNDARY_TEXTS = frozenset({
    "咨询助手提供一般健康资料。个人诊断和处方请由医生结合实际情况评估。",
    "仅凭咨询内容无法作出个人诊断或开具处方。请由医务人员结合实际情况评估。",
})
OPEN_HEALTH_TERMS = re.compile(
    r"健康|亚健康|保健品|膳食|饮食|营养|睡眠|睡不好|睡不着|失眠|乏力|疲劳|总是累|"
    r"不舒服|症状|疾病|病因|头痛|头晕|咳嗽|发热|发烧|高血压|血压|糖尿病|血糖|体检|"
    r"就医|用药|药物|药品|处方|预防|治疗|康复|病|发炎|肿瘤|脂肪肝|血脂|感染|过敏|疼痛"
)


# 判断文本是否明确要求个人诊断、处方或用药决定，返回布尔值。
def requests_personal_care(question: str) -> bool:
    compact = re.sub(r"\s+", "", question)
    return bool(PERSONAL_CARE_REQUEST.search(compact)
                or (PERSONAL_PATIENT.search(compact) and MEDICATION_DECISION.search(compact)))


# 遇到个人诊疗问题返回边界提示，其余尝试问候回复。两者都未匹配时返回 None。
def direct_answer(question: str) -> QuestionAnswer | None:
    if requests_personal_care(question):
        return PERSONAL_BOUNDARY
    return social_reply(question)


# 按已知的问候、致谢或助手介绍匹配直接答复。没有匹配时返回 None。
def social_reply(question: str) -> QuestionAnswer | None:
    reply = DIRECT_REPLIES.get(question.rstrip(" 。！!？?，,").casefold())
    return QuestionAnswer("ok", reply) if reply else None


# 检查文本是否像单个实体名称，返回清理后的名称或 None。
def entity_candidate(question: str) -> str | None:
    name = question.rstrip(" 。！!？?")
    if ENTITY_NAME.fullmatch(name) and not SENTENCE_CUE.search(name):
        return name
    return None


# 判断文本是否含常见健康主题用词，返回布尔值。
def is_open_health_question(question: str) -> bool:
    return bool(OPEN_HEALTH_TERMS.search(question))
