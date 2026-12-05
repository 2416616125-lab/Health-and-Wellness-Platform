import re
from unicodedata import normalize

from health_qa.application.agents.consultation_policy import explicit_diet_preference
from health_qa.application.answers import GraphEvidence
from health_qa.application.drug_producer_qa import RELATED_DRUG_RELATION
from health_qa.application.graph_qa import SYMPTOM_DISEASE_RELATION, SYMPTOM_INTERSECTION_RELATION


_DIGITS = {char: number for number, char in enumerate("零一二三四五六七八九")}
_DIGITS.update({"〇": 0, "两": 2})
_UNITS = {"十": 10, "百": 100, "千": 1000}
_NUMBER = r"\d{1,3}(?:,\d{3})+|\d+|[零〇一二两三四五六七八九十百千万]+"
_COUNT = re.compile(
    r"(?P<scope>本次(?:仅)?(?:列出|展示|返回|取得|取回)|(?:一共|共有|共计|总计|合计|共)"
    r"(?:有|计|记录|收录|查到|包含|列出|显示)?|(?:关联记录|疾病|症状|药品|厂商|厂家|检查|食物|科室)(?:有|为))"
    rf"(?:了)?\s*(?P<number>{_NUMBER})\s*(?P<unit>[条项种个家款类])"
)
_TOTAL = re.compile(rf"(?:总数|总量)(?:为|是|:)\s*(?P<number>{_NUMBER})(?![.\d%])")
_INTERSECTION = re.compile(r"共同关联|共同对应|同时.{0,45}(?:关联|出现|涉及|对应)|交集")
_DRUG_INDICATION = re.compile(
    r"获批(?:用)?于|批准的?适应[证症]|适应[证症](?:是|为|包括|包含)|(?:可|能|适合|推荐|用于)(?:以|够)?治疗"
)
_INDICATION_SOURCE = re.compile(r"功能主治|适应[证症]|获批|用于|适用于")
_LIMITED = re.compile(r"候选(?:简称)?|(?:待|需)(?:核实|核对|确认)|(?:尚未|未能|不能|无法)(?:核实|确认)")
_CONFIRMED = re.compile(r"(?:明确|实际|正式|已(?:确认|核实)|可确定).{0,10}(?:厂商|厂家|企业|生产)")
_UNCONFIRMED = re.compile(r"(?:尚未|未能|不能|无法)(?:核实|确认|证实)")
_MAKER_ASSERTION = re.compile(r"由[^,，。；;]{1,70}(?:生产|制造|出品)")
_MAKER_SOURCE = re.compile(r"生产商|生产企业|生产厂家|厂商|厂家|制造商|由.+(?:生产|制造)")
_SENTENCE_BREAK = re.compile(r"[。！？；;!?\n]")
_CLAUSE_BREAK = re.compile(r"，|(?<!\d),|,(?!\d)")
_EXPLICIT_LIST = re.compile(r"(?:包括|例如|分别是|分别为)\s*[:：]?\s*([^,，。；;!?！？]+)")
_LIST_SEPARATOR = re.compile(r"、(?:以及|与|和|及|或)?|以及|与|和|及|或")
_LIST_EXAMPLE = re.compile(r"例如|其中|等(?:疾病|症状|表现|药品|项目|食物|科室|厂商|条目)?\s*$")
_DIET_RELATIONS = {"do_eat": "suitable", "no_eat": "avoid"}
_DRUG_RELATIONS = {RELATED_DRUG_RELATION, RELATED_DRUG_RELATION + " (反查)"}
_TEXT_RELATIONS = {"desc", "cause", "prevent", "easy_get", "cure_lasttime", "cure_prob"}


# 将常见汉字整数换成阿拉伯数字，便于与图谱总数直接比较。
def _integer(value: str) -> int:
    value = value.replace(",", "")
    if value.isdecimal():
        return int(value)
    if all(char in _DIGITS for char in value):
        return int("".join(str(_DIGITS[char]) for char in value))
    high, group, digit = 0, 0, 0
    for char in value:
        if char == "万":
            high += (group + digit) * 10000
            group = digit = 0
        elif char in _UNITS:
            group += (digit or 1) * _UNITS[char]
            digit = 0
        else:
            digit = _DIGITS[char]
    return high + group + digit


# 优先用陈述中明确点到的对象定位证据。省略对象时使用原引用范围。
def _mentioned_records(text: str, records: tuple[GraphEvidence, ...]) -> tuple[GraphEvidence, ...]:
    return tuple(record for record in records if normalize("NFKC", record.entity) in text) or records


# 用原文片段匹配列表，可保留字段内部的顿号或连词，同时核对明确声明的条目数。
def _list_counts(excerpt: str, names: set[str], quotes: tuple[str, ...]) -> set[int]:
    separators = tuple(_LIST_SEPARATOR.finditer(excerpt))
    starts = (0, *(separator.end() for separator in separators))
    ends = (*(separator.start() for separator in separators), len(excerpt))
    counts = {0: {0}}
    for start, position in enumerate(starts):
        if start in counts:
            for end in range(start, len(ends)):
                value = excerpt[position:ends[end]].strip(" 「」“”\"")
                if value and (value in names or any(value in quote for quote in quotes)):
                    counts.setdefault(end + 1, set()).update(count + 1 for count in counts[start])
    return counts.get(len(starts), set())


# 只检查能从图谱结构直接核对的陈述。其余语义仍由已经取得本轮引文的审核模型判断。
def graph_fact_issue(
    claim: str, records: tuple[GraphEvidence, ...], source_quotes: tuple[str, ...],
) -> str | None:
    text = normalize("NFKC", claim)
    source_quotes = tuple(normalize("NFKC", quote) for quote in source_quotes)
    for sentence in _SENTENCE_BREAK.split(text):
        if sentence and (issue := _graph_sentence_issue(sentence, _mentioned_records(sentence, records), source_quotes)):
            return issue
    return None


def _graph_sentence_issue(text: str, records: tuple[GraphEvidence, ...], source_quotes: tuple[str, ...]) -> str | None:
    if not records:
        return None
    clauses = _CLAUSE_BREAK.split(text)
    drug_records = tuple(record for record in records if record.relation in _DRUG_RELATIONS)
    if drug_records:
        for clause in clauses:
            if _DRUG_INDICATION.search(clause) and not re.search(r"无法|尚未|未能|不能|不足|不代表", clause):
                named_items = {normalize("NFKC", name) for record in drug_records
                               for name in (record.entity, *record.values) if normalize("NFKC", name) in clause}
                if not any(_INDICATION_SOURCE.search(quote) and all(name in quote for name in named_items)
                           for quote in source_quotes):
                    return "drug_indication_from_association"

    producers = tuple(record for record in records if record.relation == "drugs_of")
    for record in _mentioned_records(text, producers):
        if record.producer_status != "candidate":
            continue
        # 文件只有同时提供该药及该厂商的证据时，才能承担确认结论。
        entity = normalize("NFKC", record.entity)
        names = tuple(normalize("NFKC", name) for name in record.values)
        named_candidates = tuple(name for name in names if name in text) or names
        if any(entity in quote and all(name in quote for name in named_candidates) and _MAKER_SOURCE.search(quote)
               and not (_LIMITED.search(quote) or _UNCONFIRMED.search(quote))
               for quote in source_quotes):
            continue
        named_clauses = tuple(part for part in clauses if any(name in part for name in names))
        if not named_clauses and not (_CONFIRMED.search(text) or _MAKER_ASSERTION.search(text) or _MAKER_SOURCE.search(text)):
            continue
        for part in named_clauses or (text,):
            if _UNCONFIRMED.search(part):
                continue
            if (_CONFIRMED.search(part) or (_MAKER_ASSERTION.search(part) and not _LIMITED.search(part))
                    or not _LIMITED.search(text)):
                return "producer_candidate_promoted"

    foods = tuple(record for record in records if record.relation.split(" ", 1)[0] in _DIET_RELATIONS)
    for clause in clauses if foods else ():
        if direction := explicit_diet_preference(clause):
            named = tuple(record for record in foods if any(normalize("NFKC", value) in clause for value in record.values))
            directions = {_DIET_RELATIONS[record.relation.split(" ", 1)[0]] for record in named or foods}
            if directions and direction not in directions and not any(
                explicit_diet_preference(quote) == direction for quote in source_quotes
            ):
                return "diet_direction_conflict"

    symptom_records = tuple(record for record in records if record.relation == SYMPTOM_DISEASE_RELATION)
    intersections = tuple(record for record in records if record.relation == SYMPTOM_INTERSECTION_RELATION)
    common = bool(_INTERSECTION.search(text)) and bool(symptom_records or intersections)
    if common and not intersections:
        symptoms = {normalize("NFKC", record.entity) for record in symptom_records}
        if len(symptoms) < 2 or not any(_INTERSECTION.search(quote) and all(item in quote for item in symptoms)
                                       for quote in source_quotes):
            return "missing_symptom_intersection"

    count_records = intersections if common and intersections else tuple(
        record for record in records if record.relation not in _TEXT_RELATIONS
    )
    if not count_records:
        return None

    # 疾病简介、病因等段落由原文支持语义，字段数量不等于段落描述的条目数。
    prose = (*source_quotes, *(normalize("NFKC", value) for record in records
                              if record.relation in _TEXT_RELATIONS for value in record.values))
    names = {normalize("NFKC", name) for record in count_records for name in record.values}
    explicitly_listed = {}
    if names:
        for match in _EXPLICIT_LIST.finditer(text):
            excerpt = re.sub(r"等(?:疾病|症状|表现|药品|项目|食物|科室|厂商|条目)?$", "", match[1])
            if _LIST_SEPARATOR.search(excerpt):
                listed = _list_counts(excerpt, names, prose)
                if not listed:
                    return "unknown_graph_list_item"
                explicitly_listed[match.start()] = listed
    for match in (*_COUNT.finditer(text), *_TOTAL.finditer(text)):
        value = _integer(match["number"])
        # 文献也可证明它自身统计的数量。需要该数字出现在对应的实际摘录中。
        unit = match.groupdict().get("unit") or ""
        number_with_unit = re.compile(rf"(?P<number>{_NUMBER})(?!\d)\s*{unit}")
        if any(any(_integer(number["number"]) == value for number in number_with_unit.finditer(quote))
               for quote in prose):
            continue
        scope = match.groupdict().get("scope") or ""
        suffix = text[match.end():match.end() + 12].lstrip()
        relevant = count_records
        if suffix.startswith(("关联药品", "药品")) or scope.startswith("药品"):
            relevant = tuple(record for record in records if record.relation == RELATED_DRUG_RELATION) or relevant
        elif suffix.startswith(("厂商", "厂家", "生产企业", "候选简称")) or scope.startswith(("厂商", "厂家")):
            relevant = producers or relevant
        counts = {len(record.values) if scope.startswith("本次") or record.total is None else record.total
                  for record in relevant}
        if scope.startswith("本次") and not _LIST_EXAMPLE.search(text[match.end():]):
            counts = next((listed for start, listed in explicitly_listed.items() if start >= match.end()), counts)
        if value not in counts:
            return "graph_count_mismatch"

    return None
