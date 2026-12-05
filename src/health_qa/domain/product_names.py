import re
from dataclasses import dataclass, replace
from typing import Literal
from unicodedata import normalize


ProductKind = Literal["drug", "supplement"]
ProductField = Literal["effect", "ingredients", "manufacturer", "other"]
REGISTRATION = re.compile(
    r"(?<![a-z0-9])(?:(?:国药准字)?[hzsjb]j?\d{8}|(?:食健备|国食健[注字])[gj]?\d{8,12}|[gj]\d{8,12})(?![a-z0-9])"
)
DRUG_PREFIX = "国药准字"
SUPPLEMENT_PREFIXES = ("食健备", "国食健注", "国食健字")
CANDIDATES_PER_KIND = 6


# 统一全半角和大小写，保留识别产品所需字符，返回比较时使用的名称。
def normalized_name(value: str) -> str:
    return "".join(char for char in normalize("NFKC", value).casefold() if char.isalnum() or char in ".%+:/")


# 从文本中提取可识别的批准文号，去重后按出现顺序返回。
def registration_codes(value: str) -> tuple[str, ...]:
    compact = re.sub(r"\s+", "", normalize("NFKC", value).casefold())
    return tuple(dict.fromkeys(REGISTRATION.findall(compact)))


@dataclass(frozen=True)
class ProductIdentity:
    name: str
    kind: ProductKind
    identifier: str = ""
    aliases: tuple[str, ...] = ()
    brand: str = ""
    form: str = ""
    manufacturer: str = ""


@dataclass(frozen=True)
class ProductNameResolution:
    name: str
    identifier: str = ""
    requested_field: ProductField = "other"
    selected: ProductIdentity | None = None
    candidates: tuple[ProductIdentity, ...] = ()

    # 根据是否有唯一选择或候选返回成功、待澄清或没有匹配的状态。
    @property
    def status(self) -> str:
        if self.selected:
            return "ok"
        if self.candidates:
            return "clarification_required"
        return "empty"


# 判断输入文号和记录文号是否相同，兼容规定的保健食品文号前缀。
def identifier_matches(supplied: str, registered: str) -> bool:
    left = normalized_name(supplied).removeprefix(DRUG_PREFIX)
    right = normalized_name(registered).removeprefix(DRUG_PREFIX)
    if not left or not right:
        return False
    if left == right:
        return True
    return any(right == prefix + left for prefix in SUPPLEMENT_PREFIXES)


# 评估查询与名称或别称的匹配层级。数字越小越接近，无匹配则返回 None。
def _rank_name(query: str, name: str, aliases: tuple[str, ...]) -> int | None:
    if query == name:
        return 0
    if query in aliases:
        return 1
    if name.startswith(query):
        return 2
    if query in name:
        return 3
    return None


# 用文号、名称、别称和限定条件核对产品，返回唯一选择、候选列表或空结果。
def resolve_name(
    name: str, products: tuple[ProductIdentity, ...], *, identifier: str = "",
    qualifiers: tuple[str, ...] = (), search_terms: tuple[str, ...] = (), requested_field: ProductField = "other",
) -> ProductNameResolution:
    result = ProductNameResolution(name, identifier, requested_field)
    if identifier:
        matches = tuple(product for product in products if identifier_matches(identifier, product.identifier))
        if len(matches) == 1:
            return replace(result, selected=matches[0])
        return replace(result, candidates=matches[:CANDIDATES_PER_KIND])

    query = normalized_name(name)
    if len(query) < 2:
        return result
    filters = tuple(normalized_name(value) for value in qualifiers)
    suggestions = tuple(dict.fromkeys(key for term in search_terms if len(key := normalized_name(term)) >= 2 and key != query))
    matches = []
    for product in products:
        key = normalized_name(product.name)
        metadata = (key, *(normalized_name(text) for text in (product.brand, product.form, product.manufacturer)))
        if any(value and not any(value in text for text in metadata) for value in filters):
            continue
        aliases = tuple(normalized_name(alias) for alias in product.aliases)
        rank = _rank_name(query, key, aliases)
        if rank is None or rank > 1:
            suggestion = min(
                ((quality, index) for index, term in enumerate(suggestions)
                 if (quality := _rank_name(term, key, aliases)) is not None),
                default=None,
            )
        else:
            suggestion = None
        if rank is not None or suggestion is not None:
            matches.append((rank, suggestion, product))

    confirmed = [product for rank, _, product in matches if rank in (0, 1)]
    if len(confirmed) == 1:
        return replace(result, selected=confirmed[0])

    # 为候选构造排序键，先考虑匹配层级和建议顺序，再用名称等字段稳定排序。
    def order(record):
        rank, suggestion, product = record
        # Only the user's term can confirm identity. Model terms order the remaining candidates.
        tier = rank if rank is not None else 4
        suggested_rank, position = suggestion if suggestion is not None else (4, 0)
        return tier, suggested_rank, position, len(product.name), product.name, product.identifier

    matches.sort(key=order)
    candidates = tuple(
        product for kind in ("supplement", "drug")
        for product in [item for _, _, item in matches if item.kind == kind][:CANDIDATES_PER_KIND]
    )
    return replace(result, candidates=candidates)
