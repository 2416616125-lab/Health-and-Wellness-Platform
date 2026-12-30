export const statusLabels = {
  ok: "已答复",
  clarification_required: "待确认",
  insufficient_information: "信息不足",
  consultation_boundary: "咨询边界",
  service_unavailable: "部分服务不可用",
};

const originLabels = {
  graph: "知识图谱",
  literature: "文献",
  faq: "已审核常见问答",
  combined: "多来源",
  reference: "公开资料",
};

const graphRelationLabels = {
  desc: "基本介绍",
  has_symptom: "关联症状",
  "has_symptom (反查)": "症状关联疾病",
  symptom_intersection: "共同关联疾病",
  cause: "病因资料",
  prevent: "预防资料",
  cure_lasttime: "治疗周期",
  cure_way: "治疗方式",
  cure_prob: "治愈相关资料",
  easy_get: "易感人群",
  acompany_with: "并发症",
  do_eat: "适宜食物",
  no_eat: "应避免的食物",
  "do_eat (反查)": "标为适宜的疾病记录",
  "no_eat (反查)": "标为应避免的疾病记录",
  "command_drug | recommand_drug": "关联药品",
  "command_drug | recommand_drug (反查)": "药品关联疾病",
  need_check: "相关检查",
  "need_check (反查)": "检查关联疾病",
  "belongs_to / cure_department": "就诊科室",
  drugs_of: "厂商资料",
  "drugs_of (反查)": "厂商关联的其他药品",
};

export function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

export function button(label, className) {
  const control = element("button", className, label);
  control.type = "button";
  return control;
}

function statusPill(status) {
  const pill = element("span", "status-pill", statusLabels[status] || "请重试");
  pill.dataset.state = status;
  return pill;
}

function answerMark() {
  const mark = element("span", "answer-mark", "杏");
  mark.setAttribute("aria-hidden", "true");
  return mark;
}

export function pendingAnswer(initialStage) {
  const card = element("div", "answer-card answer-pending");
  const status = element("div", "answer-status");
  const stage = element("span", "pending-label", initialStage);
  stage.setAttribute("role", "status");
  const preview = element("div", "stream-preview");
  preview.hidden = true;
  preview.setAttribute("aria-live", "off");
  status.append(answerMark(), stage);
  card.append(status, preview);
  return {card, stage, preview};
}

const inlineCitation = /\[((?:G)?\d+)\]/g;

function renderAnswer(text, sourceCards) {
  const body = element("div", "answer-text");
  let offset = 0;
  for (const match of text.matchAll(inlineCitation)) {
    body.append(document.createTextNode(text.slice(offset, match.index)));
    const card = sourceCards.get(match[1]);
    if (card) {
      const citation = button(match[0], "citation");
      citation.setAttribute("aria-label", `查看资料 ${match[1]}`);
      citation.setAttribute("aria-expanded", "false");
      card.addEventListener("toggle", () => citation.setAttribute("aria-expanded", String(card.open)));
      citation.addEventListener("click", () => {
        card.open = true;
        const summary = card.querySelector("summary");
        summary.focus({preventScroll: true});
        summary.scrollIntoView({block: "nearest"});
      });
      body.append(citation);
    } else {
      body.append(document.createTextNode(match[0]));
    }
    offset = match.index + match[0].length;
  }
  body.append(document.createTextNode(text.slice(offset)));
  return body;
}

function actionIcon(label, icon) {
  const control = button("", "answer-tool");
  control.setAttribute("aria-label", label);
  control.dataset.tip = label;
  const glyph = element("span", `glyph-${icon}`);
  glyph.setAttribute("aria-hidden", "true");
  control.append(glyph);
  return control;
}

function copyButton(label, text, onNotice, tip = label) {
  const copy = actionIcon(tip, "copy");
  copy.setAttribute("aria-label", label);
  let copiedTimer;
  copy.addEventListener("click", async () => {
    copy.focus({preventScroll: true});
    try {
      await navigator.clipboard.writeText(text);
      clearTimeout(copiedTimer);
      copy.setAttribute("data-copied", "");
      copy.dataset.tip = "已复制";
      copiedTimer = setTimeout(() => {
        copy.removeAttribute("data-copied");
        copy.dataset.tip = tip;
      }, 1600);
      onNotice(`已${label}。`);
    } catch {
      onNotice("复制失败，请手动选择文字复制。");
    }
  });
  return copy;
}

const answerTime = new Intl.DateTimeFormat("zh-CN", {hour: "2-digit", minute: "2-digit", hourCycle: "h23"});

function answerActions(result, text, onNotice, onFeedback) {
  const controls = element("div", "answer-actions");
  controls.setAttribute("role", "group");
  controls.setAttribute("aria-label", "答复操作");
  if (result.review_status !== "unavailable") {
    controls.append(copyButton("复制答复", text, onNotice, "复制"));
  }
  if (result.turn_id) {
    const feedback = actionIcon("反馈答案不准确", "more");
    feedback.setAttribute("aria-haspopup", "dialog");
    feedback.addEventListener("click", onFeedback);
    controls.append(feedback);
  }
  if (result.created_at) {
    const clock = answerTime.format(new Date(result.created_at));
    const time = element("time", "answer-time", clock);
    time.dateTime = result.created_at;
    time.setAttribute("aria-label", `答复时间 ${clock}`);
    time.tabIndex = 0;
    controls.append(time);
  }
  return controls;
}

export function answerCard(result, {onSelect, onOther, onNotice, onFeedback}) {
  const card = element("article", "answer-card");
  const awaitingConfirmation = result.status === "clarification_required";
  card.dataset.status = result.status;
  const title = element("div", "answer-title");
  const origin = originLabels[result.origin];
  const heading = element("div", "answer-heading");
  heading.append(answerMark(), element("h2", "", awaitingConfirmation ? "请确认查询对象" : "参考答复"));
  if (origin) heading.append(element("span", "answer-origin", origin));
  title.append(heading);
  if (result.review_status === "unavailable" || result.review_status === "partial") {
    const review = statusPill("degraded");
    review.textContent = result.review_status === "unavailable" ? "审核暂不可用" : "部分内容已核实";
    title.append(review);
  } else if (result.status !== "ok") {
    title.append(statusPill(result.status));
  }
  const references = (result.graph_sources || []).map((record) => {
    const values = record.values || [];
    const intersection = record.relation === "symptom_intersection";
    const total = record.total ?? values.length;
    const remaining = total - values.length;
    const text = [
      !values.length && (remaining > 0 ? `共 ${remaining} 条关联记录。`
        : intersection ? "没有共同关联记录。" : "暂无可用记录。"),
      values.length && remaining > 0 ? `另有 ${remaining} 条关联未列出。` : "",
      record.note || "",
    ].filter(Boolean).join("\n");
    const relation = graphRelationLabels[record.relation] || "图谱记录";
    const count = total > 0 || intersection ? ` · ${total} 项` : "";
    return {id: record.id, title: `知识图谱 · ${record.entity} · ${relation}${count}`, text, values};
  });
  references.push(...(result.sources || []).map((source, index) => {
    const hasPage = Number.isInteger(source.page);
    const url = source.url?.startsWith("https://") ? source.url : "";
    return {
      id: String(index + 1),
      title: hasPage ? `${source.source} · PDF 第 ${source.page} 页` : source.source,
      text: source.text,
      url: url && hasPage ? `${url}#page=${source.page}` : url,
      linkText: hasPage ? "打开官方 PDF" : "打开公开资料",
    };
  }));
  const sourceCards = new Map(references.map((reference) => {
    const details = element("details", "source");
    const sourceTitle = `[${reference.id}] ${reference.title}`;
    details.append(element("summary", "", sourceTitle));
    if (reference.values?.length) {
      const list = element("ul", "source-values");
      list.tabIndex = 0;
      list.setAttribute("aria-label", reference.title);
      list.append(...reference.values.map(value => element("li", "", value)));
      details.append(list);
    }
    if (reference.text) details.append(element("p", "", reference.text));
    const actions = element("div", "action-group");
    const text = [sourceTitle, reference.values?.join("\n"), reference.text, reference.url].filter(Boolean).join("\n");
    const copy = copyButton("复制依据", text, onNotice);
    copy.setAttribute("aria-label", `复制依据 [${reference.id}]`);
    actions.append(copy);
    if (reference.url) {
      const link = element("a", "", reference.linkText);
      link.href = reference.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      actions.append(link);
    }
    details.append(actions);
    return [reference.id, details];
  }));
  const confirmation = result.confirmation?.options?.length ? confirmationChoices(result, onSelect, onOther) : null;
  card.append(title, confirmation || renderAnswer(result.answer, sourceCards));
  if (sourceCards.size) {
    const sources = element("div", "answer-sources");
    sources.append(element("h3", "", `参考依据（${sourceCards.size}）`), ...sourceCards.values());
    card.append(sources);
  }
  if (result.answer) {
    const text = result.answer.replace(inlineCitation, (token, id) => sourceCards.has(id) ? "" : token)
      .replace(/[ \t]+$/gm, "").trim();
    card.append(answerActions(result, text, onNotice, onFeedback));
  }
  return card;
}

function confirmationChoices(result, onSelect, onOther) {
  const field = element("fieldset", "confirmation");
  field.append(element("legend", "", result.confirmation.question));
  const options = element("div", "confirmation-options");
  for (const [index, option] of result.confirmation.options.entries()) {
    const control = button(option.name, "button confirmation-option");
    control.dataset.choiceTurn = result.turn_id;
    control.setAttribute("aria-pressed", "false");
    const kind = option.kind === "supplement" ? "保健食品" : "药品制剂";
    const label = option.identifier ? `${option.name}（${option.identifier}）` : option.name;
    control.append(element("span", "", option.identifier ? `${kind} · ${option.identifier}` : kind));
    control.addEventListener("click", () => {
      onSelect(label, {turn_id: result.turn_id, option: index}, control);
    });
    options.append(control);
  }
  const other = button("原药材或其他对象", "button confirmation-other");
  other.dataset.choiceTurn = result.turn_id;
  other.addEventListener("click", onOther);
  field.append(options, other);
  return field;
}

