import {control, find, localTime, node, requestFrom} from "./workbench-api.js";

const request = requestFrom("/api/v1/admin/graph");
const panel = find("graph");
const entityList = find("graph-entities");
const searchButton = find("graph-search").querySelector("button");
const keyword = find("graph-keyword");
const entityDialog = find("graph-entity-dialog");
const closeDetail = find("graph-close-entity");
const entityForm = find("graph-entity-form");
const entityName = find("graph-name");
const relationsPanel = find("graph-relations");
const relationFilter = find("graph-relation-filter");
const relationList = find("graph-relation-list");
const selectPage = find("graph-select-page");
const deleteSelected = find("graph-delete-selected");
const relationDialog = find("graph-relation-dialog");
const deleteDialog = find("graph-delete-dialog");
const relationKind = find("graph-relation-kind");
const relationTarget = find("graph-target");
const targetQuery = find("graph-target-query");
const relationSource = find("graph-relation-source");
const history = find("graph-history");
const ENTITY_PAGE_SIZE = 5;
const RELATION_PAGE_SIZE = 8;
const TARGET_LIMIT = 30;
const relationChoices = new Map();
const checkedRelations = new Set();

let schema;
let selected;
let editingRelation;
let relationStart;
let pending = false;
let entityPage = 0;
let relationPage = 0;
let relationType = "";
let deleteAction;
let currentQuery = null;
let currentKind;
let activationPending = false;
let detailTrigger;

function feedback(id, message, error = false) {
  const output = find(id);
  output.textContent = message;
  output.toggleAttribute("data-error", error);
}

async function run(task, area = "graph-feedback") {
  if (pending) return;
  pending = true;
  feedback(area, "处理中…");
  const submitters = panel.querySelectorAll('button:not([disabled]), select:not([disabled]), input[type="checkbox"]:not([disabled])');
  for (const control of submitters) control.disabled = true;
  try {
    await task();
    if (find(area).textContent === "处理中…") feedback(area, "");
  } catch (error) {
    feedback(area, error.message || "操作未完成，请重试。", true);
  } finally {
    for (const control of submitters) control.disabled = false;
    pending = false;
    updateSelection();
    if (activationPending) {
      activationPending = false;
      activate();
    }
  }
}

const entityPath = (kind, id) => `/entities/${kind}${id ? "/" + encodeURIComponent(id) : ""}`;
const relationPath = id => `/relations/${encodeURIComponent(id)}`;
const pageQuery = (page, size) => new URLSearchParams({offset: page * size, limit: size});
const pageCount = (total, size) => Math.ceil(total / size);
const precedingPage = (page, total, size) => total == null ? page - 1
  : Math.max(0, Math.min(page - 1, pageCount(total, size) - 1));

function displayNames(items) {
  const counts = new Map();
  for (const {name} of items) counts.set(name, (counts.get(name) || 0) + 1);
  return items.map(item => ({
    ...item,
    display: counts.get(item.name) > 1 ? `${item.name}（记录 ${item.id.split(":").at(-1)}）` : item.name,
  }));
}

function option(label, value = "") {
  const item = node("option", label);
  item.value = value;
  return item;
}

function pager(id, page, {total, has_more: hasMore}, size, navigate, area) {
  const bar = find(id);
  const previous = control("上一页", () => run(() => navigate(page - 1), area));
  previous.disabled = page === 0;
  const next = control("下一页", () => run(() => navigate(page + 1), area));
  next.disabled = !hasMore;
  const label = `第 ${page + 1} 页` + (total == null ? "" : ` / 共 ${pageCount(total, size)} 页`);
  bar.replaceChildren(previous, node("span", label), next);
  bar.hidden = total == null ? !page && !hasMore : total === 0;
}

async function refreshAfterWrite(message, refresh, area = "graph-feedback") {
  try {
    await refresh();
    await refreshHistory();
    feedback(area, message);
  } catch {
    feedback(area, `${message}界面未能刷新，请重新查询。`, true);
  }
}

async function loadEntities(page) {
  if (currentQuery === null) return;
  const params = pageQuery(page, ENTITY_PAGE_SIZE);
  params.set("q", currentQuery);
  const kind = currentKind;
  const result = await request(`${entityPath(kind)}?${params}`);
  if (page > 0 && !result.items.length) return loadEntities(precedingPage(page, result.total, ENTITY_PAGE_SIZE));
  entityPage = page;
  entityList.replaceChildren(...displayNames(result.items).map(item => {
    const entry = node("li");
    const title = node("div");
    title.append(node("strong", item.display));
    const open = control("查看详情", async () => {
      await run(() => openEntity(kind, item.id, open));
      if (entityDialog.open) closeDetail.focus();
    });
    open.classList.add("catalog-control");
    open.setAttribute("aria-label", `查看详情：${item.display}`);
    open.dataset.entityId = item.id;
    entry.append(title, open);
    return entry;
  }));
  entityList.hidden = result.items.length === 0;
  entityList.scrollTop = 0;
  const count = result.total == null ? "" : `共 ${result.total} 个实体。`;
  find("graph-list-status").textContent = result.items.length ? count : "没有匹配的实体。";
  pager("graph-entity-pages", page, result, ENTITY_PAGE_SIZE, loadEntities);
}

function fieldControl(field, fields, readOnly) {
  const label = node("summary", field.label + (field.format === "lines" ? "（每行一项）" : ""));
  label.id = `graph-label-${field.key}`;
  const input = node("textarea");
  input.id = `graph-field-${field.key}`;
  input.setAttribute("aria-labelledby", label.id);
  input.name = field.key;
  input.rows = 6;
  input.maxLength = 8000;
  input.dataset.format = field.format;
  const value = fields[field.key];
  input.defaultValue = Array.isArray(value) ? value.join("\n") : (value ?? "");
  input.readOnly = readOnly;
  const details = node("details");
  details.className = "graph-field";
  details.append(label, input);
  return details;
}

function editEntity(kind, entity = null) {
  const type = schema.entities.find(type => type.kind === kind);
  const fields = entity?.fields || {};
  selected = entity;
  entityForm.dataset.kind = kind;
  entityName.value = fields.name || "";
  entityName.readOnly = !schema.writable;
  find("graph-entity-heading").textContent = `${entity ? "实体详情" : "新增实体"} · ${type.label}`;
  find("graph-fields").replaceChildren(...type.fields.map(field => fieldControl(field, fields, !schema.writable)));
  const standardFields = new Set(["name", ...type.fields.map(field => field.key)]);
  const other = Object.fromEntries(Object.entries(fields).filter(([key]) => !standardFields.has(key)));
  const extras = find("graph-extra-fields");
  extras.open = false;
  extras.hidden = !Object.keys(other).length;
  extras.querySelector("pre").textContent = JSON.stringify(other, null, 2);
  find("graph-entity-actions").hidden = !schema.writable;
  find("graph-delete-entity").hidden = !entity;
  relationsPanel.hidden = !entity;
  find("graph-new-relation").hidden = !schema.writable || !schema.relations.some(rule => rule.start === kind);
}

function showEntityDialog(trigger) {
  detailTrigger = trigger;
  feedback("graph-entity-feedback", "");
  entityDialog.showModal();
}

async function openEntity(kind, id, trigger) {
  const [entity, relations] = await Promise.allSettled([
    request(entityPath(kind, id)),
    fetchRelations(kind, id, 0, ""),
  ]);
  if (entity.status === "rejected") throw entity.reason;
  editEntity(kind, entity.value);
  if (relations.status === "fulfilled") {
    feedback("graph-relations-feedback", "");
    renderRelations(relations.value, 0, "");
  } else {
    resetRelations();
    feedback("graph-relations-feedback", relations.reason.message || "暂时无法读取实体关联。", true);
  }
  showEntityDialog(trigger);
}

closeDetail.addEventListener("click", () => entityDialog.close());
entityDialog.addEventListener("cancel", event => { if (pending) event.preventDefault(); });
entityDialog.addEventListener("close", () => {
  if (entityDialog.open) return;
  const replacement = [...entityList.querySelectorAll("button")].find(button => button.dataset.entityId === selected?.id);
  if (!panel.hidden) (detailTrigger?.isConnected ? detailTrigger : replacement || keyword).focus({preventScroll: true});
  selected = null;
  resetRelations();
});

function resetRelations() {
  relationType = "";
  relationPage = 0;
  relationChoices.clear();
  checkedRelations.clear();
  relationList.replaceChildren();
  find("graph-relation-controls").hidden = true;
  find("graph-relation-pages").hidden = true;
  feedback("graph-relation-status", "");
  feedback("graph-relations-feedback", "");
  updateSelection();
}

function updateSelection() {
  const count = checkedRelations.size;
  selectPage.disabled = pending || !relationChoices.size;
  selectPage.checked = count > 0 && count === relationChoices.size;
  selectPage.indeterminate = count > 0 && !selectPage.checked;
  deleteSelected.disabled = pending || count === 0;
  deleteSelected.textContent = count ? `删除所选（${count}）` : "删除所选";
}

const relationTitle = kind => schema.relations.find(rule => rule.kind === kind)?.label ?? kind;
const relationDescription = record => `${record.start.name} → ${relationTitle(record.kind)} → ${record.end.name}`;

function relationRow(record) {
  const entry = node("li");
  entry.className = "graph-relation-row";
  if (relationChoices.has(record.id)) {
    const input = node("input");
    input.type = "checkbox";
    input.dataset.relationId = record.id;
    input.setAttribute("aria-label", `选择关系：${relationDescription(record)}`);
    input.addEventListener("change", () => {
      if (input.checked) checkedRelations.add(record.id);
      else checkedRelations.delete(record.id);
      updateSelection();
    });
    const label = node("label");
    label.className = "graph-relation-select";
    label.append(input);
    entry.append(label);
  }
  const info = node("div");
  info.className = "graph-relation-info";
  info.append(node("strong", relationDescription(record)));
  const annotations = [record.fields.status === "candidate" ? "待核实厂商" : "",
    record.fields.reference || record.fields.source].filter(Boolean);
  if (annotations.length) info.append(node("small", annotations.join(" · ")));
  const actions = node("div");
  actions.className = "action-group";
  if (schema.writable && record.editable) actions.append(control("编辑关系", () => run(
    () => openRelation(record), "graph-relation-feedback",
  )));
  if (schema.writable && record.removable) {
    const remove = control("删除关系", () => confirmRelationRemoval([record]));
    remove.classList.add("graph-remove");
    actions.append(remove);
  }
  entry.append(info, actions);
  return entry;
}

function fetchRelations(kind, id, page, type) {
  const params = pageQuery(page, RELATION_PAGE_SIZE);
  if (type) params.set("relation_type", type);
  return request(`${entityPath(kind, id)}/relations?${params}`);
}

async function loadRelations(page, type = relationType) {
  const result = await fetchRelations(selected.kind, selected.id, page, type);
  if (page > 0 && !result.items.length) {
    return loadRelations(precedingPage(page, result.total, RELATION_PAGE_SIZE), type);
  }
  renderRelations(result, page, type);
}

function renderRelations(result, page, type) {
  relationPage = page;
  relationType = type;
  const types = result.types ?? [];
  relationFilter.replaceChildren(option("全部关系类型"), ...types.map(row => option(
    `${relationTitle(row.kind)}（${row.total}）`, row.kind,
  )));
  if (type && !types.some(row => row.kind === type)) relationFilter.append(option(`${relationTitle(type)}（0）`, type));
  relationFilter.value = type;
  find("graph-relation-controls").hidden = !types.length && !type;
  relationChoices.clear();
  checkedRelations.clear();
  if (schema.writable && result.types) for (const record of result.items) {
    if (record.removable) relationChoices.set(record.id, record);
  }
  find("graph-batch-actions").hidden = !relationChoices.size;
  updateSelection();
  const count = result.total == null ? "" : `共 ${result.total} 条关系。`;
  feedback("graph-relation-status", result.items.length ? count : type ? "没有匹配的关系。" : "此实体暂无关联。");
  relationList.replaceChildren(...result.items.map(relationRow));
  pager("graph-relation-pages", page, result, RELATION_PAGE_SIZE, loadRelations, "graph-relations-feedback");
}

function confirmDeletion({heading, targets, remove, message, refresh, area}) {
  find("graph-delete-heading").textContent = heading;
  find("graph-delete-targets").replaceChildren(...targets.map(target => node("li", target)));
  feedback("graph-delete-feedback", "");
  deleteAction = async () => {
    await remove();
    deleteDialog.close();
    await refreshAfterWrite(message, refresh, area);
  };
  deleteDialog.showModal();
}

function confirmRelationRemoval(records, batch = false) {
  if (!records.length) return;
  const current = selected;
  const items = records.map(({id, revision}) => ({id, revision}));
  const remove = batch
    ? () => request(`${entityPath(current.kind, current.id)}/relations/batch-delete`, {method: "POST", body: {items}})
    : () => request(`${relationPath(items[0].id)}?revision=${items[0].revision}`, {method: "DELETE"});
  confirmDeletion({
    heading: batch ? `确认删除 ${records.length} 条关系？` : "确认删除关系？",
    targets: records.map(relationDescription),
    remove,
    message: `已删除 ${records.length} 条关系。`,
    refresh: () => loadRelations(relationPage),
    area: "graph-relations-feedback",
  });
}

async function refreshHistory() {
  if (!history.open) return;
  const records = await request("/history");
  find("graph-history-list").replaceChildren(...(records.length ? records.map(record =>
    node("li", `${localTime(record.timestamp)} · ${record.actor} · ${record.action} · ${record.target}`),
  ) : [node("li", "暂无图谱操作记录。")]));
}

async function loadTargets() {
  const type = schema.relations.find(type => type.kind === relationKind.value);
  const prior = editingRelation?.end.kind === type.end ? editingRelation.end : null;
  const preferred = relationTarget.value || prior?.id;
  const params = new URLSearchParams({q: targetQuery.value.trim(), limit: TARGET_LIMIT});
  const {items, has_more: hasMore} = await request(`${entityPath(type.end)}?${params}`);
  if (prior && !items.some(item => item.id === prior.id)) items.unshift(prior);
  const selectable = displayNames(items.filter(item => item.id !== relationStart.id));
  relationTarget.replaceChildren(option(selectable.length ? "选择目标实体" : "无匹配实体"), ...selectable.map(
    item => option(item.display, item.id),
  ));
  if (selectable.some(item => item.id === preferred)) relationTarget.value = preferred;
  if (hasMore) feedback("graph-relation-feedback", "仅显示前 30 项，请输入更完整的名称缩小范围。");
}

async function openRelation(relation = null) {
  editingRelation = relation;
  relationStart = relation?.start || {kind: selected.kind, id: selected.id, name: selected.fields.name};
  find("graph-relation-heading").textContent = relation ? "编辑关系" : "新增关系";
  find("graph-relation-start").value = relationStart.name;
  relationSource.value = relation?.fields.reference ?? relation?.fields.source ?? "";
  relationKind.replaceChildren(...schema.relations.filter(rule => rule.start === relationStart.kind).map(
    rule => option(rule.label, rule.kind),
  ));
  if (relation) relationKind.value = relation.kind;
  targetQuery.value = relation?.end.name ?? "";
  relationTarget.replaceChildren();
  relationDialog.showModal();
  await loadTargets();
}

find("graph-search").addEventListener("submit", event => {
  event.preventDefault();
  run(async () => {
    currentQuery = keyword.value.trim();
    await loadEntities(0);
  });
});
find("graph-new-entity").addEventListener("click", event => {
  resetRelations();
  editEntity(currentKind);
  showEntityDialog(event.currentTarget);
  entityName.focus();
});
entityForm.addEventListener("submit", event => {
  event.preventDefault();
  if (!schema.writable) return;
  run(async () => {
    const name = entityName.value.trim();
    if (!name) throw new Error("请填写实体名称。");
    const kind = entityForm.dataset.kind;
    const fields = {};
    for (const input of find("graph-fields").querySelectorAll("textarea")) {
      if (input.value === input.defaultValue) continue;
      const value = input.value.trim();
      fields[input.name] = !value ? null : input.dataset.format === "lines"
        ? value.split("\n").map(line => line.trim()).filter(Boolean)
        : value;
    }
    const updated = await request(entityPath(kind, selected?.id), {
      method: selected ? "PATCH" : "POST",
      body: {name, fields, ...(selected && {revision: selected.revision})},
    });
    editEntity(kind, updated);
    await refreshAfterWrite("已保存实体。", async () => {
      await loadEntities(entityPage);
      await loadRelations(0);
    }, "graph-entity-feedback");
  }, "graph-entity-feedback");
});
find("graph-delete-entity").addEventListener("click", () => {
  if (!selected) return;
  const {kind, id, revision, fields} = selected;
  confirmDeletion({
    heading: "确认删除实体？",
    targets: [fields.name],
    remove: () => request(`${entityPath(kind, id)}?revision=${revision}`, {method: "DELETE"}),
    message: "已删除实体。",
    refresh: async () => {
      try {
        await loadEntities(entityPage);
      } finally {
        entityDialog.close();
      }
    },
  });
});
find("graph-delete-cancel").addEventListener("click", () => deleteDialog.close());
deleteDialog.addEventListener("cancel", event => { if (pending) event.preventDefault(); });
find("graph-delete-form").addEventListener("submit", event => {
  event.preventDefault();
  if (deleteDialog.open) run(deleteAction, "graph-delete-feedback");
});
relationFilter.addEventListener("change", () => run(async () => {
  try {
    await loadRelations(0, relationFilter.value);
  } finally {
    relationFilter.value = relationType;
  }
}, "graph-relations-feedback"));
selectPage.addEventListener("change", () => {
  checkedRelations.clear();
  for (const input of relationList.querySelectorAll("input[type='checkbox']")) {
    input.checked = selectPage.checked;
    if (input.checked) checkedRelations.add(input.dataset.relationId);
  }
  updateSelection();
});
deleteSelected.addEventListener("click", () => confirmRelationRemoval(
  [...checkedRelations].map(id => relationChoices.get(id)), true,
));
find("graph-new-relation").addEventListener("click", () => run(() => openRelation(), "graph-relation-feedback"));
find("graph-target-search").addEventListener("click", () => run(loadTargets, "graph-relation-feedback"));
targetQuery.addEventListener("keydown", event => {
  if (event.key !== "Enter" || event.isComposing) return;
  event.preventDefault();
  run(loadTargets, "graph-relation-feedback");
});
relationKind.addEventListener("change", () => run(async () => {
  targetQuery.value = "";
  relationTarget.replaceChildren();
  await loadTargets();
}, "graph-relation-feedback"));
find("graph-relation-cancel").addEventListener("click", () => relationDialog.close());
relationDialog.addEventListener("cancel", event => { if (pending) event.preventDefault(); });
find("graph-relation-form").addEventListener("submit", event => {
  event.preventDefault();
  run(async () => {
    const edited = editingRelation;
    await request(edited ? relationPath(edited.id) : "/relations", {
      method: edited ? "PATCH" : "POST",
      body: {
        kind: relationKind.value, start_id: relationStart.id, end_id: relationTarget.value,
        source: relationSource.value.trim(), ...(edited && {revision: edited.revision}),
      },
    });
    relationDialog.close();
    await refreshAfterWrite("已保存关系。", () => loadRelations(0), "graph-relations-feedback");
  }, "graph-relation-feedback");
});
history.addEventListener("toggle", () => { if (history.open) run(refreshHistory); });

function activate() {
  const hash = location.hash;
  const kind = hash === "#graph" ? "Disease" : hash.startsWith("#graph/") ? hash.slice("#graph/".length) : "";
  if (pending) {
    activationPending = true;
    return;
  }
  if (kind === currentKind) return;
  deleteDialog.close();
  relationDialog.close();
  entityDialog.close();
  if (!kind) return;
  run(async () => {
    schema ??= await request("/schema");
    const type = schema.entities.find(type => type.kind === kind);
    if (!type || hash !== location.hash) return;
    currentKind = kind;
    find("graph-title").textContent = `知识图谱 · ${type.label}`;
    find("graph-mode").textContent = schema.writable
      ? "保存后会更新咨询使用的知识图谱。"
      : "图谱写入账号未配置，当前仅可查看。";
    currentQuery = null;
    entityPage = 0;
    keyword.value = "";
    entityList.replaceChildren();
    entityList.hidden = true;
    find("graph-list-status").textContent = "输入实体名称后查询，留空可查看此类实体。";
    find("graph-entity-pages").hidden = true;
    searchButton.disabled = false;
    find("graph-new-entity").disabled = !schema.writable;
  });
}
window.addEventListener("hashchange", activate);
activate();
