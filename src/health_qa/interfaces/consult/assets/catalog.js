import {setupFaqDraft} from "./faq-draft.js?v=2";
import {control, find, node, requestFrom, selectDocuments} from "./workbench-api.js?v=1";

const request = requestFrom("/api/v1/admin");
const list = find("catalog-list");
const queryForm = find("catalog-query");
const search = find("catalog-search");
const queryButton = queryForm.querySelector("button");
const pages = find("catalog-pages");
const pageStatus = find("catalog-page-status");
const previous = find("catalog-previous");
const next = find("catalog-next");
const feedback = find("catalog-feedback");
const refresh = find("refresh-catalog");
const detail = find("catalog-detail");
const edit = find("catalog-edit");
const saveFeedback = find("catalog-save-feedback");
const save = edit.querySelector("button[type='submit']");
const faqFile = find("faq-file");
const upload = find("pdf-upload");
const uploadFeedback = find("upload-feedback");
const submitIngestion = find("submit-ingestion");
const PAGE_SIZE = 5;
let documents = [];
let selected = null;
let submittedQuery = null;
let catalogVersion = 0;
let catalogPage = 0;

setupFaqDraft({request, fileSelect: faqFile});

function selectDocument(record) {
  selected = record;
  find("catalog-filename").textContent = record.filename;
  find("view-pdf").href = `/api/v1/admin/documents/${encodeURIComponent(record.filename)}/file`;
  for (const field of ["title", "category", "source", "enabled"]) {
    edit.elements.namedItem(field).value = String(record[field]);
  }
  saveFeedback.textContent = "";
  find("ingestion-feedback").textContent = "";
}

find("close-catalog-detail").addEventListener("click", () => detail.close());
detail.addEventListener("close", () => {
  const trigger = [...list.querySelectorAll("button")].find(button => button.dataset.filename === selected?.filename);
  if (!find("catalog").hidden) (trigger || search).focus({preventScroll: true});
});
find("view-passage").addEventListener("click", () => {
  if (selected && faqFile.value !== selected.filename) {
    faqFile.value = selected.filename;
    faqFile.dispatchEvent(new Event("change"));
  }
  detail.close();
});

function renderCatalog() {
  if (submittedQuery === null) {
    feedback.textContent = "输入关键词后查询，留空可查看全部资料。";
    return;
  }
  const visible = documents.filter(record => [record.title, record.category, record.source, record.filename]
    .join(" ").toLowerCase().includes(submittedQuery));
  const totalPages = Math.ceil(visible.length / PAGE_SIZE);
  catalogPage = Math.min(catalogPage, Math.max(0, totalPages - 1));
  const start = catalogPage * PAGE_SIZE;
  list.replaceChildren(...visible.slice(start, start + PAGE_SIZE).map(record => {
    const row = node("li");
    const title = node("div");
    const meta = node("p", [record.category, record.source, record.enabled ? "启用" : "停用"].filter(Boolean).join(" · "));
    meta.className = "field-note";
    title.append(node("strong", record.title), meta);
    const button = control("查看详情", () => {
      selectDocument(record);
      detail.showModal();
    });
    button.classList.add("catalog-control");
    button.setAttribute("aria-label", `查看详情：${record.title}`);
    button.dataset.filename = record.filename;
    row.append(title, button);
    return row;
  }));
  list.hidden = pages.hidden = totalPages === 0;
  previous.disabled = catalogPage === 0;
  next.disabled = catalogPage >= totalPages - 1;
  pageStatus.textContent = totalPages ? `第 ${catalogPage + 1} 页 / 共 ${totalPages} 页` : "";
  feedback.textContent = visible.length ? `共 ${visible.length} 份资料` : "没有匹配的资料。";
}

function changePage(offset, trigger, fallback) {
  catalogPage += offset;
  renderCatalog();
  list.scrollTop = 0;
  if (trigger.disabled && !fallback.disabled) fallback.focus({preventScroll: true});
}

previous.addEventListener("click", () => changePage(-1, previous, next));
next.addEventListener("click", () => changePage(1, next, previous));

async function loadCatalog() {
  const version = ++catalogVersion;
  refresh.disabled = true;
  queryButton.disabled = true;
  feedback.textContent = "正在读取资料目录…";
  try {
    const records = await request("/documents");
    if (version !== catalogVersion) return;
    documents = records;
    const previousFaqFile = faqFile.value;
    selectDocuments(faqFile, documents);
    if (faqFile.value !== previousFaqFile) faqFile.dispatchEvent(new Event("change"));
    renderCatalog();
  } catch (error) {
    if (version === catalogVersion) feedback.textContent = error.message;
  } finally {
    if (version === catalogVersion) {
      refresh.disabled = false;
      queryButton.disabled = false;
    }
  }
}

edit.addEventListener("submit", async event => {
  event.preventDefault();
  if (!selected || save.disabled) return;
  const filename = selected.filename;
  const fields = Object.fromEntries(new FormData(edit));
  save.disabled = true;
  refresh.disabled = true;
  saveFeedback.textContent = "正在保存…";
  try {
    const record = await request(`/documents/${encodeURIComponent(filename)}`, {
      method: "PUT", body: {...fields, enabled: fields.enabled === "true", revision: selected.revision},
    });
    documents = documents.map(item => item.filename === filename ? record : item);
    if (selected?.filename === filename) {
      selectDocument(record);
      saveFeedback.textContent = "已保存。";
    }
    renderCatalog();
    selectDocuments(faqFile, documents);
  } catch (error) {
    if (selected?.filename === filename) saveFeedback.textContent = error.message;
  } finally {
    save.disabled = false;
    refresh.disabled = false;
  }
});

upload.addEventListener("submit", async event => {
  event.preventDefault();
  const file = find("pdf-file").files[0];
  if (!file) return;
  const button = upload.querySelector("button");
  button.disabled = true;
  uploadFeedback.textContent = "正在上传…";
  try {
    const result = await request(`/documents?${new URLSearchParams({filename: file.name})}`, {
      method: "POST", body: file, pdf: true,
    });
    upload.reset();
    const link = node("a", "资料查询");
    link.href = "#catalog";
    link.addEventListener("click", () => { search.value = result.filename; });
    uploadFeedback.replaceChildren("PDF 已上传。可到", link, "查找这份资料并提交入库任务。");
    await loadCatalog();
  } catch (error) {
    uploadFeedback.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

submitIngestion.addEventListener("click", async () => {
  if (!selected) return;
  const filename = selected.filename;
  const status = find("ingestion-feedback");
  submitIngestion.disabled = true;
  status.textContent = "正在提交入库任务…";
  try {
    const job = await request("/ingestion-jobs", {method: "POST", body: {filename}});
    if (selected?.filename === filename) status.textContent = `入库任务 #${job.id} 已提交，维护人员可查看结果。`;
  } catch (error) {
    if (selected?.filename === filename) status.textContent = error.message;
  } finally {
    submitIngestion.disabled = false;
  }
});

queryForm.addEventListener("submit", event => {
  event.preventDefault();
  if (queryButton.disabled) return;
  submittedQuery = search.value.trim().toLowerCase();
  catalogPage = 0;
  list.scrollTop = 0;
  loadCatalog();
});
refresh.addEventListener("click", () => loadCatalog());
loadCatalog();

const faqSearch = find("faq-search");
const faqList = find("faq-library-list");
const faqStatus = find("faq-library-status");
const faqRefresh = find("refresh-faq-library");
const faqStates = {pending: "待审核", published: "已发布", disabled: "已停用", stale: "旧版本"};
let faqEntries;

function renderFAQ() {
  if (!faqEntries) return;
  const query = faqSearch.value.trim().toLowerCase();
  const visible = faqEntries.filter(row => [row.question, row.source, ...(row.aliases ?? [])].join(" ").toLowerCase().includes(query));
  faqList.replaceChildren(...visible.map(row => {
    const entry = node("details");
    const quote = node("blockquote", row.passage.text);
    quote.className = "evidence-text";
    entry.append(node("summary", `${row.question} · ${faqStates[row.status] ?? row.status}`),
      node("p", row.answer), node("p", `适用范围：${row.scope}`),
      node("p", `资料来源：${row.source} · PDF 第 ${row.passage.page} 页`), quote);
    return entry;
  }));
  faqStatus.textContent = visible.length ? `显示 ${visible.length} 条 FAQ` : query ? "没有匹配的 FAQ。" : "暂无已保存的 FAQ。";
}

async function loadFAQ() {
  if (faqRefresh.disabled) return;
  faqRefresh.disabled = true;
  faqStatus.textContent = "正在读取 FAQ…";
  try {
    faqEntries = await request("/faq");
    renderFAQ();
  } catch (error) {
    faqStatus.textContent = error.message;
  } finally {
    faqRefresh.disabled = false;
  }
}

function openFAQ() {
  if (location.hash === "#faq-library") loadFAQ();
}
faqSearch.addEventListener("input", renderFAQ);
faqRefresh.addEventListener("click", loadFAQ);
window.addEventListener("hashchange", openFAQ);
openFAQ();
