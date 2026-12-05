import {find, localTime, node, requestFrom} from "./workbench-api.js?v=1";

const request = requestFrom("/api/v1/maintenance");
const names = {
  title: "名称", category: "分类", source: "来源", enabled: "启用状态", notice: "通知",
  health_examples: "亚健康示例", product_examples: "保健品示例", status: "处理状态",
  document: "资料变更", business_settings: "咨询页设置", incident: "运行异常",
};
const incidentStates = {open: "待处理", investigating: "处理中", resolved: "已解决"};

const feedbackList = find("answer-feedback-list");
const feedbackStatus = find("answer-feedback-status");
const refreshFeedback = find("refresh-answer-feedback");
const olderFeedback = find("older-answer-feedback");
let oldestFeedback;

async function loadAnswerFeedback(older = false) {
  if (refreshFeedback.disabled) return;
  refreshFeedback.disabled = olderFeedback.disabled = true;
  try {
    const rows = await request(older ? `/answer-feedback?before=${oldestFeedback}` : "/answer-feedback");
    if (!older) feedbackList.replaceChildren();
    for (const row of rows) {
      const details = node("details");
      details.append(node("summary", `${localTime(row.created_at)} · ${row.reporter} · ${row.question}`));
      for (const [label, value] of [["问题", row.question], ["答复", row.answer], ["反馈留言", row.comment || "未填写"]]) {
        details.append(node("strong", label), node("p", value));
      }
      feedbackList.append(details);
    }
    oldestFeedback = rows.at(-1)?.id;
    olderFeedback.hidden = rows.length < 30;
    feedbackStatus.textContent = feedbackList.childElementCount ? "" : "暂无答复反馈。";
  } catch (error) {
    feedbackStatus.textContent = error.message;
  } finally {
    refreshFeedback.disabled = olderFeedback.disabled = false;
  }
}
refreshFeedback.addEventListener("click", () => loadAnswerFeedback());
olderFeedback.addEventListener("click", () => loadAnswerFeedback(true));
function openAnswerFeedback() {
  if (location.hash === "#answer-feedback") loadAnswerFeedback();
}
window.addEventListener("hashchange", openAnswerFeedback);
openAnswerFeedback();

function auditValue(value) {
  if (typeof value === "boolean") return value ? "启用" : "停用";
  if (Array.isArray(value)) return value.join(" / ") || "空";
  return incidentStates[value] || value || "空";
}

async function loadHistory() {
  const target = find("history-list");
  const feedback = find("history-feedback");
  try {
    const rows = await request("/history");
    feedback.textContent = rows.length ? "" : "暂无操作记录。";
    target.replaceChildren(...rows.map(row => {
      const details = node("details");
      const list = node("ul");
      for (const [field, change] of Object.entries(row.detail)) {
        const text = typeof change === "object" && change !== null && "before" in change
          ? `${auditValue(change.before)} → ${auditValue(change.after)}` : auditValue(change);
        list.append(node("li", `${names[field] || field}：${text}`));
      }
      details.append(node("summary", `${localTime(row.time)} · ${row.actor} · ${names[row.action]} · ${row.target}`), list);
      return details;
    }));
  } catch (error) {
    feedback.textContent = error.message;
  }
}

const settings = find("business-settings");
const settingsFeedback = find("settings-feedback");
const settingsSubmit = settings.querySelector("button");
const notice = find("setting-notice");
const health = find("setting-health");
const products = find("setting-products");
let settingsRevision;

function displaySettings(state) {
  settingsRevision = state.revision;
  notice.value = state.notice;
  health.value = state.health_examples.join("\n");
  products.value = state.product_examples.join("\n");
}

settingsSubmit.disabled = true;
request("/settings").then(state => {
  displaySettings(state);
  settingsSubmit.disabled = false;
}).catch(error => { settingsFeedback.textContent = error.message; });
settings.addEventListener("submit", async event => {
  event.preventDefault();
  settingsSubmit.disabled = true;
  const lines = field => field.value.split("\n").map(line => line.trim()).filter(Boolean);
  try {
    displaySettings(await request("/settings", {method: "PUT", body: {revision: settingsRevision, notice: notice.value,
      health_examples: lines(health), product_examples: lines(products)}}));
    settingsFeedback.textContent = "已保存。";
    await loadHistory();
  } catch (error) {
    settingsFeedback.textContent = error.message;
  } finally {
    settingsSubmit.disabled = false;
  }
});

find("refresh-history").addEventListener("click", loadHistory);
document.addEventListener("document:updated", loadHistory);
loadHistory();

const logSearch = find("log-search");
const logLevel = find("log-level");
const logFeedback = find("logs-feedback");
const refreshLogs = find("refresh-logs");
let logs = [];

function renderLogs() {
  const query = logSearch.value.trim().toLowerCase();
  const visible = logs.filter(entry => (!logLevel.value || entry.level === logLevel.value)
    && `${entry.module} ${entry.message}`.toLowerCase().includes(query));
  find("log-list").replaceChildren(...visible.map(entry => {
    const item = node("li");
    const time = node("time", localTime(entry.time));
    time.dateTime = entry.time;
    const meta = node("div");
    meta.className = "log-meta";
    const badge = node("span", {ERROR: "错误", WARNING: "告警", INFO: "追踪"}[entry.level] || entry.level);
    badge.className = "status-pill";
    badge.dataset.state = {ERROR: "unavailable", WARNING: "degraded", INFO: "ready"}[entry.level] || "ready";
    meta.append(time, badge, node("code", entry.module));
    item.append(meta, node("p", entry.message));
    return item;
  }));
  logFeedback.textContent = visible.length ? `显示 ${visible.length} 条日志`
    : logs.length ? "没有匹配的日志。" : "当前服务进程暂无应用日志。";
}

async function loadLogs() {
  refreshLogs.disabled = true;
  try {
    logs = await request("/logs");
    renderLogs();
  } catch (error) {
    logFeedback.textContent = error.message;
  } finally {
    refreshLogs.disabled = false;
  }
}

logSearch.addEventListener("input", renderLogs);
logLevel.addEventListener("change", renderLogs);
refreshLogs.addEventListener("click", loadLogs);
loadLogs();
