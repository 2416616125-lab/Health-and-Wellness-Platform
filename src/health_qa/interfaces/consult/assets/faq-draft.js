import {control, find, node} from "./workbench-api.js?v=1";

export function setupFaqDraft({request, fileSelect, onSaved}) {
  const form = find("faq-draft");
  const page = find("faq-page");
  const quote = find("draft-quote");
  const passages = find("faq-passages");
  const feedback = find("faq-feedback");
  const trigger = find("show-passages");
  const submit = form.querySelector("button[type='submit']");
  const question = find("draft-question");
  let editedEntry;
  let passageId;
  let evidenceVersion = 0;

  function clearEvidence() {
    ++evidenceVersion;
    passageId = undefined;
    quote.value = "";
    passages.replaceChildren();
  }

  function reset() {
    const filename = fileSelect.value;
    form.reset();
    fileSelect.value = filename;
    editedEntry = undefined;
    question.readOnly = false;
    clearEvidence();
    feedback.textContent = "";
  }

  function needFile() {
    if (!fileSelect.value) throw new Error("请先选择资料文件。");
    return fileSelect.value;
  }

  const lines = id => find(id).value.split("\n").map(value => value.trim()).filter(Boolean);
  trigger.addEventListener("click", async () => {
    if (!page.reportValidity()) return;
    const version = ++evidenceVersion;
    trigger.disabled = true;
    feedback.textContent = "正在读取本页原文…";
    try {
      const filename = needFile();
      const params = new URLSearchParams({filename, page: page.value});
      const rows = await request(`/faq/passages?${params}`);
      if (version !== evidenceVersion || filename !== fileSelect.value || page.value !== params.get("page")) return;
      passages.replaceChildren(...rows.map((row, index) => {
        const details = node("details");
        const text = node("p", row.text);
        text.className = "evidence-text";
        details.append(node("summary", `原文片段 ${index + 1}`), text, control("采用此片段", () => {
          passageId = row.id;
          quote.value = row.text.slice(0, 450);
          feedback.textContent = `已采用片段 ${index + 1}，请核对逐字引文。`;
        }));
        return details;
      }));
      feedback.textContent = rows.length ? `找到 ${rows.length} 个原文片段。` : "该页没有可提取的文字。";
    } catch (error) {
      if (version === evidenceVersion) feedback.textContent = error.message;
    } finally {
      trigger.disabled = false;
    }
  });

  form.addEventListener("submit", async event => {
    event.preventDefault();
    submit.disabled = true;
    const version = evidenceVersion;
    try {
      const filename = needFile();
      if (!passageId) throw new Error("请先读取并选择原文片段。");
      const entry = {
        question: question.value, answer: find("draft-answer").value, scope: find("draft-scope").value,
        aliases: lines("draft-aliases"), keywords: lines("draft-keywords"), passage_id: passageId, quote: quote.value,
      };
      const revision = editedEntry ? {entry_id: editedEntry.id, revision: editedEntry.revision} : {};
      const result = await request("/faq", {method: "POST", body: {filename, entry, ...revision}});
      if (version === evidenceVersion) {
        if (result.saved) reset();
        feedback.textContent = result.saved ? "已保存为待审核草稿。" : "该资料中已存在相同标准问题。";
      }
      if (result.saved) onSaved?.();
    } catch (error) {
      if (version === evidenceVersion) feedback.textContent = error.message;
    } finally {
      submit.disabled = false;
    }
  });

  fileSelect.addEventListener("change", reset);
  page.addEventListener("change", () => {
    clearEvidence();
    feedback.textContent = "";
  });
  find("clear-draft")?.addEventListener("click", reset);

  function edit(row) {
    fileSelect.value = row.source;
    fileSelect.dispatchEvent(new Event("change"));
    if (!fileSelect.value) {
      feedback.textContent = "找不到该 FAQ 对应的资料文件。";
      return;
    }
    editedEntry = row;
    page.value = row.passage.page;
    passageId = row.passage.id;
    question.value = row.question;
    question.readOnly = true;
    find("draft-answer").value = row.answer;
    find("draft-scope").value = row.scope;
    find("draft-aliases").value = row.aliases.join("\n");
    find("draft-keywords").value = row.keywords.join("\n");
    quote.value = row.passage.text;
    find("draft-answer").focus();
  }

  return {edit, needFile};
}
