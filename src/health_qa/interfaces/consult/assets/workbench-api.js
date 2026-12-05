export const find = id => document.getElementById(id);
export const localTime = value => new Date(value).toLocaleString("zh-CN");

export function node(tag, text) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  return element;
}

export function control(label, callback) {
  const button = node("button", label);
  button.type = "button";
  button.className = "button";
  button.addEventListener("click", callback);
  return button;
}

export function requestFrom(prefix) {
  return async function request(path, {method, body, pdf = false} = {}) {
    const headers = body === undefined ? {} : {"Content-Type": pdf ? "application/pdf" : "application/json"};
    const response = await fetch(prefix + path, {method, headers, body: pdf ? body : JSON.stringify(body)});
    if (response.status === 401) window.location.replace("/login");
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(typeof data.detail === "string" ? data.detail : "操作未完成，请核对输入后重试。");
    }
    return data;
  };
}

export function selectDocuments(select, documents, preferred = select.value) {
  const placeholder = node("option", "选择 PDF");
  placeholder.value = "";
  select.replaceChildren(placeholder, ...documents.map(record => {
    const showTitle = record.title && record.title !== record.filename.replace(/\.pdf$/i, "");
    const option = node("option", showTitle ? `${record.title}（${record.filename}）` : record.filename);
    option.value = record.filename;
    return option;
  }));
  if (documents.some(record => record.filename === preferred)) select.value = preferred;
}
