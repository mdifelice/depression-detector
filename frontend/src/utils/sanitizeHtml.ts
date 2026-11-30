const ALLOWED_TAGS = new Set([
  "p",
  "br",
  "b",
  "strong",
  "i",
  "em",
  "u",
  "ul",
  "ol",
  "li",
  "a",
  "blockquote",
  "code",
  "span",
  "div",
]);

function escapeText(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function escapeAttribute(value: string): string {
  return escapeText(value).replace(/"/g, "&quot;");
}

function sanitizeNode(node: Node): string {
  if (node.nodeType === Node.TEXT_NODE) {
    return escapeText(node.textContent || "");
  }
  if (node.nodeType !== Node.ELEMENT_NODE) return "";

  const element = node as HTMLElement;
  const tag = element.tagName.toLowerCase();
  const inner = Array.from(element.childNodes).map(sanitizeNode).join("");

  if (tag === "script" || tag === "style") return "";
  if (!ALLOWED_TAGS.has(tag)) return inner;
  if (tag === "br") return "<br />";

  if (tag === "a") {
    const href = (element.getAttribute("href") || "").trim();
    const safeHref = /^(https?:|mailto:|\/)/i.test(href) ? href : "#";
    return `<a href="${escapeAttribute(safeHref)}" target="_blank" rel="noopener noreferrer">${inner}</a>`;
  }

  return `<${tag}>${inner}</${tag}>`;
}

/**
 * Renders user-authored dataset descriptions safely by keeping only a small
 * set of formatting tags and dropping attributes, scripts and event handlers.
 */
export function sanitizeHtml(html: string | null | undefined): string {
  if (!html) return "";
  const doc = new DOMParser().parseFromString(html, "text/html");
  return Array.from(doc.body.childNodes).map(sanitizeNode).join("");
}

export function htmlToText(html: string | null | undefined): string {
  if (!html) return "";
  const doc = new DOMParser().parseFromString(html, "text/html");
  return (doc.body.textContent || "").replace(/\s+/g, " ").trim();
}
