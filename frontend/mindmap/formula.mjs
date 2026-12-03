import katex from "katex";

const MATHML = "http://www.w3.org/1998/Math/MathML";
const TEX_LIMIT = 4096;

export function formulaParts(text) {
  const parts = [];
  let start = 0;
  const delimited = /\\\(([\s\S]*?)\\\)|\\\[([\s\S]*?)\\\]/g;
  for (const match of text.matchAll(delimited)) {
    parts.push({ text: text.slice(start, match.index) });
    parts.push({ tex: match[1] ?? match[2], display: match[2] !== undefined });
    start = match.index + match[0].length;
  }
  parts.push({ text: text.slice(start) });
  return parts;
}

export function renderFormula(target, tex, display = false) {
  let blocked = false;
  try {
    if (tex.length <= TEX_LIMIT && tex.trim() && typeof MathMLElement !== "undefined") {
      katex.render(tex, target, {
        output: "mathml",
        displayMode: display,
        throwOnError: true,
        strict: "error",
        maxExpand: 200,
        maxSize: 16,
        trust: () => {
          blocked = true;
          return false;
        },
      });
      if (!blocked && target.getElementsByTagNameNS(MATHML, "math").length === 1) return true;
    }
  } catch (error) {
    if (!(error instanceof katex.ParseError || error instanceof RangeError)) throw error;
  }
  const fallback = document.createElement("code");
  fallback.className = "formula-source";
  fallback.textContent = tex;
  fallback.title = "暂时无法排版，已显示 LaTeX。";
  target.replaceChildren(fallback);
  return false;
}
