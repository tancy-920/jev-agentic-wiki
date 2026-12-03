function label(text) {
  return text.trim().replace(/[\r\n\t]+/g, " ")
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/[\\`*_{}\[\]()#+!~|.\-]/g, "\\$&");
}

function markdownTable(header, rows) {
  const line = cells => "| " + cells.join(" | ") + " |";
  return [line(header), line(header.map(() => "---")), ...rows.map(line)].join("\n");
}

function documentContent(kind, content, missing, format = label) {
  if (!content) return missing;
  if (kind === "equation") {
    const fence = "`".repeat(1 + Math.max(2, ...(content.match(/`+/g) || []).map(part => part.length)));
    return `${fence}latex\n${content}\n${fence}`;
  }
  if (kind === "table") {
    const rows = content.split("\n").map(row => row.split("\t"));
    const width = Math.max(...rows.map(row => row.length));
    if (width <= 80) {
      const cells = row => Array.from({length: width}, (_, index) => format(row[index] || ""));
      return markdownTable(cells(rows[0]), rows.slice(1).map(cells));
    }
  }
  return content.split(/\r?\n/).map(format).join("  \n");
}

function pdfTableRows(tables, draftId, value) {
  const rows = text => text.split("\n").map(row => row.split("\t"));
  const originals = tables.map(node => rows(node.source.text));
  const edited = tables.map(node => rows((node.id === draftId ? value : node.pdf_content) ?? node.source.text));
  const width = originals[0][0].length;
  if (width < 2 || width >= 80 || [...originals, ...edited].some(page => page.some(row => row.length !== width))) {
    return null;
  }
  const first = originals[0][0];
  const repeated = originals.map((page, index) => index > 0 && page.length > 1 &&
    first.every(cell => cell.trim()) && sameRow(page[0], first));
  return { edited, repeated, hasHeader: repeated.includes(true), width };
}

function sameRow(row, other) {
  return row.every((cell, col) => cell.trim() === other[col].trim());
}

function splitRow(tables, data, index) {
  if (!data || index < 1) return null;
  const { edited, repeated, hasHeader } = data;
  const previous = tables[index - 1].source;
  const next = tables[index].source;
  const first = Number(repeated[index]);
  const previousRows = edited[index - 1];
  const previousHeader = index === 1 ? hasHeader : repeated[index - 1] && sameRow(previousRows[0], edited[0][0]);
  if (previous.page + 1 !== next.page || (previousHeader && previousRows.length === 1)) return null;
  const head = previousRows.at(-1);
  const tail = edited[index][first];
  if (!tail || (first && !sameRow(edited[index][0], edited[0][0]))) return null;
  if (!head[0].trim() || tail[0].trim() || !tail.slice(1).some(cell => cell.trim())) return null;
  return { previous, next, head, tail, first, last: previousRows.length - 1 };
}

export function pdfSplitRow(nodes, node, draft) {
  const start = node?.source?.table_start;
  if (!start) return null;
  const tables = nodes.filter(item => item.id === start || item.source?.table_start === start)
    .sort((a, b) => a.source.page - b.source.page);
  return splitRow(tables, pdfTableRows(tables, node.id, draft), tables.indexOf(node));
}

function continuedPdfTable(tables) {
  const data = pdfTableRows(tables);
  if (!data) return null;
  const { edited, repeated, hasHeader, width } = data;
  const header = hasHeader ? edited[0][0] : Array.from({length: width}, (_, col) => `第 ${col + 1} 列`);
  const body = [];
  edited.forEach((page, index) => {
    let start = Number(index === 0 ? hasHeader : repeated[index] && sameRow(page[0], header));
    const number = tables[index].source.page;
    const join = tables[index].pdf_join_row;
    const previousRow = body.at(-1);
    if (join != null && join === start && previousRow?.pages.at(-1) === number - 1 && splitRow(tables, data, index)) {
      previousRow.cells = previousRow.cells.map((cell, col) => [cell, page[start][col]].join(" ").trim());
      previousRow.pages.push(number);
      start++;
    }
    for (const row of page.slice(start)) body.push({ cells: row, pages: [number] });
  });
  return markdownTable([...header.map(label), "原页"], body.map(row => [...row.cells.map(label), row.pages.join("、")]));
}

function pdfDetails(graph) {
  if (!graph.pdf_pages?.length) return "";
  const sections = ["## PDF 原文与校对"];
  const continuations = new Map();
  const included = new Set();
  for (const node of graph.nodes) {
    const start = node.source?.table_start;
    if (!start) continue;
    if (!continuations.has(start)) continuations.set(start, []);
    continuations.get(start).push(node);
  }
  for (const page of graph.pdf_pages) {
    const nodes = graph.nodes.filter(node => node.source?.page === page && !included.has(node.id));
    if (!nodes.length) continue;
    sections.push(`### 第 ${page} 页`);
    for (const node of nodes) {
      const { kind, text } = node.source;
      const tails = continuations.get(node.id) || [];
      const together = tails.length && continuedPdfTable([node, ...tails.sort((a, b) => a.source.page - b.source.page)]);
      if (together) tails.forEach(tail => included.add(tail.id));
      sections.push(`**${label(node.text)}**`, together || documentContent(kind, node.pdf_content ?? text, "见 PDF 原页。"));
    }
  }
  return "\n" + sections.join("\n\n") + "\n";
}

function wordDetails(graph) {
  if (graph.source_origin !== "word") return "";
  const sections = ["## Word 原文与校对"];
  if (graph.word_partial) sections.push("有些公式、图片或其他内容需要对照原 Word 文件。");
  const nodes = graph.nodes.filter(node => node.source?.block).sort((a, b) => a.source.block - b.source.block);
  for (const node of nodes) {
    const { kind, text, ordinal, images = [] } = node.source;
    const location = kind === "table" ? `表格 ${ordinal}` : `第 ${ordinal} 段`;
    const seen = new Set();
    const literal = value => label(value).replaceAll("$", "\\$");
    const image = (ref, index) => `![${label(ref.alt || `图片 ${index + 1}`)}](images/${ref.filename})`;
    const format = value => value.trim().split(/(\\\([^\n]*?\\\)|〔图片 \d+〕)/u).map((part, index) => {
      if (!(index % 2)) {
        if (part && !part.trim()) return " ";
        return (part.startsWith(" ") ? " " : "") + literal(part) + (part.endsWith(" ") ? " " : "");
      }
      const marker = /^〔图片 (\d+)〕$/u.exec(part);
      if (!marker) {
        const math = part.slice(2, -2).replace(/\\\|/g, "\\Vert ").replaceAll("|", "\\vert ")
          .replaceAll("<", "\\lt ").replaceAll(">", "\\gt ");
        return /(^|[^\\])\$/.test(math) ? literal(part) : "$" + math + "$";
      }
      const indexInBlock = Number(marker[1]) - 1;
      const ref = images[indexInBlock];
      if (!ref) return literal(part);
      seen.add(indexInBlock);
      return image(ref, indexInBlock);
    }).join("");
    sections.push(`**${location}**`,
      documentContent(kind, node.word_content ?? text, "此处无正文文字。", format));
    images.forEach((ref, index) => { if (!seen.has(index)) sections.push(image(ref, index)); });
  }
  return "\n" + sections.join("\n\n") + "\n";
}

export function graphMarkdown(graph, linkLabels = {}) {
  const title = graph.nodes.find(node => node.relation === "title");
  const nodes = new Map(graph.nodes.map(node => [node.id, node]));
  const children = new Map();
  for (const node of graph.nodes) {
    if (node === title) continue;
    if (!children.has(node.parent)) children.set(node.parent, []);
    children.get(node.parent).push(node);
  }
  const lines = [];
  const nodeAtOffset = new Map();
  let offset = 0;
  function write(line, node) {
    if (node) nodeAtOffset.set(offset + line.search(/\S/), node.id);
    lines.push(line);
    offset += line.length + 1;
  }
  function branch(node, depth) {
    if (depth === 1) write("");
    const prefix = depth === 1 ? "## " : `${"  ".repeat(depth - 2)}- `;
    write(prefix + label(node.text), node);
    for (const child of children.get(node.id) || []) branch(child, depth + 1);
  }
  write("# " + label(title?.text || "笔记图谱"), title);
  for (const root of children.get(title?.id ?? null) || []) branch(root, 1);
  if (title && children.has(null)) {
    write("");
    write("## 未归类");
    for (const root of children.get(null)) branch(root, 2);
  }
  const outline = lines.join("\n") + "\n";
  const links = graph.links || [];
  const relations = links.map(link => `- ${label(nodes.get(link.source).text)} → **${label(linkLabels[link.kind] || link.kind)}** → ${label(nodes.get(link.target).text)}（依据：${label(nodes.get(link.evidence).text)}）`);
  const document = outline + (relations.length ? "\n## 概念关系\n\n" + relations.join("\n") + "\n" : "")
    + pdfDetails(graph) + wordDetails(graph);
  return { outline, document, nodeAtOffset };
}
