import { parse } from "@markmap/parse";
import { Markmap, resolveViewOptions } from "@markmap/view";
import { zipSync } from "fflate";
import { graphMarkdown } from "./markdown.mjs";
import { NoteMapSVG } from "./svg.mjs";
import { noteTheme } from "./theme.mjs";

export { graphMarkdown };
export { pdfSplitRow } from "./markdown.mjs";

export function wordMarkdownZip(markdown, images) {
  const entries = { "note.md": new TextEncoder().encode(markdown),
                    images: Object.fromEntries(images) };
  return zipSync(entries, { level: 0 });
}

export function mount(svg, onSelect, onZoom) {
  let graph;
  let layout;
  let selected;
  let tree;
  let visibleTree;
  let visibleCount;
  const nodesById = new Map();
  let view;

  function highlight() {
    for (const group of svg.querySelectorAll("[data-node-id]")) {
      group.toggleAttribute("data-map-root", group.getAttribute("data-node-id") === visibleTree?.id);
      group.toggleAttribute("data-selected", group.getAttribute("data-node-id") === `note-${selected}`);
    }
  }

  svg.addEventListener("click", event => {
    const target = view?.hitAt(...view.layoutPoint(event.clientX, event.clientY));
    const id = target?.kind === "node" && /^note-(\d+)$/.exec(target.nodeId);
    if (id) onSelect(Number(id[1]));
  });
  new ResizeObserver(() => {
    if (svg.clientWidth && svg.clientHeight) view?.fit();
  }).observe(svg);

  return {
    show(next, nextLayout, reset = false, branch = "") {
      const differentGraph = graph !== next;
      if (differentGraph) {
        const { outline, nodeAtOffset } = graphMarkdown(next);
        tree = parse(outline).root;
        nodesById.clear();
        function identify(node, depth) {
          const id = nodeAtOffset.get(node.position?.start);
          if (id !== undefined) {
            node.id = `note-${id}`;
            nodesById.set(id, node);
          }
          if (depth <= 1) node.content = [{ type: "strong", children: node.content }];
          node.children.forEach(child => identify(child, depth + 1));
        }
        identify(tree, 0);
      }
      const root = nodesById.get(Number(branch)) || tree;
      if (differentGraph || layout !== nextLayout || root !== visibleTree) {
        const { options } = resolveViewOptions({ theme: noteTheme }, {
          layout: nextLayout, wrapWidth: 272, levelGap: 36, siblingGap: 8, fitPadding: 22,
          fitMaxScale: 1.08, minScale: .035, maxScale: 4, duration: 0,
        });
        visibleTree = root;
        function count(node) {
          return Number(/^note-\d+$/.test(node.id)) + node.children.reduce((total, child) => total + count(child), 0);
        }
        visibleCount = count(root);
        if (view) view.setTree(root, options);
        else {
          view = Markmap.create(new NoteMapSVG(svg), root, options);
          view.on("render", highlight);
          view.on("zoom", value => onZoom(value.k));
        }
        graph = next;
        layout = nextLayout;
        if (differentGraph) view.expandAll();
        reset = true;
      }
      if (reset) view.fit();
      onZoom(view.transform.k);
      return visibleCount;
    },
    select(id, center = false) {
      selected = id;
      const focused = center && id != null && view?.focusNode(`note-${id}`, {
        scale: Math.max(.85, view.transform.k), animate: false,
      });
      highlight();
      return focused;
    },
    fitAll() {
      view?.expandAll();
      view?.fit();
    },
    zoom(factor) {
      view?.zoomBy(factor);
    },
  };
}
