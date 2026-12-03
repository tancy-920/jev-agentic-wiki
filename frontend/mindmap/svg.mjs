const namespace = "http://www.w3.org/2000/svg";

function svgElement(tag, attrs = {}, styles = {}) {
  const node = document.createElementNS(namespace, tag);
  for (const [name, value] of Object.entries(attrs)) {
    if (value != null) node.setAttribute(name, value);
  }
  for (const [name, value] of Object.entries(styles)) {
    if (value != null) node.style.setProperty(name, value);
  }
  return node;
}

function draw(primitive) {
  const { x, y, stroke, strokeWidth } = primitive;
  const paint = { fill: primitive.fill ?? "none", stroke, "stroke-width": strokeWidth };
  switch (primitive.kind) {
    case "group": {
      const group = svgElement("g", {
        transform: primitive.transform && `matrix(${primitive.transform.join(" ")})`,
        opacity: primitive.opacity,
        "data-node-id": primitive.key?.startsWith("node:") ? primitive.nodeId : null,
      });
      group.append(...primitive.children.map(draw).filter(Boolean));
      return group;
    }
    case "rect":
      return svgElement("rect", { x, y, width: primitive.w, height: primitive.h, rx: primitive.r }, paint);
    case "path":
      return svgElement("path", { d: primitive.d }, paint);
    case "text": {
      const text = svgElement("text", { transform: `translate(${x} ${y})` });
      text.setAttributeNS("http://www.w3.org/XML/1998/namespace", "xml:space", "preserve");
      for (const run of primitive.runs) {
        const span = svgElement("tspan", { x: run.x, y: run.y }, {
          "font-family": run.font.family, "font-size": `${run.font.size}px`,
          "font-weight": run.font.weight, "font-style": run.font.style, fill: run.fill,
        });
        span.textContent = run.text;
        text.append(span);
      }
      return text;
    }
    default:
      return null;
  }
}

export class NoteMapSVG {
  constructor(element) {
    this.element = element;
    this.drawing = svgElement("g", { class: "mindmap-drawing" });
    element.append(this.drawing);
  }

  // The page loads fixed theme tokens as a local stylesheet.
  setCSS() {}

  draw(primitives) {
    const visible = primitives.filter(primitive => !primitive.backends || primitive.backends.includes("svg"));
    this.drawing.replaceChildren(...visible.map(draw).filter(Boolean));
  }

  setTransform({ k, x, y }) {
    this.drawing.setAttribute("transform", `translate(${x} ${y}) scale(${k})`);
  }

  destroy() {
    this.drawing.remove();
  }
}
