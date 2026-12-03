import { createCardsTheme } from "@markmap/render";

const colors = ["#277365", "#426d98", "#986145", "#6a5d8b", "#637739", "#925772"];
const cards = createCardsTheme({ color: colors, colorDepth: 2 });

export const noteTheme = {
  ...cards,
  tokens: { ...cards.tokens, "mm-text": "#182f29", "mm-root-bg": "#174f44" },
  font: { ...cards.font, family: '"Microsoft YaHei", system-ui, sans-serif' },
  node: {
    ...cards.node,
    padding: [4, 10, 4, 10],
    minHeight: 27,
    render(node, box, context) {
      const [card, ...controls] = cards.node.render(node, box, context);
      if (context.depth === 0) {
        card.fill = card.stroke = "var(--mm-root-bg)";
      } else if (context.depth === 1) {
        card.fill = `color-mix(in srgb, ${card.stroke} 12%, white)`;
      }
      return [card, ...controls];
    },
  },
};
