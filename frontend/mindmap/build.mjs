import { build } from "esbuild";
import { themeCSS } from "@markmap/render";
import { readdir, readFile, writeFile } from "node:fs/promises";
import { noteTheme } from "./theme.mjs";

const bundles = await Promise.all([
  ["view.mjs", "map.bundle.js", "WikiMindmap"],
  ["formula.mjs", "formula.bundle.js", "WikiFormula"],
].map(([entry, outfile, globalName]) => build({
  entryPoints: [entry], outfile, globalName,
  bundle: true, format: "iife", target: "es2022", minify: true, legalComments: "eof", metafile: true,
})));
const packages = new Set(bundles.flatMap(result => Object.keys(result.metafile.inputs)).map(file =>
  file.match(/^node_modules\/((?:@[^/]+\/)?[^/]+)/)?.[1]).filter(Boolean));
const notices = [];
for (const name of [...packages].sort()) {
  const dir = `node_modules/${name}`;
  const { version } = JSON.parse(await readFile(`${dir}/package.json`, "utf8"));
  const file = (await readdir(dir)).find(file => /^(licen[cs]e|copying)(\.|$)/i.test(file));
  let license;
  if (file) license = await readFile(`${dir}/${file}`, "utf8");
  else if (name === "format" && version === "0.2.2") {
    const readme = await readFile(`${dir}/Readme.md`, "utf8");
    const mit = await readFile("node_modules/@markmap/view/LICENSE", "utf8");
    license = `MIT License\n\n${readme.match(/^Copyright .+$/m)[0]}\n\n${mit.slice(mit.indexOf("Permission is hereby"))}`;
  } else throw new Error(`License file missing for ${name}`);
  notices.push(`${name} ${version}\n\n${license.trim()}`);
}
await writeFile("THIRD-PARTY-LICENSES.txt", notices.join("\n\n---\n\n") + "\n");
await writeFile("map.theme.css", themeCSS(noteTheme, "light", "#mindmap-svg") + "\n");
