import { cpSync, mkdirSync, writeFileSync } from "node:fs";

mkdirSync("dist/esm/renderer", { recursive: true });
cpSync("src/renderer/index.html", "dist/esm/renderer/index.html");
cpSync("src/renderer/styles.css", "dist/esm/renderer/styles.css");
writeFileSync("dist/esm/package.json", JSON.stringify({ type: "module" }) + "\n");
