import { readFileSync } from "node:fs";
import path from "node:path";
export const fragment = (name: string) =>
  readFileSync(path.join(process.cwd(), "src/content", name), "utf8");
