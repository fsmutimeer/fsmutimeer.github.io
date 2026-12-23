/* Decode data-URI images into real files under public/, then rewrite the
   JSON maps to point at those files. Run once locally and commit the
   binaries:  node scripts/extract-images.mjs && git add public/images public/photos public/personal.json
   (The Muse GitHub connector can only push UTF-8 text, so binaries
   cannot be pushed through it.) */
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
const decode = (uri, path) => {
  const m = uri.match(/^data:image\/\w+;base64,(.*)$/s);
  if (!m) return uri;
  writeFileSync(path, Buffer.from(m[1], "base64"));
  return "/" + path.replace(/^public\//, "");
};
mkdirSync("public/images", { recursive: true });
mkdirSync("public/photos/img", { recursive: true });
const personal = JSON.parse(readFileSync("public/personal.json", "utf8"));
for (const [name, uri] of Object.entries(personal))
  personal[name] = decode(uri, `public/images/${name}`);
writeFileSync("public/personal.json", JSON.stringify(personal));
const years = JSON.parse(readFileSync("public/photos/index.json", "utf8"));
for (const y of years) {
  const items = JSON.parse(readFileSync(`public/photos/${y}.json`, "utf8"));
  items.forEach((p, i) => { p.img = decode(p.img, `public/photos/img/${y}-${i}.jpg`); });
  writeFileSync(`public/photos/${y}.json`, JSON.stringify(items));
}
console.log("Done. Commit public/images, public/photos/img and the rewritten JSON.");
