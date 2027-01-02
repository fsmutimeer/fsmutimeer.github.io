// The GitHub connector available to Muse pushes UTF-8 text only, so the
// downloadable CV is stored base64-encoded and decoded here before build/dev.
// This produces public/feroz_shah_cv.pdf byte-for-byte; the hash check fails
// the build if the encoded file is ever corrupted or truncated.
import { readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";

const EXPECTED_SHA256 = "f8f920d67836cbc684737f2a185e1e38f3e359b9631e93e389420f2325698c25";
const encoded = readFileSync(new URL("../assets/feroz_shah_cv.pdf.b64", import.meta.url), "utf8");
const pdf = Buffer.from(encoded.replace(/\s/g, ""), "base64");
const actual = createHash("sha256").update(pdf).digest("hex");
if (actual !== EXPECTED_SHA256) {
  throw new Error(`CV decode hash mismatch: expected ${EXPECTED_SHA256}, got ${actual}`);
}
writeFileSync(new URL("../public/feroz_shah_cv.pdf", import.meta.url), pdf);
console.log(`Decoded public/feroz_shah_cv.pdf (${pdf.length} bytes, sha256 verified)`);
