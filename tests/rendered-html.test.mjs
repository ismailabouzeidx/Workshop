import assert from "node:assert/strict";
import { access, readFile, stat } from "node:fs/promises";
import test from "node:test";

const templateRoot = new URL("../", import.meta.url);

async function render() {
  const workerUrl = new URL("../dist/server/index.js", import.meta.url);
  workerUrl.searchParams.set("test", `${process.pid}-${Date.now()}`);
  const { default: worker } = await import(workerUrl.href);

  return worker.fetch(
    new Request("http://localhost/", {
      headers: { accept: "text/html" },
    }),
    {
      ASSETS: {
        fetch: async () => new Response("Not found", { status: 404 }),
      },
    },
    {
      waitUntil() {},
      passThroughOnException() {},
    },
  );
}

test("server-renders the Workshop mjlab workspace", async () => {
  const response = await render();
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type") ?? "", /^text\/html\b/i);

  const html = await response.text();
  assert.match(html, /<title>Workshop — Agentic mjlab Studio<\/title>/i);
  assert.match(html, /Workshop/);
  assert.match(html, /Loading mjlab registry/);
  assert.match(html, /Manager graph/i);
  assert.match(html, /Registered G1 tasks/i);
  assert.match(html, /RSL-RL training/i);
  assert.match(html, /Assistant/);
  assert.match(html, /Message Workshop/);
  assert.match(html, /LLM-directed/);
  assert.doesNotMatch(html, /Spawn a G1 at the origin/);
  assert.doesNotMatch(html, /codex-preview|react-loading-skeleton|Building your site/i);
});

test("starter preview assets are removed", async () => {
  await assert.rejects(access(new URL("app/_sites-preview", templateRoot)));
  await assert.rejects(access(new URL("public/_sites-preview", templateRoot)));
});

test("ships the real Menagerie Unitree G1 model", async () => {
  const modelUrl = new URL("public/models/unitree-g1/unitree-g1.glb", templateRoot);
  const modelStat = await stat(modelUrl);
  const header = await readFile(modelUrl, { encoding: null, flag: "r" });
  const viewportSource = await readFile(
    new URL("components/scene-viewport.tsx", templateRoot),
    "utf8",
  );

  assert.ok(modelStat.size > 7_000_000);
  assert.equal(header.subarray(0, 4).toString("ascii"), "glTF");
  assert.equal(header.readUInt32LE(4), 2);
  assert.match(viewportSource, /useGLTF\(UNITREE_G1_MODEL\)/);
  assert.doesNotMatch(viewportSource, /function RobotPart/);
});
