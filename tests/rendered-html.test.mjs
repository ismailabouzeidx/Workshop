import assert from "node:assert/strict";
import { access } from "node:fs/promises";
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

test("server-renders the Workshop interactive scene interface", async () => {
  const response = await render();
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type") ?? "", /^text\/html\b/i);

  const html = await response.text();
  assert.match(html, /<title>Workshop — Agentic MuJoCo Scene Lab<\/title>/i);
  assert.match(html, /Workshop/);
  assert.match(html, /Navigation Environment/);
  assert.match(html, /Navigation scene/);
  assert.match(html, /Browser viewport/);
  assert.match(html, /Assistant/);
  assert.match(html, /Scene objects/i);
  assert.match(html, /Message Workshop/);
  assert.match(html, /LLM-directed/);
  assert.doesNotMatch(html, /Native MuJoCo viewer/);
  assert.doesNotMatch(html, /codex-preview|react-loading-skeleton|Building your site/i);
});

test("starter preview assets are removed", async () => {
  await assert.rejects(access(new URL("app/_sites-preview", templateRoot)));
  await assert.rejects(access(new URL("public/_sites-preview", templateRoot)));
});
