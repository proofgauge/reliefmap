// Run against an already started local Studio. Playwright is a test-only dependency.
const assert = require("node:assert/strict");
const { chromium, firefox, webkit } = require("playwright");

async function main() {
  const root = new URL(process.argv[2]);
  assert.equal(root.protocol, "http:");
  assert.equal(root.hostname, "127.0.0.1");
  const engine = process.env.STUDIO_BROWSER || "chromium";
  const type = { chromium, firefox, webkit }[engine];
  assert.ok([chromium, firefox, webkit].includes(type));
  const browser = await type.launch(type === chromium ? {executablePath:process.env.CHROMIUM_PATH} : {});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route =>
      new URL(route.request().url()).origin === root.origin ? route.continue() : route.abort());
    await page.goto(root.href, {waitUntil:"domcontentloaded"});
    await page.waitForLoadState("networkidle", {timeout:12000}).catch(() => {});
    for (const width of [1280, 900, 800, 768, 420, 390, 360, 320]) {
      await page.setViewportSize({width, height: 800});
      await page.evaluate(() => new Promise(resolve =>
        requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const layout = await page.evaluate(() => {
        const controls = Array.from(document.querySelectorAll("button,select,input,textarea"))
          .filter(item => item.offsetWidth && item.offsetHeight);
        return {
          page: document.documentElement.scrollWidth,
          count: controls.length,
          outside: controls.filter(item => {
            const box = item.getBoundingClientRect();
            return box.left < -1 || box.right > window.innerWidth + 1;
          }).map(item => item.id || item.textContent.trim().slice(0, 40))
        };
      });
      assert.ok(layout.count > 0, "No controls rendered");
      assert.equal(layout.page, width, "Unexpected horizontal page scroll at " + width);
      assert.deepEqual(layout.outside, [], "Offscreen controls at " + width);
    }
    const unlabelled = await page.locator("input,select,textarea").evaluateAll(fields =>
      fields.filter(field => field.type !== "hidden" && !field.labels?.length &&
        !field.getAttribute("aria-label") && !field.getAttribute("aria-labelledby"))
        .map(field => field.id || field.tagName));
    assert.deepEqual(unlabelled, [], "Missing label");
    assert.deepEqual(errors, []);
    const schemes = await page.locator("select").evaluateAll(fields =>
      fields.map(field => getComputedStyle(field).colorScheme));
    assert.ok(schemes.length > 0, "Expected a native menu");
    assert.ok(schemes.every(s => s.split(" ").includes("dark")),
      "Use a dark native menu background with the light Studio text");
    await checkPreviewQueue(page);
    assert.deepEqual(errors, []);
    console.log("Studio passed at eight widths");
  } finally {
    await browser.close();
  }
}

// Hold one request open and send a burst of slider input while it is rendering.
async function checkPreviewQueue(page) {
  let release,started,beginExport,releaseExport;
  const wait = new Promise(resolve => { release = resolve; });
  const ready = new Promise(resolve => { started = resolve; });
  const exporting = new Promise(resolve => { beginExport = resolve; });
  const holdExport = new Promise(resolve => { releaseExport = resolve; });
  const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=", "base64");
  const frames = [];
  let failNext = false;
  await page.route("**/api/frame?*", async route => {
    frames.push(new URL(route.request().url()).searchParams);
    if (frames.length === 1) {
      started();
      await wait;
      return route.abort();
    }
    if (failNext) {
      failNext = false;
      return route.abort();
    }
    await route.fulfill({contentType: "image/png", body: png});
  });
  await page.route("**/api/export", async route => {
    beginExport(route.request().postDataJSON());
    await holdExport;
    await route.fulfill({contentType:"image/png", body:png});
  });
  await page.reload({waitUntil:"domcontentloaded"});
  await ready;
  await page.evaluate(() => {
    const slider = document.getElementById("az");
    for (let i = 0; i < 50; i++) {
      slider.value = 110 + i;
      slider.dispatchEvent(new Event("input", {bubbles:true}));
    }
  });
  // Observe a complete debounce interval before releasing the superseded request.
  await page.waitForTimeout(550);
  const count = frames.length;
  release();
  assert.equal(count, 1, "Slider changes must wait for the in-flight request");
  await page.waitForFunction(() => document.querySelector("#view").naturalWidth === 1);
  assert.equal(frames.length, 2);
  assert.equal(frames[1].get("azimuth"), "159");
  assert.equal(frames[1].has("small"), false);
  assert.equal(await page.locator("#retry").isVisible(), false);
  failNext = true;
  await page.locator("#contours").click();
  await page.locator("#retry").click();
  await page.waitForFunction(() => !document.querySelector("#busy").classList.contains("on"));
  assert.equal(frames.length, 4);
  assert.equal(frames[3].get("azimuth"), "159");
  assert.equal(frames[3].get("contours"), "0");
  await page.evaluate(() => {
    HTMLAnchorElement.prototype.click = function() { window.savedFilename = this.download; };
  });
  await page.click("#export");
  const body = await exporting;
  await page.click('[data-name="caldera-lake"]');
  releaseExport();
  await page.waitForFunction(() => !!window.savedFilename);
  assert.equal(await page.evaluate(() => window.savedFilename), "reliefmap-" + body.preset + ".png");
  assert.equal(body.preset, "swiss-alps");
  console.log("Slow preview, 50 slider inputs, retry and export snapshot passed");
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
