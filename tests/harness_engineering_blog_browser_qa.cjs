"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

const SITE_URL = process.env.SITE_URL || "http://127.0.0.1:4000";
const PAGE_PATH = "/posts/2026-08-24-blog-harness-engineering-self-improvement/";
const PAGE_URL = new URL(PAGE_PATH, SITE_URL).toString();
const SOURCE_URL = "https://lilianweng.github.io/posts/2026-07-04-harness/";
const CHROME_PATH = process.env.CHROME_PATH
  || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const ARTIFACT_DIR = path.join(process.cwd(), "tmp", "harness-engineering-blog-qa");
const INTERNAL_ORIGIN = new URL(SITE_URL).origin;

function isOptionalExternalUrl(rawUrl) {
  try {
    const url = new URL(rawUrl);
    if (url.origin === INTERNAL_ORIGIN) return false;
    return (
      url.hostname === "fonts.googleapis.com"
      || url.hostname === "fonts.gstatic.com"
      || url.hostname === "cdnjs.cloudflare.com"
      || url.hostname === "cdn.jsdelivr.net"
    );
  } catch (error) {
    return false;
  }
}

function bindCollectors(page) {
  const requestFailures = [];
  const badResponses = [];
  const consoleErrors = [];
  const pageErrors = [];

  page.on("requestfailed", (request) => {
    if (!isOptionalExternalUrl(request.url())) {
      requestFailures.push(`${request.method()} ${request.url()}`);
    }
  });
  page.on("response", (response) => {
    if (response.status() >= 400 && !isOptionalExternalUrl(response.url())) {
      badResponses.push(`${response.status()} ${response.url()}`);
    }
  });
  page.on("console", (message) => {
    if (message.type() !== "error") return;
    const sourceUrl = message.location().url || "";
    if (sourceUrl && isOptionalExternalUrl(sourceUrl)) return;
    consoleErrors.push(message.text());
  });
  page.on("pageerror", (error) => pageErrors.push(error.message));

  return { requestFailures, badResponses, consoleErrors, pageErrors };
}

function assertCollectorsEmpty(collectors, label) {
  assert.deepEqual(collectors.requestFailures, [], `${label} had failed requests`);
  assert.deepEqual(collectors.badResponses, [], `${label} had HTTP errors`);
  assert.deepEqual(collectors.consoleErrors, [], `${label} had console errors`);
  assert.deepEqual(collectors.pageErrors, [], `${label} had runtime errors`);
}

async function waitForStablePage(page) {
  await page.waitForLoadState("load");
  await page.evaluate(async () => {
    if (document.fonts?.ready) await document.fonts.ready;
    await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  });
}

async function checkArticle(browser, config) {
  const context = await browser.newContext({
    viewport: config.viewport,
    colorScheme: config.theme,
    isMobile: config.viewport.width <= 440,
    hasTouch: config.viewport.width <= 440,
    storageState: {
      cookies: [],
      origins: [{
        origin: INTERNAL_ORIGIN,
        localStorage: [{ name: "theme", value: config.theme }],
      }],
    },
  });
  const page = await context.newPage();
  const collectors = bindCollectors(page);
  const response = await page.goto(PAGE_URL, { waitUntil: "domcontentloaded" });

  assert.equal(response.status(), 200, `${config.label} article must return HTTP 200`);
  await page.locator(".page__content").waitFor({ state: "visible" });
  await waitForStablePage(page);
  assert.match(
    await page.locator("h1").first().textContent(),
    /^面向自我改进的 Harness 工程$/,
    `${config.label} must show the article title`,
  );
  assert.equal(
    await page.locator("article.page--post h1").count(),
    1,
    `${config.label} must not duplicate the layout-provided article title`,
  );
  assert.ok(
    await page.locator(`a[href="${SOURCE_URL}"]`).count() >= 2,
    `${config.label} must show source attribution in the introduction and references`,
  );
  assert.equal(await page.locator(".page__content img").count(), 18, `${config.label} must render all 18 figures`);
  assert.equal(await page.locator(".page__content table").count(), 1, `${config.label} must render the original tool table`);
  assert.equal(
    await page.locator(".page__content img").evaluateAll((images) => images.filter((image) => !image.complete || image.naturalWidth === 0).length),
    0,
    `${config.label} must load every figure`,
  );
  assert.equal(
    await page.locator("html").getAttribute("data-theme"),
    config.theme,
    `${config.label} must resolve the requested theme`,
  );

  const layout = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    clientWidth: document.documentElement.clientWidth,
    articleWidth: document.querySelector("article.page--post").getBoundingClientRect().width,
  }));
  assert.equal(layout.scrollWidth, layout.clientWidth, `${config.label} must not overflow horizontally`);
  assert.ok(layout.articleWidth > 0, `${config.label} article must have a visible width`);

  fs.mkdirSync(ARTIFACT_DIR, { recursive: true });
  await page.screenshot({
    path: path.join(ARTIFACT_DIR, `${config.label}.png`),
    fullPage: true,
  });

  assertCollectorsEmpty(collectors, config.label);
  await context.close();
}

async function checkWritingIndex(browser) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const collectors = bindCollectors(page);
  const response = await page.goto(new URL("/writing/", SITE_URL).toString(), {
    waitUntil: "domcontentloaded",
  });

  assert.equal(response.status(), 200, "Writing index must return HTTP 200");
  await page.locator(".blog-filter-layout").waitFor({ state: "visible" });
  await waitForStablePage(page);

  const link = page.locator(`a[href="${PAGE_PATH}"]`);
  assert.equal(await link.count(), 1, "Writing index must contain one link to the new article");
  assert.match(await link.textContent(), /面向自我改进的 Harness 工程/);
  assertCollectorsEmpty(collectors, "writing-index");
  await page.close();
}

async function main() {
  const browser = await chromium.launch({ headless: true, executablePath: CHROME_PATH });
  try {
    await checkArticle(browser, {
      label: "desktop-light",
      theme: "light",
      viewport: { width: 1440, height: 1000 },
    });
    await checkArticle(browser, {
      label: "desktop-dark",
      theme: "dark",
      viewport: { width: 1440, height: 1000 },
    });
    await checkArticle(browser, {
      label: "mobile-light",
      theme: "light",
      viewport: { width: 390, height: 844 },
    });
    await checkWritingIndex(browser);
    console.log("Harness engineering blog browser QA passed");
  } finally {
    await browser.close();
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
