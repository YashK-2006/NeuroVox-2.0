// Each cold audit includes real gateway rendering. Enter the public demo via its actual button.
import lighthouse from "lighthouse";
import desktop from "lighthouse/core/config/desktop-config.js";
import { launch } from "chrome-launcher";
import puppeteer from "puppeteer-core";
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
const out = fileURLToPath(
  new URL("../../Runtime Images/ui-overhaul/", import.meta.url),
);
const base = process.argv[2] || "http://localhost:8595";
const routes = [
  "signin",
  "dashboard",
  "history",
  "guide",
  "voice",
  "study",
  "results",
  "story",
  "styleguide",
  "terms",
  "privacy",
  "admin-login",
];
const results = {};
for (const route of routes) {
  const chrome = await launch({ chromeFlags: ["--headless", "--no-sandbox"] });
  try {
    const browser = await puppeteer.connect({
      browserURL: `http://localhost:${chrome.port}`,
    });
    const page = await browser.newPage();
    const isPublic = ["signin", "privacy", "terms", "admin-login"].includes(
      route,
    );
    await page.evaluateOnNewDocument(
      (destination, enterDemo) => {
        if (window !== top) return;
        const timer = setInterval(() => {
          const elements = [document];
          for (const root of elements) {
            const panel = root.querySelector(".gateway");
            if (enterDemo && panel && !panel.dataset.auditEntered) {
              panel.dataset.auditEntered = "true";
              panel.querySelector(".demo").click();
            }
            const workspace = root.querySelector("#voicePage");
            if (enterDemo && workspace && workspace.closest(".nv").workspace) {
              if (location.hash !== "#" + destination)
                location.hash = destination;
              const section = root.querySelector("#" + destination + "Page");
              if (!section.hidden) {
                document.documentElement.dataset.auditRoute = destination;
                clearInterval(timer);
              }
            }
            if (
              !enterDemo &&
              (panel || root.querySelector("main .intro,.st-key-staff_login"))
            ) {
              document.documentElement.dataset.auditRoute = destination;
              clearInterval(timer);
            }
            for (const el of root.querySelectorAll("*"))
              if (el.shadowRoot) elements.push(el.shadowRoot);
          }
        }, 120);
      },
      route,
      !isPublic,
    );
    const url = base + "/?page=" + (isPublic ? route : "signin");
    const { lhr } = await lighthouse(
      url,
      {
        port: chrome.port,
        formFactor: "desktop",
        screenEmulation: {
          mobile: false,
          width: 1440,
          height: 900,
          deviceScaleFactor: 1,
          disabled: false,
        },
        onlyCategories: ["performance", "accessibility", "best-practices"],
        logLevel: "error",
      },
      desktop,
      page,
    );
    const observed = await page.evaluate(
      () => document.documentElement.dataset.auditRoute,
    );
    const metric = (id) => lhr.audits[id].numericValue;
    results[route] = {
      failedAudits: Object.values(lhr.audits)
        .filter(
          (a) =>
            a.score !== null &&
            a.score < 1 &&
            lhr.categories.accessibility.auditRefs.some((i) => i.id === a.id),
        )
        .map((a) => a.id),
      observed: observed || null,
      performance: lhr.categories.performance.score,
      accessibility: lhr.categories.accessibility.score,
      best: lhr.categories["best-practices"].score,
      cls: metric("cumulative-layout-shift"),
      lcp_ms: metric("largest-contentful-paint"),
    };
    await fs.mkdir(out, { recursive: true });
    await fs.writeFile(
      path.join(out, "lighthouse.json"),
      JSON.stringify(results, null, 2),
    );
    console.log(route, results[route]);
    await browser.disconnect();
  } finally {
    await chrome.kill();
  }
}
if (
  Object.entries(results).some(
    ([r, m]) =>
      m.observed !== r ||
      m.performance < 0.9 ||
      m.accessibility !== 1 ||
      m.best < 0.95 ||
      m.cls >= 0.02 ||
      m.lcp_ms >= 2000,
  )
)
  process.exitCode = 1;
