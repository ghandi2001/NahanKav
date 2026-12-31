import { chromium } from "playwright-core";
import assert from "node:assert/strict";
const browser = await chromium.launch({ channel: "chrome", headless: true });
const failures = [];
try {
  for (const [width, height] of [
    [1440, 1000],
    [390, 844],
  ]) {
    const page = await browser.newPage({ viewport: { width, height } });
    page.setDefaultTimeout(7500);
    page.on("pageerror", (err) => failures.push(err.message));
    page.on("response", (r) => {
      if (r.status() >= 400) failures.push([r.status(), r.url()]);
    });
    await page.goto(process.env.URL || "http://127.0.0.1:8013");
    await page.waitForSelector("canvas");
    await page.waitForLoadState("networkidle");
    await page.screenshot({
      path: "/tmp/nahankav-" + width + ".png",
      fullPage: true,
    });
    const model = page.locator(".model select");
    const paired = (await model.locator("option").count()) === 2;
    if (paired) {
      await model.selectOption({ label: "MNIST · VAE-2D" });
      await page.locator("canvas").waitFor();
      await model.selectOption({ label: "MNIST · VAE-3D" });
      await page.locator("canvas").waitFor();
      await page.locator(".scatter select").selectOption("orbit");
      await page.locator("canvas").press("ArrowRight");
      await page.screenshot({ path: "/tmp/nahankav-orbit-" + width + ".png" });
      await page.locator(".scatter select").selectOption("pca");
      await page.locator(".scatter select").selectOption("mu");
    }
    const download = page.waitForEvent("download");
    await page.locator(".export").click();
    assert.ok((await download).suggestedFilename().endsWith(".html"));
    await page.locator(".legend button").nth(3).click();
    await page.locator(".images button").first().click();
    await page.waitForSelector("dialog[open]");
    await page.keyboard.press("Escape");
    for (const slug of [
      "dataset",
      "architecture",
      "training",
      "latent",
      "analysis",
      "generate",
      "interpolation",
      "experiments",
      "comparison",
      "overview",
    ]) {
      if (!paired && slug === "comparison") continue;
      if (width < 800) await page.locator(".crumb button").click();
      await page.locator('nav a[href="#' + slug + '"]').click();
      await page.waitForLoadState("networkidle");
      if (slug === "analysis") {
        for (const n of [1, 2, 3, 0])
          await page.locator(".tabs button").nth(n).click();
      }
      if (slug === "experiments") {
        const popup = page.waitForEvent("popup");
        await page.locator("main [target=_blank]").click();
        const report = await popup;
        await report.waitForLoadState("load");
        assert.equal(await report.locator("figure svg").count(), 10);
        assert.equal(await report.locator("img").count(), paired ? 7 : 6);
        assert.ok(
          await report.evaluate(() =>
            Array.from(document.images).every((img) => img.naturalWidth > 0),
          ),
        );
        assert.ok(
          await report.evaluate(
            () => document.documentElement.scrollWidth <= innerWidth,
          ),
        );
        await report.close();
        for (const link of await page
          .locator('a[download$=".csv"], a[download$="paths.json"]')
          .all()) {
          const pending = page.waitForEvent("download");
          await link.click();
          assert.equal(await (await pending).failure(), null);
        }
      }
      if (slug === "comparison") {
        await page.locator(".paired").waitFor();
        await page.screenshot({ path: "/tmp/compare-" + width + ".png" });
        await page.locator(".comparison .gallery button").click();
        await page.locator(".curve select").selectOption("kl");
        await page
          .locator('select[aria-label="سنجهٔ کلاس"]')
          .selectOption("mix");
        const pop = page.waitForEvent("popup");
        await page.locator("main [target=_blank]").click();
        const comp = await pop;
        await comp.waitForLoadState("load");
        assert.equal(await comp.locator("table").count(), 5);
        assert.ok(
          await comp.evaluate(
            () =>
              document.images[0].naturalWidth > 0 &&
              document.documentElement.scrollWidth <= innerWidth,
          ),
        );
        await comp.close();
        for (const link of await page.locator("a[download]").all()) {
          const download = page.waitForEvent("download");
          await link.click();
          assert.equal(await (await download).failure(), null);
        }
      }
      if (slug === "generate")
        await page.locator(".gridimgs button").nth(17).click();
      if (slug === "interpolation")
        await page.locator(".strip button").nth(3).click();
      const dimensions = await page.evaluate(() => [
        document.documentElement.scrollWidth,
        innerWidth,
      ]);
      if (dimensions[0] > dimensions[1]) failures.push([slug, dimensions]);
    }
    await page.close();
  }
  console.log(failures);
  assert.equal(failures.length, 0);
} finally {
  await browser.close();
}
