// goodnight from the Train stage: a job whose lr blows up is refused sleep, and an edit makes the check due again.
import { api, check, open, stage } from "./lib.mjs";

const graph = {
  schema: 1, name: "e2e night",
  nodes: [
    { id: "x", type: "Input", params: { shape: ["B", 8] } },
    { id: "fc1", type: "Linear", params: { in: 8, out: 16 } },
    { id: "act", type: "GELU" },
    { id: "fc2", type: "Linear", params: { in: 16, out: 3 } },
    { id: "loss", type: "CrossEntropy" },
  ],
  edges: [["x.out", "fc1.in"], ["fc1.out", "act.in"], ["act.out", "fc2.in"], ["fc2.out", "loss.logits"]],
};
await api("/api/projects/e2e-night", { method: "PUT", headers: { "content-type": "application/json" }, body: JSON.stringify({
  name: "e2e night", active: "main", variants: { main: { graph, parent: null, created: Date.now() } },
  job: { data: { source: "synthetic", kind: "classification", n: 512, dim: 8, classes: 3 },
         train: { epochs: 20, batch_size: 32, device: "cpu", precision: "f32", grad_clip: null, optimizer: { name: "sgd", lr: 1e30 }, scheduler: { name: "constant" } } } }) });

// a check is refused while a run is live or queued: let the runs of the scenario before this one end
for (let i = 0; i < 240 && (await api("/api/runs")).some((r) => ["queued", "preparing", "running"].includes(r.status)); i++) await new Promise((r) => setTimeout(r, 500));

const { browser, page, errors } = await open("/?project=e2e-night");
await stage(page, "Train");
const panel = page.getByTestId("goodnight");
const section = page.locator("section", { has: panel });
await section.locator("button", { hasText: /^check$/ }).click();
await page.waitForTimeout(300);
check(await page.getByText("goodnight is checking…").count() === 1, "the checklist says a check is running");
await section.locator("button", { hasText: "stop" }).click();
await section.locator("button", { hasText: /^check$/ }).waitFor({ timeout: 15000 });
check(true, "stop ends the check");
await section.locator("button", { hasText: /^check$/ }).click();
await section.locator("button", { hasText: "check again" }).waitFor({ timeout: 280000 });
const text = await panel.innerText();
check(/don't go to bed yet/.test(text) && /became nan/.test(text), `a diverging job is not safe to leave (${text.split("\n").slice(0, 3).join(" | ")})`);
if (process.env.SHOT) await page.screenshot({ path: process.env.SHOT });
await panel.locator("button.link").first().click();
await page.waitForTimeout(400);
check(await page.locator(".react-flow__node.selected").count() === 1, "a finding's node is selected on the canvas");
await stage(page, "Train");
await page.locator("label", { hasText: /^epochs$/ }).locator("input").fill("3");
await page.keyboard.press("Enter");
await page.waitForTimeout(400);
check(await page.getByText("not checked for a long run (optional)").count() === 1, "an edited job is due for a new check");
check(errors.length === 0, `no page errors (${errors.join(" | ")})`);
await browser.close();
