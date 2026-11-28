import { expect, test } from "@playwright/test";

test.describe("Open Source Agent Builder Playground", () => {
  test("runs happy path tool call, failing tool, stop mid-stream, session resume, 422, 401, and theme toggle", async ({
    page,
  }) => {
    const requestedUrls: string[] = [];
    page.on("request", (req) => {
      requestedUrls.push(req.url());
    });

    await page.addInitScript(() => {
      window.localStorage.setItem("agent_builder_api_base", "http://127.0.0.1:8012/api/v1");
    });

    await page.goto("/");

    // Desktop viewport (1280x720) renders the 3-pane grid first; mobile tabs are lg:hidden
    const promptInput = page.getByLabel("Prompt input").first();
    const sendBtn = page.getByLabel("Send prompt").first();
    const stopBtn = page.getByLabel("Stop stream").first();
    const agentSelect = page.getByLabel("Agent").first();
    const inspector = page.getByLabel("Trace inspector").first();
    const sessionSelect = page.getByLabel("Session selector").first();

    await expect(promptInput).toBeVisible();
    await expect(agentSelect).toContainText("math-tutor", { timeout: 10_000 });

    // Create a session so we can test session resume after reload
    await page.getByRole("button", { name: "New session" }).first().click();

    // 1. Happy path + tool call + trace
    await promptInput.fill("calculate 12 * 8");
    await sendBtn.click();

    await expect(page.getByText("96").first()).toBeVisible({ timeout: 10_000 });
    await expect(inspector).toContainText("final");
    await expect(inspector).toContainText("76 tok");

    // 2. Failing tool
    await promptInput.fill("fail-tool");
    await sendBtn.click();
    await expect(page.getByText(/division|zero|error/i).first()).toBeVisible({ timeout: 10_000 });

    // 3. Stop mid-stream
    await promptInput.fill("slow");
    await sendBtn.click();
    await expect(stopBtn).toBeVisible({ timeout: 5_000 });
    await stopBtn.click();
    await expect(page.getByText(/cancelled|stopped/i).first()).toBeVisible({ timeout: 5_000 });

    // 4. Session resume: reload page and select the created session
    await page.reload();
    await expect(promptInput).toBeVisible();
    await sessionSelect.click();
    const firstSessionOption = page.getByRole("option").nth(1);
    await expect(firstSessionOption).toBeVisible({ timeout: 5_000 });
    await firstSessionOption.click();
    await expect(page.getByText("calculate 12 * 8").first()).toBeVisible({ timeout: 5_000 });

    // 5. 422 validation error (exceed max_iterations cap)
    const maxIterInput = page.locator("#max-iterations-input").first();
    await maxIterInput.fill("999");
    await promptInput.fill("hello");
    await sendBtn.click();
    await expect(page.getByRole("alert").first()).toContainText(/max_iterations|cap|50/i, {
      timeout: 5_000,
    });
    await page.getByTitle("Reset to agent defaults").first().click();

    // 6. 401 invalid LLM key (and verify key never appears in URL)
    await page.getByLabel("Open settings").click();
    const llmKeyInput = page.getByPlaceholder("Optional per-request provider key");
    await llmKeyInput.fill("invalid-key");
    await page.getByLabel("Close").click();

    await promptInput.fill("hello");
    await sendBtn.click();
    await expect(page.getByRole("alert").last()).toContainText(/invalid|401|Authentication/i, {
      timeout: 5_000,
    });

    // Clear LLM key
    await page.getByLabel("Open settings").click();
    await llmKeyInput.fill("");
    await page.getByLabel("Close").click();

    // 7. Theme toggle
    const initialTheme = await page.locator("html").getAttribute("data-theme");
    const nextTheme = initialTheme === "dark" ? "light" : "dark";
    await page.getByLabel(`Switch to ${nextTheme} theme`).click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", nextTheme);
    await page.getByLabel(`Switch to ${initialTheme ?? "dark"} theme`).click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", initialTheme ?? "dark");

    // Security assertion: no secret key ever leaked in any request URL
    for (const url of requestedUrls) {
      expect(url).not.toContain("invalid-key");
    }
  });
});
