import { defineConfig, devices } from "@playwright/test";

// The checks run against a server that is already running: the development server by
// default, or the address in SITE_URL (for example a preview of the production build).
export default defineConfig({
  testDir: "./tests",
  fullyParallel: true,
  reporter: [["list"]],
  timeout: 60_000,
  use: {
    baseURL: process.env.SITE_URL ?? "http://localhost:5173",
    trace: "off",
  },
  projects: [
    { name: "chromium", use: { ...devices["Desktop Chrome"] } },
    { name: "firefox", use: { ...devices["Desktop Firefox"] } },
    { name: "webkit", use: { ...devices["Desktop Safari"] } },
  ],
});
