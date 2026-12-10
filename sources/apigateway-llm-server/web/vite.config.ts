import { readdirSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import type { Plugin } from "vite";
import { defineConfig } from "vitest/config";

const BASE = "/ui/";

// Every page is a top-level *.html here (T-137); adding a page needs no config change.
const pages = Object.fromEntries(
  readdirSync(import.meta.dirname)
    .filter((file) => file.endsWith(".html"))
    .map((file) => [file.slice(0, -".html".length), resolve(import.meta.dirname, file)]),
);

/**
 * Astryx installs its layer `@position-try` rules as an inline <style> at runtime, which the gateway's
 * `style-src 'self'` blocks. Its ensureSlideRules() skips the install when an element with the sheet's id exists,
 * so each page links the same rules, generated from the installed Astryx, as a file under /ui/assets.
 */
function layerRulesAsFile(): Plugin {
  const module = resolve(import.meta.dirname, "node_modules/@astryxdesign/core/dist/Layer/layerSlideRules.js");
  let id = "";
  return {
    name: "astryx-layer-rules-as-file",
    apply: "build",
    async buildStart() {
      const rules = await import(pathToFileURL(module).href);
      id = rules.SLIDE_RULES_ID;
      this.emitFile({ type: "asset", name: "layer-slide-rules.css", source: rules.slideRulesCss() });
    },
    transformIndexHtml: {
      order: "post",
      handler(_html, ctx) {
        const file = Object.values(ctx.bundle ?? {}).find((out) => out.type === "asset" && out.names.includes("layer-slide-rules.css"));
        if (!file) throw new Error("layer-slide-rules.css was not emitted");
        return [{ tag: "link", attrs: { id, rel: "stylesheet", href: BASE + file.fileName }, injectTo: "head-prepend" }];
      },
    },
  };
}

export default defineConfig({
  base: BASE,
  oxc: { jsx: { runtime: "automatic" } },
  plugins: [layerRulesAsFile()],
  build: {
    manifest: true,
    rollupOptions: {
      input: pages,
      // Astryx marks client modules "use client"; a client-only bundle has nothing to preserve there.
      onwarn(warning, warn) {
        if (warning.code !== "MODULE_LEVEL_DIRECTIVE") warn(warning);
      },
    },
  },
  test: { environment: "jsdom", setupFiles: ["src/test-setup.ts"], include: ["src/**/*.test.tsx", "src/**/*.test.ts"] },
});
