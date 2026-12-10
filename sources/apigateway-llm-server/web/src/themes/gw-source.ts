// The gateway pages' theme (T-141, user decisions 2026-12-05): white and black with mint for actions and marks only,
// a light gray canvas (#F3F5F7), and areas told apart by soft, cloud-like depth instead of lines. From TMAP-style
// apps only the backgrounds, the component shapes and the type (Pretendard, body 16px / 1.6 / -0.02em); the card
// grid follows the user's reference dashboard (small title, one large figure, borderless white cards, even gaps).
import { defineTheme } from "@astryxdesign/core/theme";
import { themePalette } from "@astryxdesign/core/palette";
import { neutralTheme } from "@astryxdesign/theme-neutral";

const family = "Pretendard Variable";
const fallbacks = "Pretendard, -apple-system, BlinkMacSystemFont, 'Apple SD Gothic Neo', 'Noto Sans KR', sans-serif";
const ink = "#111111";
const canvas = "light-dark(#F3F5F7, #131517)";
const shade = (light: number, dark: number) => `light-dark(rgb(20 24 28 / ${light}), rgb(0 0 0 / ${dark}))`;
// a cloud: a faint contact shadow, a soft middle and a wide haze, with a thin highlight on the top edge
const cloud = `0 1px 2px ${shade(0.03, 0.3)}, 0 6px 16px ${shade(0.04, 0.3)}, 0 18px 44px ${shade(0.07, 0.45)}, inset 0 1px 0 light-dark(rgb(255 255 255 / 0.9), rgb(255 255 255 / 0.05))`;
const puff = "linear-gradient(180deg, var(--color-background-card) 0%, color-mix(in oklab, var(--color-background-card) 97.5%, var(--color-text-primary)) 100%)";
const tight = { letterSpacing: "-0.02em" };

export const gw = defineTheme({
  name: "gw",
  extends: neutralTheme,
  palette: themePalette({ accent: "#3CC4A0", neutral: "#6E747A", vibrancy: 25, recipe: "astryx-oklch-v2" }),
  typography: { scale: { base: 16, ratio: 1.2 }, body: { family, fallbacks }, heading: { family, fallbacks } },
  tokens: {
    "--color-background-body": ["#F3F5F7", "#131517"],
    "--color-text-primary": [ink, "#F2F4F6"],
    "--color-text-secondary": ["#464646", "#B9BEC3"],
    "--color-accent": ["#7FDCC4", "#7FDCC4"],
    "--color-on-accent": [ink, ink],
    "--color-text-accent": ["#0B6E5A", "#86E0C9"],
    "--color-border": ["#E5E8EB", "#2E3236"],
    // the one colored series in charts (mint, 3:1 on white); everything else in a chart stays gray
    "--color-data-categorical-teal": ["#1FA383", "#3CC4A0"],
    // inputs and buttons 40px tall, fields 32px apart (Carbon-style form rhythm, claude-orch research 2026-12-07)
    "--size-element-md": "40px",
    "--text-body-leading": "1.6",
    "--text-supporting-size": "var(--font-size-base)",
    "--text-supporting-leading": "1.55",
    "--text-label-size": "var(--font-size-base)",
    "--text-heading-1-weight": "var(--font-weight-bold)",
    "--text-heading-2-weight": "var(--font-weight-bold)",
    "--text-heading-3-weight": "var(--font-weight-bold)",
  },
  components: {
    "app-shell": { base: tight },
    "form-layout": { base: { rowGap: "var(--spacing-8)", columnGap: "var(--spacing-4)" } },
    drawer: { base: tight },
    dialog: { base: tight },
    // the nav and the header share the canvas; the top bar is a white cloud strip floating on it
    "app-shell-header": { "variant:wash": { backgroundColor: canvas, borderBottom: "0", paddingBlock: "8px", paddingInline: "12px" } },
    "app-shell-sidenav": { "variant:wash": { backgroundColor: canvas, borderRight: "0" } },
    "top-nav": { base: { background: puff, borderRadius: "16px", boxShadow: cloud, paddingInlineStart: "16px" } },
    // the selected item lifts off the canvas like a small cloud, with a mint mark
    "side-nav-item": { selected: { background: puff, color: "var(--color-text-primary)", fontWeight: "600", boxShadow: `${cloud}, inset 3px 0 0 var(--color-accent)` } },
    card: { base: { borderRadius: "16px", padding: "24px", border: "0", background: puff, boxShadow: cloud } },
    link: { base: { color: "var(--color-text-primary)", textDecorationColor: "var(--color-accent)", textDecorationThickness: "2px", textUnderlineOffset: "3px" } },
    // tables keep to the content column (no bleed to the window edge) on a cloud panel of their own
    "table-scroll-wrapper": { base: { marginInline: "0", width: "auto", background: puff, border: "0", borderRadius: "16px", boxShadow: cloud } },
  },
});
