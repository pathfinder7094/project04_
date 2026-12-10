// Astryx has no sun, moon or screen glyph; these follow its 20px line icons (1.5 stroke, currentColor).
const line = { fill: "none", stroke: "currentColor", strokeWidth: 1.5, strokeLinecap: "round", strokeLinejoin: "round" } as const;

export const SunIcon = () => (
  <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true" {...line}>
    <circle cx="10" cy="10" r="3.5" />
    <path d="M10 2v2M10 16v2M2 10h2M16 10h2M4.3 4.3l1.4 1.4M14.3 14.3l1.4 1.4M4.3 15.7l1.4-1.4M14.3 5.7l1.4-1.4" />
  </svg>
);

export const MoonIcon = () => (
  <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true" {...line}>
    <path d="M16.5 12.5A7 7 0 0 1 7.5 3.5a7 7 0 1 0 9 9Z" />
  </svg>
);

export const ScreenIcon = () => (
  <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true" {...line}>
    <rect x="2.5" y="3.5" width="15" height="10" rx="1.5" />
    <path d="M7 17h6M10 13.5V17" />
  </svg>
);
