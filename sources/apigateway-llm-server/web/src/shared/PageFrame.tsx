import "@astryxdesign/core/reset.css";
import "@astryxdesign/core/astryx.css";
import "./app.css";
import { createContext, StrictMode, useContext, useState, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { AppShell } from "@astryxdesign/core/AppShell";
import { Center } from "@astryxdesign/core/Center";
import { HStack } from "@astryxdesign/core/HStack";
import { useMediaQuery } from "@astryxdesign/core/hooks";
import { InternationalizationProvider } from "@astryxdesign/core/i18n";
import koKR from "@astryxdesign/core/locales/ko-KR.generated.js";
import { SegmentedControl, SegmentedControlItem } from "@astryxdesign/core/SegmentedControl";
import { Text } from "@astryxdesign/core/Text";
import { Theme } from "@astryxdesign/core/theme";
import { TopNav, TopNavItem } from "@astryxdesign/core/TopNav";
import { VStack } from "@astryxdesign/core/VStack";
import { GatewayStatus } from "./GatewayStatus";
import { MoonIcon, ScreenIcon, SunIcon } from "./ModeIcons";

import "pretendard/dist/web/variable/pretendardvariable.css";
import { gwTheme } from "../themes/gw.js";
import "../themes/gw.css";

// light by default whatever the OS prefers (user decision, T-137 UX pass); the choice is kept in this browser
const MODES = ["light", "dark", "system"] as const;
type Mode = (typeof MODES)[number];
const MODE_KEY = "gw.theme";
const MODE_LABEL: Record<Mode, string> = { light: "밝게", dark: "어둡게", system: "시스템" };
const MODE_ICON: Record<Mode, ReactNode> = { light: <SunIcon />, dark: <MoonIcon />, system: <ScreenIcon /> };
const ModeContext = createContext<{ mode: Mode; setMode: (mode: Mode) => void }>({ mode: "light", setMode: () => undefined });

function savedMode(): Mode {
  try {
    const value = localStorage.getItem(MODE_KEY);
    return MODES.find((m) => m === value) ?? "light";
  } catch {
    return "light"; // storage blocked: still light
  }
}

// the ko-KR catalog lacks the tree chevron's named labels, which otherwise read "Expand <row>" (T-158 Chrome check)
const KO = { ...koKR, "@astryx.tableTree.expandRowNamed": "{label} 펼치기", "@astryx.tableTree.collapseRowNamed": "{label} 접기" };

export function AppProviders({ children }: { children: ReactNode }) {
  const [mode, setModeState] = useState<Mode>(savedMode);
  const setMode = (next: Mode) => {
    setModeState(next);
    try {
      localStorage.setItem(MODE_KEY, next);
    } catch {
      // storage blocked: the choice lasts until the page closes
    }
  };
  return (
    <InternationalizationProvider locale="ko-KR" messages={{ "ko-KR": KO }}>
      <ModeContext.Provider value={{ mode, setMode }}>
        <Theme theme={gwTheme} mode={mode}>
          {children}
        </Theme>
      </ModeContext.Provider>
    </InternationalizationProvider>
  );
}

/** Icons only on a phone, where the top bar has room for the brand, this, one status word and the menu. */
function ThemeSwitch({ compact = false }: { compact?: boolean }) {
  const { mode, setMode } = useContext(ModeContext);
  return (
    <SegmentedControl label="화면 테마" size="sm" value={mode} onChange={(v) => setMode(MODES.find((m) => m === v) ?? "light")}>
      {MODES.map((m) => (
        <SegmentedControlItem key={m} value={m} label={MODE_LABEL[m]} icon={compact ? MODE_ICON[m] : undefined} isLabelHidden={compact} />
      ))}
    </SegmentedControl>
  );
}

export function PageFrame({ children }: { children: ReactNode }) {
  const narrow = useMediaQuery("(max-width: 900px)");
  const status = (
    <HStack gap={narrow ? 2 : 4} vAlign="center" wrap="nowrap">
      <GatewayStatus compact={narrow} />
      <ThemeSwitch compact={narrow} />
    </HStack>
  );
  const topNav = (
    <TopNav
      heading={<Text weight="semibold">Gemma4 Gateway</Text>}
      label="페이지"
      endContent={status}
    >
      <TopNavItem label="문서 QA 시연" href="/qa" isSelected />
    </TopNav>
  );
  return (
    <AppShell
      topNav={topNav}
      contentPadding={6}
      variant="wash"
    >
      <Center axis="horizontal">
        <VStack gap={6} width="100%" maxWidth={1280}>
          {children}
        </VStack>
      </Center>
    </AppShell>
  );
}

export function mount(node: ReactNode) {
  createRoot(document.getElementById("root")!).render(
    <StrictMode>
      <AppProviders>{node}</AppProviders>
    </StrictMode>,
  );
}
