const FORMAT = new Intl.DateTimeFormat("sv-SE", {
  timeZone: "Asia/Seoul",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  hourCycle: "h23",
});

/** "2026-12-04 18:20 KST" for an ISO time or epoch seconds; "-" when there is none or it does not parse. */
export function formatKst(value: string | number | null | undefined): string {
  if (value === null || value === undefined || value === "") return "-";
  const date = typeof value === "number" ? new Date(value * 1000) : new Date(value);
  return Number.isNaN(date.getTime()) ? "-" : `${FORMAT.format(date)} KST`;
}

const TIME = new Intl.DateTimeFormat("sv-SE", { timeZone: "Asia/Seoul", hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23" });

/** "18:20:05" (KST) for epoch seconds. */
export function formatKstTime(epochSeconds: number): string {
  return TIME.format(new Date(epochSeconds * 1000));
}
