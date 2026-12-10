// Readable names for the raw keys the API returns (GLOSSARY §2 domain_tag).
// Screens show the name first and the raw key beside it, so a key can still be searched for.
export const DOMAIN_LABEL: Record<string, string> = {
  finance_legal_proc: "금융·법률 절차",
  legal_statute: "법령",
  corporate_dart: "기업 공시",
};

/** "금융·법률 절차 (finance_legal_proc)"; an unknown key shows as itself. */
export const named = (labels: Record<string, string>, key: string) => (labels[key] ? `${labels[key]} (${key})` : key);
