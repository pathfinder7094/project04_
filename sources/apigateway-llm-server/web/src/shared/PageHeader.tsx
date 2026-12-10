import type { ReactNode } from "react";
import { Heading } from "@astryxdesign/core/Heading";
import { HStack } from "@astryxdesign/core/HStack";
import { Text } from "@astryxdesign/core/Text";
import { VStack } from "@astryxdesign/core/VStack";

/** The head every page starts with: what the page is, one line on what it is for, when it last refreshed, its main actions. */
export function PageHeader({ title, description, updated, actions }: { title: string; description: string; updated?: string; actions?: ReactNode }) {
  return (
    <HStack gap={3} hAlign="between" vAlign="end" wrap="wrap">
      <VStack gap={1}>
        <Heading level={1}>{title}</Heading>
        <Text type="supporting">{updated ? `${description} 갱신 ${updated}` : description}</Text>
      </VStack>
      {actions ? (
        <HStack gap={2} vAlign="center" wrap="wrap">
          {actions}
        </HStack>
      ) : null}
    </HStack>
  );
}
