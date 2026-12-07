"use client";

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

// ---------------------------------------------------------------------------
// SettingSection — Card-wrapped section primitive used across the four
// runtime sub-tabs (Access & security, Models & engines, Privacy & data, Website & updates).
//
// Pure presentation. A titled card with an optional subtitle and rows (`FieldRow`) divided by
// rules. Restart timing is shown per field ("after restart"), not per section.
// ---------------------------------------------------------------------------

interface SettingSectionProps {
  title: string;
  subtitle?: string;
  children: React.ReactNode;
}

export function SettingSection({ title, subtitle, children }: SettingSectionProps) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
        {subtitle && (
          <p className="text-xs text-chat-muted">{subtitle}</p>
        )}
      </CardHeader>
      <CardContent className="divide-y divide-chat-rule">{children}</CardContent>
    </Card>
  );
}
