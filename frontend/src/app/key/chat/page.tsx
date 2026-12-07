'use client';
// /key/chat — Chat for a key holder, the page they land on after signing in with their API key. The same chat UI as
// the admin's /chat2, on the key holder's own sign-in (keyFetch): their own chats, on their own key (its models,
// limits and usage; app/chat2/identity.py).
import { Suspense, useMemo } from 'react';
import { useSearchParams } from 'next/navigation';
import { ChatApp } from '@podwarden/chat-ui';
import { createHttpAdapters } from '@podwarden/chat-ui/adapters-http';
import { KeyShell } from '@/components/key-area/key-shell';
import { keyFetch } from '@/lib/key-area/api';
import { useTheme } from '@/lib/theme';

const CAPABILITIES = { toolPolicy: 'hidden' as const };

function KeyChat() {
  const params = useSearchParams();
  const { theme } = useTheme();
  const adapters = useMemo(() => createHttpAdapters({ baseUrl: '/api/chat2', fetch: keyFetch }), []);
  return (
    <KeyShell fill testid="key-chat-page">
      <ChatApp
        adapters={adapters}
        capabilities={CAPABILITIES}
        theme={theme === 'retro' ? 'light' : 'dark'}
        initialChatId={params.get('c')}
        syncUrlParam="c"
        rootInertId="app-root"
        className="h-full"
      />
    </KeyShell>
  );
}

export default function Page() {
  return (
    <Suspense fallback={null}>
      <KeyChat />
    </Suspense>
  );
}
