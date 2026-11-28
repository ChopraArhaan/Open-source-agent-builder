import { Eye, EyeOff, ShieldAlert } from "lucide-react";
import { useState } from "react";
import { usePlaygroundStore } from "../stores/playground";
import { useSettingsStore } from "../stores/settings";
import { Button } from "./ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "./ui/dialog";
import { Input } from "./ui/input";
import { Switch } from "./ui/switch";

export function SettingsDialog() {
  const { settingsOpen, setSettingsOpen } = usePlaygroundStore();
  const {
    apiBase,
    serverApiKey,
    llmApiKey,
    rememberLlmKey,
    setApiBase,
    setServerApiKey,
    setLlmApiKey,
    setRememberLlmKey,
  } = useSettingsStore();

  const [showLlmKey, setShowLlmKey] = useState(false);
  const [showServerKey, setShowServerKey] = useState(false);

  return (
    <Dialog open={settingsOpen} onOpenChange={setSettingsOpen}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Playground Settings</DialogTitle>
          <DialogDescription>
            Configure the backend URL and optional API keys. Keys are sent only in request headers.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-4 text-xs">
          <div className="space-y-1.5">
            <label
              htmlFor="settings-api-base"
              className="block text-[11px] font-medium text-[var(--text-secondary)]"
            >
              Backend API URL
            </label>
            <Input
              id="settings-api-base"
              value={apiBase}
              onChange={(e) => setApiBase(e.target.value)}
              placeholder="http://localhost:8000/api/v1"
              className="font-mono-code text-[11px]"
            />
          </div>

          <div className="space-y-1.5">
            <label
              htmlFor="settings-server-key"
              className="block text-[11px] font-medium text-[var(--text-secondary)]"
            >
              Server API Key (X-API-Key, memory only)
            </label>
            <div className="flex gap-1.5">
              <Input
                id="settings-server-key"
                type={showServerKey ? "text" : "password"}
                value={serverApiKey}
                onChange={(e) => setServerApiKey(e.target.value)}
                placeholder="Optional server auth key"
                className="font-mono-code text-[11px]"
                autoComplete="off"
              />
              <Button
                variant="secondary"
                size="icon"
                onClick={() => setShowServerKey((v) => !v)}
                aria-label={showServerKey ? "Hide server key" : "Show server key"}
              >
                {showServerKey ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
              </Button>
            </div>
          </div>

          <div className="space-y-2 border-t border-[var(--border-hairline)] pt-3">
            <label
              htmlFor="settings-llm-key"
              className="block text-[11px] font-medium text-[var(--text-secondary)]"
            >
              LLM Provider API Key (X-LLM-API-Key)
            </label>
            <div className="flex gap-1.5">
              <Input
                id="settings-llm-key"
                type={showLlmKey ? "text" : "password"}
                value={llmApiKey}
                onChange={(e) => setLlmApiKey(e.target.value)}
                placeholder="Optional per-request provider key"
                className="font-mono-code text-[11px]"
                autoComplete="off"
              />
              <Button
                variant="secondary"
                size="icon"
                onClick={() => setShowLlmKey((v) => !v)}
                aria-label={showLlmKey ? "Hide LLM key" : "Show LLM key"}
              >
                {showLlmKey ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
              </Button>
            </div>

            <div className="flex items-center justify-between pt-1">
              <label
                htmlFor="remember-llm-key"
                className="text-[11px] text-[var(--text-primary)] cursor-pointer"
              >
                Remember on this device (localStorage)
              </label>
              <Switch
                id="remember-llm-key"
                checked={rememberLlmKey}
                onCheckedChange={setRememberLlmKey}
              />
            </div>

            <div className="flex items-start gap-2 rounded-[var(--radius-sm)] border border-[var(--status-warn)]/40 bg-[var(--status-warn-bg)] p-2.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">
              <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--status-warn)]" />
              <span>
                When off, keys stay in memory only and clear on reload. Enabling persistence writes the key to browser localStorage (readable by same-origin scripts). Always use HTTPS when connecting to remote servers.
              </span>
            </div>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
