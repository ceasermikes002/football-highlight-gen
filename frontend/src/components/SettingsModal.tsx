import { useState } from "react";
import { X } from "lucide-react";
import type { AppSettings } from "../types/models";

interface SettingsModalProps {
  settings: AppSettings | null;
  onClose: () => void;
  onSaveApiKey: (apiKey: string) => Promise<void>;
}

export function SettingsModal({ settings, onClose, onSaveApiKey }: SettingsModalProps) {
  const [apiKey, setApiKey] = useState("");
  const [saving, setSaving] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const handleSave = async () => {
    const trimmed = apiKey.trim();
    if (!trimmed) return;
    setSaving(true);
    setStatusMsg(null);
    try {
      await onSaveApiKey(trimmed);
      setApiKey("");
      setStatusMsg("API key saved locally.");
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h3>Settings</h3>
          <button type="button" className="btn btn-sm btn-ghost" onClick={onClose} aria-label="Close settings">
            <X size={15} />
          </button>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          <div className="setting-row">
            <span>Local ML worker</span>
            <span className="status-badge">
              <span className={`status-dot ${settings?.ml_worker_ready ? "indexed" : "error"}`} />
              {settings?.ml_worker_ready ? "Ready" : "Missing venv"}
            </span>
          </div>
          <div className="setting-row">
            <span>YOLO11s weights</span>
            <span className="status-badge">
              <span className={`status-dot ${settings?.yolo_weights_ready ? "indexed" : "indexing"}`} />
              {settings?.yolo_weights_ready ? "Cached" : "Auto-download on first scan"}
            </span>
          </div>
          <div className="setting-row">
            <span>Stage 2 video tagging</span>
            <span className="section-hint">
              {settings?.gemini_model ?? "gemini-3.8-flash"} (fallback {settings?.fallback_model ?? "gemini-3.6-flash"})
            </span>
          </div>
          <div className="setting-row">
            <span>Gemini API key</span>
            <span className="status-badge">
              <span className={`status-dot ${settings?.gemini_api_key_configured ? "indexed" : "error"}`} />
              {settings?.gemini_api_key_configured ? "Configured" : "Not configured"}
            </span>
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          <label htmlFor="gemini-key-input" className="section-heading">
            Update Google AI Studio key
          </label>
          <span className="section-hint">
            Stored locally in your app data folder. Only compact 15-second highlight clips are sent with zero server retention.
          </span>
          <div style={{ display: "flex", gap: 8, marginTop: 4 }}>
            <input
              id="gemini-key-input"
              type="password"
              className="text-input"
              style={{ flex: 1 }}
              placeholder="Paste Gemini API key"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
            />
            <button type="button" className="btn btn-primary" disabled={saving || !apiKey.trim()} onClick={handleSave}>
              {saving ? "Saving..." : "Save key"}
            </button>
          </div>
          {statusMsg && <span className="section-hint">{statusMsg}</span>}
        </div>
      </div>
    </div>
  );
}
