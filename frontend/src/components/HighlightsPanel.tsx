import { useMemo, useState } from "react";
import { Check, Copy, Download, Eye, EyeOff, Sparkles } from "lucide-react";
import { HIGHLIGHT_ACTIONS, type ActionLabel, type HighlightWindow } from "../types/models";
import { formatActionLabel, formatRange } from "../utils/time";

interface HighlightsPanelProps {
  windows: HighlightWindow[];
  activeWindowId: string | null;
  isBusy: boolean;
  hasClipsReady: boolean;
  geminiConfigured: boolean;
  onSelectWindow: (win: HighlightWindow) => void;
  onUpdateWindow: (win: HighlightWindow, startSec: number, endSec: number, userKept: boolean) => void;
  onRunClassify: () => void;
  onExportReel: (selectedWindows: HighlightWindow[]) => void;
  onOpenSettings: () => void;
}

export function HighlightsPanel({
  windows,
  activeWindowId,
  isBusy,
  hasClipsReady,
  geminiConfigured,
  onSelectWindow,
  onUpdateWindow,
  onRunClassify,
  onExportReel,
  onOpenSettings,
}: HighlightsPanelProps) {
  const [selectedActions, setSelectedActions] = useState<Set<ActionLabel>>(
    () => new Set(HIGHLIGHT_ACTIONS.map((a) => a.key)),
  );
  const [showAllTouches, setShowAllTouches] = useState(false);
  const [copied, setCopied] = useState(false);

  const toggleAction = (action: ActionLabel) => {
    setSelectedActions((prev) => {
      const next = new Set(prev);
      if (next.has(action)) {
        next.delete(action);
      } else {
        next.add(action);
      }
      return next;
    });
  };

  const hasClassifiedWindows = useMemo(
    () => windows.some((w) => w.action !== "unclassified"),
    [windows],
  );

  const visibleWindows = useMemo(() => {
    if (showAllTouches || !hasClassifiedWindows) {
      return windows;
    }
    return windows.filter((w) => {
      if (selectedActions.has(w.action)) return true;
      return w.secondary_actions.some((a) => selectedActions.has(a));
    });
  }, [windows, showAllTouches, hasClassifiedWindows, selectedActions]);

  const keptVisibleWindows = useMemo(
    () => visibleWindows.filter((w) => w.user_kept),
    [visibleWindows],
  );

  const copyTimestamps = async () => {
    const lines = keptVisibleWindows.map((w) => {
      const tag = w.action === "unclassified" ? "Touch" : formatActionLabel(w.action);
      const summary = w.summary ? ` - ${w.summary}` : "";
      return `${formatRange(w.start_sec, w.end_sec)} (${tag})${summary}`;
    });
    if (!lines.length) return;
    await navigator.clipboard.writeText(lines.join("\n"));
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  if (windows.length === 0) {
    return (
      <div className="empty-state" style={{ padding: 20 }}>
        <h2>No windows yet</h2>
        <p>
          Select yourself on 1 to 3 frames in the Select player tab, then run Find my highlights to extract your 15-second touches.
        </p>
      </div>
    );
  }

  return (
    <>
      <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
          <h3 className="section-heading">Action filter</h3>
          <button
            type="button"
            className={`chip ${showAllTouches ? "selected" : ""}`}
            onClick={() => setShowAllTouches((v) => !v)}
          >
            All touches ({windows.length})
          </button>
        </div>

        <div className="chip-grid">
          {HIGHLIGHT_ACTIONS.map(({ key, label }) => {
            const count = windows.filter(
              (w) => w.action === key || w.secondary_actions.includes(key),
            ).length;
            const active = !showAllTouches && selectedActions.has(key);
            return (
              <button
                key={key}
                type="button"
                className={`chip ${active ? "selected" : ""}`}
                onClick={() => {
                  setShowAllTouches(false);
                  toggleAction(key);
                }}
              >
                <span>{label}</span>
                {hasClassifiedWindows && <span className="tabular section-hint">{count}</span>}
              </button>
            );
          })}
        </div>

        {!hasClassifiedWindows && (
          <div className="notice-bar">
            <span>
              {geminiConfigured
                ? "15-second touches extracted. Tag each clip by action?"
                : "Add a Gemini API key in Settings to tag Goals, Dribbles, Passes, and Tackles."}
            </span>
            {geminiConfigured ? (
              <button
                type="button"
                className="btn btn-sm btn-primary"
                disabled={isBusy || !hasClipsReady}
                onClick={onRunClassify}
              >
                <Sparkles size={13} />
                Tag actions
              </button>
            ) : (
              <button type="button" className="btn btn-sm" onClick={onOpenSettings}>
                Settings
              </button>
            )}
          </div>
        )}
      </div>

      <div className="item-list">
        {visibleWindows.map((win) => (
          <div
            key={win.id}
            className={`window-row ${win.id === activeWindowId ? "active" : ""} ${win.user_kept ? "" : "excluded"}`}
            onClick={() => onSelectWindow(win)}
          >
            <div className="window-row-top">
              <span className="window-time tabular">{formatRange(win.start_sec, win.end_sec)}</span>
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <span className={`action-tag ${win.action}`}>{formatActionLabel(win.action)}</span>
                {win.confidence > 0 && (
                  <span className="tabular section-hint">{Math.round(win.confidence * 100)}%</span>
                )}
              </div>
            </div>

            {win.summary && <p className="window-summary">{win.summary}</p>}

            <div className="window-controls" onClick={(e) => e.stopPropagation()}>
              <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                <button
                  type="button"
                  className="btn btn-sm btn-ghost"
                  onClick={() => onUpdateWindow(win, Math.max(0, win.start_sec - 2), win.end_sec, win.user_kept)}
                  title="Start 2 seconds earlier"
                >
                  -2s start
                </button>
                <button
                  type="button"
                  className="btn btn-sm btn-ghost"
                  onClick={() => onUpdateWindow(win, win.start_sec, win.end_sec + 2, win.user_kept)}
                  title="End 2 seconds later"
                >
                  +2s end
                </button>
              </div>

              <button
                type="button"
                className="btn btn-sm btn-ghost"
                onClick={() => onUpdateWindow(win, win.start_sec, win.end_sec, !win.user_kept)}
                title={win.user_kept ? "Exclude from export" : "Include in export"}
              >
                {win.user_kept ? <Eye size={13} /> : <EyeOff size={13} />}
                {win.user_kept ? "Keep" : "Hidden"}
              </button>
            </div>
          </div>
        ))}
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: "auto", paddingTop: 8 }}>
        {hasClassifiedWindows && geminiConfigured && (
          <button
            type="button"
            className="btn btn-sm btn-block"
            disabled={isBusy || !hasClipsReady}
            onClick={onRunClassify}
          >
            <Sparkles size={13} />
            Re-tag actions
          </button>
        )}
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
          <button
            type="button"
            className="btn"
            disabled={keptVisibleWindows.length === 0}
            onClick={copyTimestamps}
          >
            {copied ? <Check size={14} /> : <Copy size={14} />}
            {copied ? "Copied" : `Copy (${keptVisibleWindows.length})`}
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={isBusy || keptVisibleWindows.length === 0}
            onClick={() => onExportReel(keptVisibleWindows)}
          >
            <Download size={14} />
            Export reel
          </button>
        </div>
      </div>
    </>
  );
}
