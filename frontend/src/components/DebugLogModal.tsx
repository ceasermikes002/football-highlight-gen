import { useEffect, useRef, useState } from "react";
import { Check, Copy, FolderOpen, Trash2, X } from "lucide-react";

interface DebugLogModalProps {
  lines: string[];
  logsDir: string | null;
  hasActivePlayer: boolean;
  onClose: () => void;
  onClear: () => Promise<void>;
  onOpenLogsDir: () => Promise<void>;
  onOpenPlayerArtifacts: () => Promise<void>;
}

export function DebugLogModal({
  lines,
  logsDir,
  hasActivePlayer,
  onClose,
  onClear,
  onOpenLogsDir,
  onOpenPlayerArtifacts,
}: DebugLogModalProps) {
  const [copied, setCopied] = useState(false);
  const bodyRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (bodyRef.current) {
      bodyRef.current.scrollTop = bodyRef.current.scrollHeight;
    }
  }, [lines.length]);

  const handleCopy = async () => {
    if (lines.length === 0) return;
    await navigator.clipboard.writeText(lines.join("\n"));
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  const classifyLine = (line: string): string => {
    if (line.includes("[error]") || line.includes("FAILED") || line.includes("Traceback")) {
      return "log-line error";
    }
    if (line.includes("[warn]") || line.includes("Dropped") || line.includes("WARN")) {
      return "log-line warn";
    }
    return "log-line";
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card modal-wide" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <h3>Scan & analysis debug log</h3>
            {logsDir && <span className="section-hint">{logsDir}</span>}
          </div>
          <button type="button" className="btn btn-sm btn-ghost" onClick={onClose} aria-label="Close debug log">
            <X size={15} />
          </button>
        </div>

        <div className="log-toolbar">
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            <button type="button" className="btn btn-sm" onClick={onOpenLogsDir}>
              <FolderOpen size={13} />
              Open logs folder
            </button>
            {hasActivePlayer && (
              <button type="button" className="btn btn-sm" onClick={onOpenPlayerArtifacts}>
                <FolderOpen size={13} />
                Open player debug files
              </button>
            )}
          </div>
          <div style={{ display: "flex", gap: 6 }}>
            <button type="button" className="btn btn-sm" disabled={lines.length === 0} onClick={handleCopy}>
              {copied ? <Check size={13} /> : <Copy size={13} />}
              {copied ? "Copied" : "Copy log"}
            </button>
            <button type="button" className="btn btn-sm btn-ghost" disabled={lines.length === 0} onClick={onClear}>
              <Trash2 size={13} />
              Clear
            </button>
          </div>
        </div>

        <div ref={bodyRef} className="log-console">
          {lines.length === 0 ? (
            <div className="section-hint">
              No log entries yet. Run Scan match video, Find my highlights, or Tag actions to record full diagnostic output here.
            </div>
          ) : (
            lines.map((line, i) => (
              <div key={`${i}-${line.slice(0, 24)}`} className={classifyLine(line)}>
                {line}
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
