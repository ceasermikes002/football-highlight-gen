import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Film,
  FolderPlus,
  Plus,
  Play,
  ScrollText,
  Settings,
  Square,
  Trash2,
  UserPlus,
} from "lucide-react";
import {
  addEnrollClick,
  cancelActiveJob,
  clearLogs,
  createPlayer,
  deleteEnrollClick,
  deleteMatch,
  detectPlayersAtFrame,
  getAppSettings,
  getRecentLogs,
  importMatch,
  isSupportedVideoPath,
  isTauriRuntime,
  listEnrollClicks,
  listHighlightWindows,
  listMatches,
  listPlayers,
  onFileDragDrop,
  onJobProgress,
  onWindowClassified,
  onWorkerLog,
  openLogsFolder,
  pickExportReelPath,
  pickVideoFile,
  saveGeminiApiKey,
  startClassifyWindows,
  startExportReel,
  startIndexMatch,
  startMatchPlayer,
  updateSegmentRange,
  updateWindowTrim,
} from "./api/tauri";
import { DebugLogModal } from "./components/DebugLogModal";
import { HighlightsPanel } from "./components/HighlightsPanel";
import { SettingsModal } from "./components/SettingsModal";
import { VideoTheater } from "./components/VideoTheater";
import type {
  AppSettings,
  DetectedBox,
  EnrollClick,
  FrameDetections,
  HighlightWindow,
  JobProgressEvent,
  KitSegmentDraft,
  MatchRecord,
  PlayerProfile,
} from "./types/models";
import { formatEta, formatMmSs } from "./utils/time";

function deriveSegmentsFromClicks(clicks: EnrollClick[], durationSec: number): KitSegmentDraft[] {
  const safeDuration = Math.max(60, Math.round(durationSec || 2160));
  if (clicks.length === 0) {
    return [{ segment_id: "kit_1", label: "Kit 1", start_sec: 0, end_sec: safeDuration }];
  }
  const map = new Map<string, KitSegmentDraft>();
  for (const c of clicks) {
    if (!map.has(c.segment_id)) {
      map.set(c.segment_id, {
        segment_id: c.segment_id,
        label: c.segment_id.replace(/_/g, " ").replace(/^./, (ch) => ch.toUpperCase()),
        start_sec: c.segment_start_sec,
        end_sec: Math.min(safeDuration, c.segment_end_sec),
      });
    }
  }
  return Array.from(map.values()).sort((a, b) => a.start_sec - b.start_sec);
}

export function App() {
  const tauriAvailable = isTauriRuntime();

  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [showSettings, setShowSettings] = useState(false);
  const [showLogs, setShowLogs] = useState(false);
  const [logLines, setLogLines] = useState<string[]>([]);

  const [matches, setMatches] = useState<MatchRecord[]>([]);
  const [selectedMatchId, setSelectedMatchId] = useState<string | null>(null);

  const [players, setPlayers] = useState<PlayerProfile[]>([]);
  const [selectedPlayerId, setSelectedPlayerId] = useState<string | null>(null);

  const [clicks, setClicks] = useState<EnrollClick[]>([]);
  const [segments, setSegments] = useState<KitSegmentDraft[]>([]);
  const [activeSegmentId, setActiveSegmentId] = useState<string>("kit_1");

  const [windows, setWindows] = useState<HighlightWindow[]>([]);
  const [activeWindowId, setActiveWindowId] = useState<string | null>(null);
  const [inspectorTab, setInspectorTab] = useState<"select" | "highlights">("select");

  const [currentTime, setCurrentTime] = useState(0);
  const [seekRequest, setSeekRequest] = useState<{ ts: number; nonce: number; autoPlay?: boolean } | null>(null);
  const [frameDetections, setFrameDetections] = useState<FrameDetections | null>(null);
  const [detectingFrame, setDetectingFrame] = useState(false);
  const [clickMode, setClickMode] = useState<"positive" | "negative">("positive");

  const [activeJob, setActiveJob] = useState<JobProgressEvent | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [statusBanner, setStatusBanner] = useState<string | null>(null);
  const [dragState, setDragState] = useState<{ active: boolean; validCount: number; totalCount: number }>({
    active: false,
    validCount: 0,
    totalCount: 0,
  });

  const selectedMatch = useMemo(
    () => matches.find((m) => m.id === selectedMatchId) ?? null,
    [matches, selectedMatchId],
  );

  const isBusy = activeJob !== null && activeJob.status === "running";

  const refreshMatches = useCallback(async (keepId?: string | null) => {
    if (!tauriAvailable) return;
    const rows = await listMatches();
    setMatches(rows);
    if (keepId && rows.some((r) => r.id === keepId)) {
      setSelectedMatchId(keepId);
    } else if (rows.length > 0 && !keepId) {
      setSelectedMatchId((prev) => (prev && rows.some((r) => r.id === prev) ? prev : rows[0].id));
    } else if (rows.length === 0) {
      setSelectedMatchId(null);
    }
  }, [tauriAvailable]);

  const loadPlayerData = useCallback(
    async (playerId: string, durationSec: number) => {
      if (!tauriAvailable) return;
      const [clickRows, winRows] = await Promise.all([
        listEnrollClicks(playerId),
        listHighlightWindows(playerId),
      ]);
      setClicks(clickRows);
      const nextSegs = deriveSegmentsFromClicks(clickRows, durationSec);
      setSegments(nextSegs);
      setActiveSegmentId(nextSegs[0]?.segment_id ?? "kit_1");
      setWindows(winRows);
      setActiveWindowId(winRows[0]?.id ?? null);
    },
    [tauriAvailable],
  );

  useEffect(() => {
    if (!tauriAvailable) return;
    getAppSettings().then(setSettings).catch((e) => setErrorMsg(String(e)));
    getRecentLogs(400).then(setLogLines).catch(() => {});
    refreshMatches().catch((e) => setErrorMsg(String(e)));
  }, [tauriAvailable, refreshMatches]);

  useEffect(() => {
    if (!tauriAvailable || !selectedMatch) {
      setPlayers([]);
      setSelectedPlayerId(null);
      setClicks([]);
      setWindows([]);
      return;
    }

    let cancelled = false;
    (async () => {
      try {
        let pList = await listPlayers(selectedMatch.id);
        if (pList.length === 0) {
          const defaultPlayer = await createPlayer(selectedMatch.id, "Me");
          pList = [defaultPlayer];
        }
        if (cancelled) return;
        setPlayers(pList);
        const targetPlayer = pList[0];
        setSelectedPlayerId(targetPlayer.id);
        setFrameDetections(null);
        setCurrentTime(0);
        await loadPlayerData(targetPlayer.id, selectedMatch.duration_sec);
      } catch (e) {
        if (!cancelled) setErrorMsg(String(e));
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [tauriAvailable, selectedMatch?.id, selectedMatch?.duration_sec, loadPlayerData]);

  useEffect(() => {
    if (!tauriAvailable) return;
    let unlistenProgress: (() => void) | undefined;
    let unlistenClassified: (() => void) | undefined;
    let unlistenLog: (() => void) | undefined;

    onWorkerLog((ev) => {
      const formatted = `[${ev.timestamp}] [${ev.stage}] [${ev.level}] ${ev.message}`;
      setLogLines((prev) => {
        const next = prev.length >= 600 ? prev.slice(prev.length - 599) : prev;
        return [...next, formatted];
      });
    }).then((fn) => {
      unlistenLog = fn;
    });

    onJobProgress((ev) => {
      setActiveJob(ev.status === "running" ? ev : null);
      if (ev.status === "error") {
        setErrorMsg(ev.message);
      } else if (ev.status === "done") {
        setStatusBanner(ev.message);
        refreshMatches(selectedMatchId).catch(() => {});
        if (ev.player_id && ev.player_id === selectedPlayerId) {
          listHighlightWindows(ev.player_id)
            .then((rows) => {
              setWindows(rows);
              if (ev.stage === "match" && rows.length > 0) {
                setInspectorTab("highlights");
                setActiveWindowId(rows[0].id);
              }
            })
            .catch(() => {});
        }
      }
    }).then((fn) => {
      unlistenProgress = fn;
    });

    onWindowClassified((ev) => {
      if (ev.player_id !== selectedPlayerId) return;
      setWindows((prev) =>
        prev.map((w) => (w.id === ev.window.id ? ev.window : w)),
      );
    }).then((fn) => {
      unlistenClassified = fn;
    });

    return () => {
      unlistenProgress?.();
      unlistenClassified?.();
      unlistenLog?.();
    };
  }, [tauriAvailable, refreshMatches, selectedMatchId, selectedPlayerId]);

  const importVideoPaths = useCallback(
    async (paths: string[]) => {
      const valid = paths.filter(isSupportedVideoPath);
      if (valid.length === 0) {
        setErrorMsg("Drop a supported match video file (.mov, .mp4, .m4v, or .mkv).");
        return;
      }
      setErrorMsg(null);
      let lastImportedId: string | null = null;
      try {
        for (let i = 0; i < valid.length; i += 1) {
          setStatusBanner(
            valid.length > 1
              ? `Reading video metadata (${i + 1} of ${valid.length})...`
              : "Reading video metadata...",
          );
          const created = await importMatch(valid[i]);
          lastImportedId = created.id;
        }
        setStatusBanner(
          valid.length > 1
            ? `Imported ${valid.length} match videos.`
            : "Imported match video.",
        );
        await refreshMatches(lastImportedId);
      } catch (e) {
        setErrorMsg(String(e));
      }
    },
    [refreshMatches],
  );

  useEffect(() => {
    if (!tauriAvailable) return;
    let unlistenDrop: (() => void) | undefined;

    onFileDragDrop((ev) => {
      if (ev.type === "enter") {
        const validCount = ev.paths.filter(isSupportedVideoPath).length;
        setDragState({ active: true, validCount, totalCount: ev.paths.length });
      } else if (ev.type === "leave") {
        setDragState({ active: false, validCount: 0, totalCount: 0 });
      } else if (ev.type === "drop") {
        setDragState({ active: false, validCount: 0, totalCount: 0 });
        importVideoPaths(ev.paths).catch((e) => setErrorMsg(String(e)));
      }
    }).then((fn) => {
      unlistenDrop = fn;
    });

    return () => {
      unlistenDrop?.();
    };
  }, [tauriAvailable, importVideoPaths]);

  const handleImportMatch = async () => {
    setErrorMsg(null);
    try {
      const path = await pickVideoFile();
      if (!path) return;
      await importVideoPaths([path]);
    } catch (e) {
      setErrorMsg(String(e));
    }
  };

  const handleDeleteMatch = async (matchId: string) => {
    setErrorMsg(null);
    try {
      await deleteMatch(matchId);
      await refreshMatches(matchId === selectedMatchId ? null : selectedMatchId);
    } catch (e) {
      setErrorMsg(String(e));
    }
  };

  const handleSelectPlayer = async (playerId: string) => {
    setSelectedPlayerId(playerId);
    if (selectedMatch) {
      await loadPlayerData(playerId, selectedMatch.duration_sec);
    }
  };

  const handleAddPlayer = async () => {
    if (!selectedMatch) return;
    const label = window.prompt("Player name or label (e.g. Striker, White shirt):", `Player ${players.length + 1}`);
    if (!label || !label.trim()) return;
    try {
      const created = await createPlayer(selectedMatch.id, label.trim());
      setPlayers((prev) => [...prev, created]);
      setSelectedPlayerId(created.id);
      await loadPlayerData(created.id, selectedMatch.duration_sec);
    } catch (e) {
      setErrorMsg(String(e));
    }
  };

  const handleDetectFrame = async (ts: number) => {
    if (!selectedMatch) return;
    setErrorMsg(null);
    setDetectingFrame(true);
    try {
      const dets = await detectPlayersAtFrame(selectedMatch.id, ts);
      setFrameDetections(dets);
      if (dets.boxes.length === 0) {
        setStatusBanner("No players detected at this frame. Scrub to a clearer moment and try again.");
      } else {
        setStatusBanner(`Found ${dets.boxes.length} players. Click yourself to add a reference box.`);
      }
    } catch (e) {
      setErrorMsg(String(e));
    } finally {
      setDetectingFrame(false);
    }
  };

  const handleSelectDetectedBox = async (box: DetectedBox, frameTs: number) => {
    if (!selectedPlayerId) return;
    const seg = segments.find((s) => s.segment_id === activeSegmentId) ?? segments[0];
    if (!seg) return;

    const existing = clicks.find(
      (c) =>
        Math.abs(c.timestamp_sec - frameTs) <= 0.35 &&
        Math.abs(c.x1 - box.x1) <= 12 &&
        Math.abs(c.y1 - box.y1) <= 12,
    );

    try {
      if (existing) {
        await deleteEnrollClick(existing.id);
        setClicks((prev) => prev.filter((c) => c.id !== existing.id));
        return;
      }

      const saved = await addEnrollClick({
        player_id: selectedPlayerId,
        segment_id: seg.segment_id,
        segment_start_sec: seg.start_sec,
        segment_end_sec: seg.end_sec,
        timestamp_sec: frameTs,
        x1: box.x1,
        y1: box.y1,
        x2: box.x2,
        y2: box.y2,
        is_positive: clickMode === "positive",
      });
      setClicks((prev) => [...prev, saved]);
    } catch (e) {
      setErrorMsg(String(e));
    }
  };

  const handleAddKitSegment = () => {
    if (!selectedMatch) return;
    const dur = Math.max(60, Math.round(selectedMatch.duration_sec));
    const splitAt = currentTime > 10 && currentTime < dur - 10 ? Math.round(currentTime) : Math.round(dur / 2);
    const nextNum = segments.length + 1;
    const prevLast = segments[segments.length - 1];

    const updated = segments.map((s) =>
      s.segment_id === prevLast?.segment_id ? { ...s, end_sec: splitAt } : s,
    );
    const newSeg: KitSegmentDraft = {
      segment_id: `kit_${nextNum}`,
      label: `Kit ${nextNum}`,
      start_sec: splitAt,
      end_sec: dur,
    };

    setSegments([...updated, newSeg]);
    setActiveSegmentId(newSeg.segment_id);

    if (selectedPlayerId && prevLast) {
      updateSegmentRange(selectedPlayerId, prevLast.segment_id, prevLast.start_sec, splitAt).catch(() => {});
    }
  };

  const handleUpdateSegmentRange = async (segmentId: string, startSec: number, endSec: number) => {
    setSegments((prev) =>
      prev.map((s) => (s.segment_id === segmentId ? { ...s, start_sec: startSec, end_sec: endSec } : s)),
    );
    if (selectedPlayerId) {
      try {
        await updateSegmentRange(selectedPlayerId, segmentId, startSec, endSec);
        setClicks((prev) =>
          prev.map((c) =>
            c.segment_id === segmentId
              ? { ...c, segment_start_sec: startSec, segment_end_sec: endSec }
              : c,
          ),
        );
      } catch (e) {
        setErrorMsg(String(e));
      }
    }
  };

  const handleRemoveSegment = async (segmentId: string) => {
    if (segments.length <= 1) return;
    const segClicks = clicks.filter((c) => c.segment_id === segmentId);
    for (const c of segClicks) {
      await deleteEnrollClick(c.id).catch(() => {});
    }
    const remaining = segments.filter((s) => s.segment_id !== segmentId);
    setClicks((prev) => prev.filter((c) => c.segment_id !== segmentId));
    setSegments(remaining);
    setActiveSegmentId(remaining[0].segment_id);
  };

  const handleStartIndex = async () => {
    if (!selectedMatch) return;
    setErrorMsg(null);
    try {
      await startIndexMatch(selectedMatch.id);
    } catch (e) {
      setErrorMsg(String(e));
    }
  };

  const handleFindHighlights = async () => {
    if (!selectedPlayerId) return;
    setErrorMsg(null);
    try {
      await startMatchPlayer(selectedPlayerId, true);
    } catch (e) {
      setErrorMsg(String(e));
    }
  };

  const handleClassifyWindows = async () => {
    if (!selectedPlayerId) return;
    setErrorMsg(null);
    try {
      await startClassifyWindows(selectedPlayerId);
    } catch (e) {
      setErrorMsg(String(e));
    }
  };

  const handleExportReel = async (selectedWindows: HighlightWindow[]) => {
    if (!selectedMatch || !selectedPlayerId || selectedWindows.length === 0) return;
    setErrorMsg(null);
    try {
      const safeTitle = selectedMatch.title.replace(/[^a-zA-Z0-9_-]+/g, "_");
      const outPath = await pickExportReelPath(`${safeTitle}_highlights.mp4`);
      if (!outPath) return;
      await startExportReel(
        selectedMatch.id,
        selectedPlayerId,
        selectedWindows.map((w) => w.id),
        outPath,
      );
    } catch (e) {
      setErrorMsg(String(e));
    }
  };

  const positiveClicksCount = clicks.filter((c) => c.is_positive).length;
  const hasClipsReady = windows.some((w) => Boolean(w.clip_path));

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="sidebar-header">
          <div className="brand">
            <span className="brand-mark" />
            <span>Touchline</span>
          </div>
          <span className="section-hint">Film room</span>
        </div>

        <div className="sidebar-actions">
          <button
            type="button"
            className="btn btn-primary btn-block"
            disabled={!tauriAvailable || isBusy}
            onClick={handleImportMatch}
          >
            <FolderPlus size={14} />
            Import match
          </button>
        </div>

        <div className="match-list">
          {matches.length === 0 ? (
            <div style={{ padding: "18px 10px", color: "var(--ink-muted)", fontSize: 12.5 }}>
              Import a Veo, tripod, or sideline match recording (.mov or .mp4) to begin.
            </div>
          ) : (
            matches.map((m) => (
              <div
                key={m.id}
                className={`match-row ${m.id === selectedMatchId ? "active" : ""}`}
                onClick={() => setSelectedMatchId(m.id)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") setSelectedMatchId(m.id);
                }}
              >
                <div className="match-row-top">
                  <span className="match-title">{m.title}</span>
                  <button
                    type="button"
                    className="btn btn-sm btn-ghost"
                    style={{ padding: "2px 4px" }}
                    title="Remove match from library"
                    onClick={(e) => {
                      e.stopPropagation();
                      handleDeleteMatch(m.id);
                    }}
                  >
                    <Trash2 size={12} />
                  </button>
                </div>
                <div className="match-meta">
                  <span className="tabular">{formatMmSs(m.duration_sec)}</span>
                  <span className="status-badge">
                    <span className={`status-dot ${m.index_status}`} />
                    {m.index_status === "indexed"
                      ? "Ready"
                      : m.index_status === "indexing"
                        ? "Scanning"
                        : "Not scanned"}
                  </span>
                </div>
              </div>
            ))
          )}
        </div>

        <div className="sidebar-footer">
          <button
            type="button"
            className="btn btn-sm btn-ghost"
            onClick={() => {
              getRecentLogs(400).then(setLogLines).catch(() => {});
              setShowLogs(true);
            }}
            title="Inspect detailed scan & Re-ID debug logs"
          >
            <ScrollText size={14} />
            Logs{logLines.length > 0 ? ` (${logLines.length})` : ""}
          </button>
          <button type="button" className="btn btn-sm btn-ghost" onClick={() => setShowSettings(true)}>
            <Settings size={14} />
            Settings
          </button>
        </div>
      </aside>

      <main className="theater">
        {!tauriAvailable ? (
          <div className="empty-state">
            <Film size={32} />
            <h2>Launch through the Mac app</h2>
            <p>
              Touchline runs local YOLO11s, DINOv2 Re-ID, and video decoding through the Tauri desktop shell. Start it with cargo tauri dev or the built .app bundle.
            </p>
          </div>
        ) : !selectedMatch ? (
          <div className="empty-state">
            <Film size={32} />
            <h2>Import your match footage</h2>
            <p>
              Drag and drop a recorded .MOV or .mp4 match anywhere into this window, or choose a file to scan it locally on your Mac.
            </p>
            <button type="button" className="btn btn-primary" onClick={handleImportMatch}>
              <FolderPlus size={15} />
              Import match video
            </button>
          </div>
        ) : (
          <>
            <header className="theater-topbar">
              <div className="theater-title-group">
                <span className="theater-title">{selectedMatch.title}</span>
                <span className="section-hint tabular">
                  {selectedMatch.width}x{selectedMatch.height} at {Math.round(selectedMatch.fps)} fps
                </span>
              </div>

              <div className="player-selector">
                <select
                  aria-label="Active player profile"
                  className="select-input"
                  value={selectedPlayerId ?? ""}
                  onChange={(e) => handleSelectPlayer(e.target.value)}
                >
                  {players.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </select>
                <button type="button" className="btn btn-sm" onClick={handleAddPlayer} title="Track another player in this match">
                  <UserPlus size={13} />
                  Add player
                </button>
              </div>
            </header>

            <div className="stage-body">
              {errorMsg && (
                <div className="notice-bar error">
                  <span>{errorMsg}</span>
                  <button type="button" className="btn btn-sm btn-ghost" onClick={() => setErrorMsg(null)}>
                    Dismiss
                  </button>
                </div>
              )}

              {statusBanner && !errorMsg && (
                <div className="notice-bar">
                  <span>{statusBanner}</span>
                  <button type="button" className="btn btn-sm btn-ghost" onClick={() => setStatusBanner(null)}>
                    Hide
                  </button>
                </div>
              )}

              {activeJob && (
                <div className="progress-banner">
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                    <span style={{ fontWeight: 500 }}>{activeJob.message}</span>
                    <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                      <span className="tabular section-hint">
                        {Math.round(activeJob.pct)}% {activeJob.fps ? `(${activeJob.fps.toFixed(1)} fps)` : ""}{" "}
                        {formatEta(activeJob.eta_sec)}
                      </span>
                      <button
                        type="button"
                        className="btn btn-sm btn-danger"
                        onClick={() => cancelActiveJob().catch(() => {})}
                      >
                        <Square size={11} />
                        Stop
                      </button>
                    </div>
                  </div>
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${Math.min(100, Math.max(2, activeJob.pct))}%` }} />
                  </div>
                </div>
              )}

              <VideoTheater
                match={selectedMatch}
                currentTime={currentTime}
                onTimeChange={setCurrentTime}
                seekRequest={seekRequest}
                frameDetections={frameDetections}
                detectingFrame={detectingFrame}
                onDetectFrame={handleDetectFrame}
                clickMode={clickMode}
                onClickModeChange={setClickMode}
                onSelectDetectedBox={handleSelectDetectedBox}
                clicks={clicks}
                segments={segments}
                activeSegmentId={activeSegmentId}
                onSelectSegment={setActiveSegmentId}
                onAddKitSegment={handleAddKitSegment}
                onUpdateSegmentRange={handleUpdateSegmentRange}
                onRemoveSegment={handleRemoveSegment}
              />
            </div>
          </>
        )}
      </main>

      <aside className="inspector">
        <div className="inspector-tabs">
          <button
            type="button"
            className={`inspector-tab ${inspectorTab === "select" ? "active" : ""}`}
            onClick={() => setInspectorTab("select")}
          >
            Select player ({positiveClicksCount})
          </button>
          <button
            type="button"
            className={`inspector-tab ${inspectorTab === "highlights" ? "active" : ""}`}
            onClick={() => setInspectorTab("highlights")}
          >
            Highlights ({windows.length})
          </button>
        </div>

        <div className="inspector-body">
          {!selectedMatch ? (
            <div className="empty-state" style={{ padding: 20 }}>
              <p>Choose or import a match to start selecting players and reviewing highlights.</p>
            </div>
          ) : inspectorTab === "select" ? (
            <>
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                <h3 className="section-heading">1. Scan match once</h3>
                <p className="section-hint" style={{ margin: 0 }}>
                  {selectedMatch.index_status === "indexed"
                    ? "Match index is cached locally. Re-running player selection or adding teammates takes seconds."
                    : "Tracks all players and the ball locally on your Mac. Runs once per match video."}
                </p>
                {selectedMatch.index_status !== "indexed" && (
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={isBusy}
                    onClick={handleStartIndex}
                  >
                    <Play size={13} />
                    Scan match video
                  </button>
                )}
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                  <h3 className="section-heading">2. Reference clicks</h3>
                  <span className="section-hint">Aim for 2 to 3 clear angles</span>
                </div>

                {clicks.length === 0 ? (
                  <div className="notice-bar">
                    Pause on a clear frame, press Detect players, then click your box.
                  </div>
                ) : (
                  <div className="item-list">
                    {clicks.map((click) => (
                      <div key={click.id} className="click-item">
                        <div
                          className="click-item-info"
                          onClick={() => setSeekRequest({ ts: click.timestamp_sec, nonce: Date.now(), autoPlay: false })}
                        >
                          <span
                            className={`status-dot ${click.is_positive ? "indexed" : "error"}`}
                            title={click.is_positive ? "This is me" : "Not me"}
                          />
                          <div>
                            <div style={{ fontWeight: 500 }}>
                              {click.is_positive ? "This is me" : "Not me"}{" "}
                              <span className="tabular section-hint">at {formatMmSs(click.timestamp_sec)}</span>
                            </div>
                            <div className="section-hint">{click.segment_id}</div>
                          </div>
                        </div>
                        <button
                          type="button"
                          className="btn btn-sm btn-ghost"
                          onClick={async () => {
                            await deleteEnrollClick(click.id);
                            setClicks((prev) => prev.filter((c) => c.id !== click.id));
                          }}
                          aria-label="Remove click"
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div style={{ marginTop: "auto", display: "flex", flexDirection: "column", gap: 8 }}>
                <button
                  type="button"
                  className="btn btn-primary btn-block"
                  disabled={isBusy || selectedMatch.index_status !== "indexed" || positiveClicksCount === 0}
                  onClick={handleFindHighlights}
                >
                  <Plus size={14} />
                  Find my highlights
                </button>
                {selectedMatch.index_status !== "indexed" && (
                  <span className="section-hint">Scan the match video first before matching players.</span>
                )}
              </div>
            </>
          ) : (
            <HighlightsPanel
              windows={windows}
              activeWindowId={activeWindowId}
              isBusy={isBusy}
              hasClipsReady={hasClipsReady}
              geminiConfigured={Boolean(settings?.gemini_api_key_configured)}
              onSelectWindow={(win) => {
                setActiveWindowId(win.id);
                setSeekRequest({ ts: win.start_sec, nonce: Date.now(), autoPlay: true });
              }}
              onUpdateWindow={async (win, startSec, endSec, userKept) => {
                try {
                  const updated = await updateWindowTrim(win.id, startSec, endSec, userKept);
                  setWindows((prev) => prev.map((w) => (w.id === updated.id ? updated : w)));
                } catch (e) {
                  setErrorMsg(String(e));
                }
              }}
              onRunClassify={handleClassifyWindows}
              onExportReel={handleExportReel}
              onOpenSettings={() => setShowSettings(true)}
            />
          )}
        </div>
      </aside>

      {dragState.active && (
        <div className={`drop-overlay ${dragState.totalCount > 0 && dragState.validCount === 0 ? "invalid" : ""}`}>
          <FolderPlus size={34} />
          <h2>
            {dragState.totalCount > 0 && dragState.validCount === 0
              ? "Unsupported file format"
              : dragState.validCount > 1
                ? `Drop to import ${dragState.validCount} match videos`
                : "Drop match video to import"}
          </h2>
          <p>
            {dragState.totalCount > 0 && dragState.validCount === 0
              ? "Touchline accepts .MOV, .mp4, .m4v, and .mkv match recordings."
              : "Original files stay in place on disk without copying."}
          </p>
        </div>
      )}

      {showLogs && (
        <DebugLogModal
          lines={logLines}
          logsDir={settings?.logs_dir ?? null}
          hasActivePlayer={Boolean(selectedMatchId && selectedPlayerId)}
          onClose={() => setShowLogs(false)}
          onClear={async () => {
            await clearLogs();
            setLogLines([]);
          }}
          onOpenLogsDir={async () => {
            await openLogsFolder(null, null);
          }}
          onOpenPlayerArtifacts={async () => {
            await openLogsFolder(selectedMatchId, selectedPlayerId);
          }}
        />
      )}

      {showSettings && (
        <SettingsModal
          settings={settings}
          onClose={() => setShowSettings(false)}
          onSaveApiKey={async (key) => {
            const next = await saveGeminiApiKey(key);
            setSettings(next);
          }}
        />
      )}
    </div>
  );
}

export default App;
