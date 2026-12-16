import { useEffect, useRef, useState } from "react";
import { Pause, Play, Plus, RotateCcw, RotateCw, ScanSearch, Trash2 } from "lucide-react";
import type { DetectedBox, EnrollClick, FrameDetections, KitSegmentDraft, MatchRecord } from "../types/models";
import { videoPathToSrc } from "../api/tauri";
import { formatMmSs } from "../utils/time";

interface VideoTheaterProps {
  match: MatchRecord;
  currentTime: number;
  onTimeChange: (t: number) => void;
  seekRequest: { ts: number; nonce: number; autoPlay?: boolean } | null;
  frameDetections: FrameDetections | null;
  detectingFrame: boolean;
  onDetectFrame: (ts: number) => void;
  clickMode: "positive" | "negative";
  onClickModeChange: (mode: "positive" | "negative") => void;
  onSelectDetectedBox: (box: DetectedBox, frameTs: number) => void;
  clicks: EnrollClick[];
  segments: KitSegmentDraft[];
  activeSegmentId: string;
  onSelectSegment: (segmentId: string) => void;
  onAddKitSegment: () => void;
  onUpdateSegmentRange: (segmentId: string, startSec: number, endSec: number) => void;
  onRemoveSegment: (segmentId: string) => void;
}

export function VideoTheater({
  match,
  currentTime,
  onTimeChange,
  seekRequest,
  frameDetections,
  detectingFrame,
  onDetectFrame,
  clickMode,
  onClickModeChange,
  onSelectDetectedBox,
  clicks,
  segments,
  activeSegmentId,
  onSelectSegment,
  onAddKitSegment,
  onUpdateSegmentRange,
  onRemoveSegment,
}: VideoTheaterProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);

  useEffect(() => {
    const el = videoRef.current;
    if (!el || !seekRequest) {
      return;
    }
    el.currentTime = Math.max(0, Math.min(match.duration_sec || el.duration || 0, seekRequest.ts));
    if (seekRequest.autoPlay) {
      el.play().catch(() => {
        /* autoplay may be blocked before user gesture */
      });
    } else {
      el.pause();
    }
  }, [seekRequest, match.duration_sec]);

  const togglePlay = () => {
    const el = videoRef.current;
    if (!el) return;
    if (el.paused) {
      el.play().catch(() => {});
    } else {
      el.pause();
    }
  };

  const jumpBy = (delta: number) => {
    const el = videoRef.current;
    if (!el) return;
    const next = Math.max(0, Math.min(match.duration_sec || el.duration || 0, el.currentTime + delta));
    el.currentTime = next;
    onTimeChange(next);
  };

  const activeSegment = segments.find((s) => s.segment_id === activeSegmentId) ?? segments[0];
  const overlayMatchesCurrentFrame =
    frameDetections !== null && Math.abs(frameDetections.timestamp_sec - currentTime) <= 0.35;

  const activeFrameClicks = clicks.filter((c) => Math.abs(c.timestamp_sec - currentTime) <= 0.35);

  const isBoxAlreadyClicked = (box: DetectedBox): EnrollClick | undefined =>
    activeFrameClicks.find(
      (c) =>
        Math.abs(c.x1 - box.x1) <= 12 &&
        Math.abs(c.y1 - box.y1) <= 12 &&
        Math.abs(c.x2 - box.x2) <= 12 &&
        Math.abs(c.y2 - box.y2) <= 12,
    );

  return (
    <>
      <div className="video-frame-shell">
        <video
          ref={videoRef}
          key={match.id}
          className="video-element"
          src={videoPathToSrc(match.video_path)}
          preload="metadata"
          onPlay={() => setIsPlaying(true)}
          onPause={() => setIsPlaying(false)}
          onTimeUpdate={(e) => onTimeChange(e.currentTarget.currentTime)}
        />

        {(overlayMatchesCurrentFrame || activeFrameClicks.length > 0) && (
          <svg
            className="detection-overlay"
            viewBox={`0 0 ${frameDetections?.width || match.width || 1920} ${frameDetections?.height || match.height || 1080}`}
            preserveAspectRatio="xMidYMid meet"
          >
            {overlayMatchesCurrentFrame &&
              frameDetections.boxes.map((box, idx) => {
                const matched = isBoxAlreadyClicked(box);
                const stroke = matched
                  ? matched.is_positive
                    ? "#2fa86e"
                    : "#d9534f"
                  : clickMode === "positive"
                    ? "rgba(238, 242, 246, 0.82)"
                    : "rgba(217, 83, 79, 0.78)";
                const fill = matched
                  ? matched.is_positive
                    ? "#2fa86e"
                    : "#d9534f"
                  : "#eef2f6";

                return (
                  <g
                    key={`${box.x1}-${box.y1}-${idx}`}
                    className="detection-box"
                    onClick={() => onSelectDetectedBox(box, frameDetections.timestamp_sec)}
                  >
                    <rect
                      x={box.x1}
                      y={box.y1}
                      width={Math.max(1, box.x2 - box.x1)}
                      height={Math.max(1, box.y2 - box.y1)}
                      stroke={stroke}
                      strokeWidth={matched ? 5 : 3}
                      fill={fill}
                      fillOpacity={matched ? 0.16 : 0.05}
                      rx={4}
                    />
                    {matched && (
                      <text
                        x={box.x1}
                        y={Math.max(26, box.y1 - 10)}
                        fill={stroke}
                        fontSize={24}
                        fontWeight={700}
                      >
                        {matched.is_positive ? "This is me" : "Not me"}
                      </text>
                    )}
                  </g>
                );
              })}

            {!overlayMatchesCurrentFrame &&
              activeFrameClicks.map((click) => {
                const stroke = click.is_positive ? "#2fa86e" : "#d9534f";
                return (
                  <g key={click.id}>
                    <rect
                      x={click.x1}
                      y={click.y1}
                      width={Math.max(1, click.x2 - click.x1)}
                      height={Math.max(1, click.y2 - click.y1)}
                      stroke={stroke}
                      strokeWidth={5}
                      fill={stroke}
                      fillOpacity={0.14}
                      rx={4}
                    />
                    <text x={click.x1} y={Math.max(26, click.y1 - 10)} fill={stroke} fontSize={24} fontWeight={700}>
                      {click.is_positive ? "This is me" : "Not me"}
                    </text>
                  </g>
                );
              })}
          </svg>
        )}
      </div>

      <div className="transport-bar">
        <div className="scrubber-row">
          <span className="tabular" style={{ minWidth: 44 }}>
            {formatMmSs(currentTime)}
          </span>
          <input
            type="range"
            className="scrubber-input"
            min={0}
            max={Math.max(1, match.duration_sec)}
            step={0.1}
            value={Math.min(currentTime, match.duration_sec || currentTime)}
            onChange={(e) => {
              const next = Number(e.target.value);
              if (videoRef.current) {
                videoRef.current.currentTime = next;
              }
              onTimeChange(next);
            }}
          />
          <span className="tabular section-hint" style={{ minWidth: 44, textAlign: "right" }}>
            {formatMmSs(match.duration_sec)}
          </span>
        </div>

        <div className="transport-controls">
          <div className="control-group">
            <button type="button" className="btn btn-sm" onClick={togglePlay}>
              {isPlaying ? <Pause size={14} /> : <Play size={14} />}
              {isPlaying ? "Pause" : "Play"}
            </button>
            <button type="button" className="btn btn-sm" onClick={() => jumpBy(-5)} title="Back 5 seconds">
              <RotateCcw size={13} />
              5s
            </button>
            <button type="button" className="btn btn-sm" onClick={() => jumpBy(5)} title="Forward 5 seconds">
              <RotateCw size={13} />
              5s
            </button>
          </div>

          <div className="control-group">
            <div className="segmented" role="group" aria-label="Click selection mode">
              <button
                type="button"
                className={clickMode === "positive" ? "active-pos" : ""}
                onClick={() => onClickModeChange("positive")}
              >
                This is me
              </button>
              <button
                type="button"
                className={clickMode === "negative" ? "active-neg" : ""}
                onClick={() => onClickModeChange("negative")}
              >
                Not me
              </button>
            </div>

            <button
              type="button"
              className="btn btn-sm btn-primary"
              disabled={detectingFrame}
              onClick={() => {
                if (videoRef.current && !videoRef.current.paused) {
                  videoRef.current.pause();
                }
                onDetectFrame(currentTime);
              }}
            >
              <ScanSearch size={14} />
              {detectingFrame ? "Detecting..." : "Detect players"}
            </button>
          </div>
        </div>
      </div>

      <div className="segments-panel">
        <div className="segments-header">
          <div>
            <h3 className="section-heading">Kit segments</h3>
            <span className="section-hint">
              Add a second segment if you put on a bib or changed shirts mid-session.
            </span>
          </div>
          <button type="button" className="btn btn-sm" onClick={onAddKitSegment}>
            <Plus size={13} />
            Kit change
          </button>
        </div>

        <div className="segment-pills">
          {segments.map((seg) => {
            const count = clicks.filter((c) => c.segment_id === seg.segment_id && c.is_positive).length;
            return (
              <button
                key={seg.segment_id}
                type="button"
                className={`segment-pill ${seg.segment_id === activeSegment?.segment_id ? "active" : ""}`}
                onClick={() => onSelectSegment(seg.segment_id)}
              >
                <span>{seg.label}</span>
                <span className="tabular section-hint">
                  {formatMmSs(seg.start_sec)} - {formatMmSs(seg.end_sec)}
                </span>
                <span className="status-badge">{count} clicks</span>
              </button>
            );
          })}
        </div>

        {activeSegment && segments.length > 1 && (
          <div className="segment-range-editor">
            <span>Active range ({activeSegment.label}):</span>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() =>
                onUpdateSegmentRange(
                  activeSegment.segment_id,
                  Math.min(currentTime, activeSegment.end_sec - 5),
                  activeSegment.end_sec,
                )
              }
            >
              Set start to {formatMmSs(currentTime)}
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() =>
                onUpdateSegmentRange(
                  activeSegment.segment_id,
                  activeSegment.start_sec,
                  Math.max(currentTime, activeSegment.start_sec + 5),
                )
              }
            >
              Set end to {formatMmSs(currentTime)}
            </button>
            <button
              type="button"
              className="btn btn-sm btn-ghost"
              onClick={() => onRemoveSegment(activeSegment.segment_id)}
              title="Remove kit segment"
            >
              <Trash2 size={13} />
              Remove
            </button>
          </div>
        )}
      </div>
    </>
  );
}
