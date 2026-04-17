import { useCallback, useRef, useState } from "react";
import { inferVideo, type InferResponse } from "../api";

function drawSkeleton(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  frame: InferResponse["frames"][0] | undefined,
  edges: [number, number][],
) {
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#0e141b";
  ctx.fillRect(0, 0, w, h);
  if (!frame?.nodes) return;
  const pts = frame.nodes;
  ctx.strokeStyle = "#5eead4";
  ctx.lineWidth = 2;
  for (const [a, b] of edges) {
    const pa = pts[a];
    const pb = pts[b];
    if (!pa || !pb || pa.v < 0.2 || pb.v < 0.2) continue;
    ctx.beginPath();
    ctx.moveTo(pa.x * w, pa.y * h);
    ctx.lineTo(pb.x * w, pb.y * h);
    ctx.stroke();
  }
  ctx.fillStyle = "#fbbf24";
  for (const p of pts) {
    if (p.v < 0.2) continue;
    ctx.beginPath();
    ctx.arc(p.x * w, p.y * h, 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

function pickFrame(frames: InferResponse["frames"], t: number, fps: number) {
  if (!frames.length) return undefined;
  const idx = Math.min(frames.length - 1, Math.max(0, Math.round(t * fps)));
  return frames[idx];
}

export default function DemoPage() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [result, setResult] = useState<InferResponse | null>(null);
  const [objectUrl, setObjectUrl] = useState<string | null>(null);
  const meters = result?.meters ?? { depth: 0, lockout: 0, barPath: 0 };

  const layoutCanvas = useCallback(() => {
    const v = videoRef.current;
    const c = canvasRef.current;
    if (!v || !c) return;
    const rect = v.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    if (c.width !== w || c.height !== h) {
      c.width = w;
      c.height = h;
    }
    return { w, h };
  }, []);

  const onFrame = useCallback(() => {
    const v = videoRef.current;
    const c = canvasRef.current;
    if (!v || !c || !result) return;
    const lh = layoutCanvas();
    if (!lh) return;
    const fr = pickFrame(result.frames, v.currentTime, result.fps);
    const ctx = c.getContext("2d");
    if (!ctx) return;
    drawSkeleton(ctx, lh.w, lh.h, fr, result.graph.edges);
  }, [layoutCanvas, result]);

  const onFile = async (file: File | null) => {
    if (!file) return;
    setErr("");
    setBusy(true);
    setResult(null);
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    const url = URL.createObjectURL(file);
    setObjectUrl(url);
    try {
      const data = await inferVideo(file);
      setResult(data);
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="page demo">
      <h1>Analyze</h1>
      <p className="muted">Upload a squat clip. The API runs MediaPipe + ST-GCN and returns skeleton frames.</p>
      <input type="file" accept="video/*" onChange={(e) => void onFile(e.target.files?.[0] ?? null)} />
      {busy ? <p>Processing…</p> : null}
      {err ? <p className="error">{err}</p> : null}
      {result?.note ? <p className="muted">{result.note}</p> : null}

      <div className="split">
        <div className="split-pane">
          <h3>Video</h3>
          {objectUrl ? (
            <video
              ref={videoRef}
              className="demo-video"
              src={objectUrl}
              controls
              onTimeUpdate={onFrame}
              onLoadedMetadata={() => {
                layoutCanvas();
                onFrame();
              }}
              onPlay={onFrame}
            />
          ) : (
            <div className="placeholder">No video</div>
          )}
        </div>
        <div className="split-pane">
          <h3>Skeleton (synced)</h3>
          <canvas ref={canvasRef} className="skel-canvas" />
        </div>
      </div>

      <section className="panel meters">
        <h2>Model meters</h2>
        <p className="muted small">
          Probabilities and meters come from one full-clip forward pass (constant during playback). Skeleton
          overlay tracks the video frame-by-frame.
        </p>
        <Meter label="Depth" value={meters.depth} />
        <Meter label="Lockout" value={meters.lockout} />
        <Meter label="Bar path" value={meters.barPath} />
        {result ? (
          <div className="prob-grid">
            {Object.entries(result.probabilities).map(([k, v]) => (
              <div key={k} className="prob-row">
                <span>{k}</span>
                <span>{(v * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
        ) : null}
      </section>
    </div>
  );
}

function Meter({ label, value }: { label: string; value: number }) {
  const pct = Math.min(100, Math.max(0, value * 100));
  return (
    <div className="meter">
      <div className="meter-head">
        <span>{label}</span>
        <span>{pct.toFixed(0)}%</span>
      </div>
      <div className="meter-track">
        <div className="meter-fill" style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}
