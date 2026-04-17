import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fetchVideos, registerVideo, saveAnnotation } from "../api";

const LABEL_DEFS: { key: string; title: string }[] = [
  { key: "good_lift", title: "Good lift" },
  { key: "depth_fail", title: "Depth fail" },
  { key: "downward_motion", title: "Downward motion" },
  { key: "soft_lockout", title: "Soft lockout" },
  { key: "foot_movement", title: "Foot movement" },
];

export default function AnnotatePage() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [videos, setVideos] = useState<
    { id: number; displayName: string; fps: number; frameCount: number }[]
  >([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [regPath, setRegPath] = useState("clips/");
  const [meet, setMeet] = useState("");
  const [wc, setWc] = useState("");
  const [startF, setStartF] = useState(0);
  const [holeF, setHoleF] = useState(0);
  const [endF, setEndF] = useState(0);
  const [labels, setLabels] = useState<Record<string, boolean>>(() =>
    Object.fromEntries(LABEL_DEFS.map((l) => [l.key, false])),
  );
  const [status, setStatus] = useState("");
  const [currentFrame, setCurrentFrame] = useState(0);

  const selected = useMemo(
    () => videos.find((v) => v.id === selectedId) ?? null,
    [videos, selectedId],
  );
  const fps = selected?.fps && selected.fps > 0 ? selected.fps : 30;

  const refresh = useCallback(async () => {
    const list = await fetchVideos();
    setVideos(list);
  }, []);

  useEffect(() => {
    refresh().catch((e) => setStatus(String(e)));
  }, [refresh]);

  useEffect(() => {
    if (videos.length && selectedId === null) setSelectedId(videos[0].id);
  }, [videos, selectedId]);

  const syncFrameFromVideo = () => {
    const v = videoRef.current;
    if (!v) return;
    const f = Math.min(
      Math.max(0, Math.round(v.currentTime * fps)),
      Math.max(0, (selected?.frameCount ?? 1) - 1),
    );
    setCurrentFrame(f);
  };

  const goToFrame = (f: number) => {
    const v = videoRef.current;
    if (!v || !selected) return;
    const maxF = Math.max(0, selected.frameCount - 1);
    const clamped = Math.min(Math.max(0, f), maxF);
    v.currentTime = clamped / fps;
    setCurrentFrame(clamped);
  };

  const step = (delta: number) => goToFrame(currentFrame + delta);

  const onRegister = async () => {
    setStatus("");
    try {
      await registerVideo(regPath.replace(/^\/*/, ""), meet || undefined, wc || undefined);
      await refresh();
      setStatus("Registered.");
    } catch (e) {
      setStatus(String(e));
    }
  };

  const onSave = async () => {
    if (!selectedId) return;
    setStatus("");
    try {
      await saveAnnotation({
        videoId: selectedId,
        startFrame: startF,
        holeFrame: holeF,
        endFrame: endF,
        labels,
      });
      setStatus("Annotation saved.");
    } catch (e) {
      setStatus(String(e));
    }
  };

  return (
    <div className="page annotate">
      <h1>Labeling</h1>
      <p className="muted">
        Register files under <code>data/</code>, scrub frame-by-frame, then save lift phase frames and
        flags.
      </p>

      <section className="panel">
        <h2>Register clip</h2>
        <div className="row">
          <label>
            Relative path (under data/)
            <input value={regPath} onChange={(e) => setRegPath(e.target.value)} placeholder="clips/meet/wc/..." />
          </label>
        </div>
        <div className="row">
          <label>
            Meet
            <input value={meet} onChange={(e) => setMeet(e.target.value)} />
          </label>
          <label>
            Weight class
            <input value={wc} onChange={(e) => setWc(e.target.value)} />
          </label>
          <button type="button" onClick={() => void onRegister()}>
            Register
          </button>
        </div>
      </section>

      <section className="panel">
        <h2>Video</h2>
        <div className="row">
          <label>
            Clip
            <select
              value={selectedId ?? ""}
              onChange={(e) => setSelectedId(Number(e.target.value))}
            >
              {videos.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.displayName} (id {v.id})
                </option>
              ))}
            </select>
          </label>
        </div>
        {selectedId ? (
          <video
            ref={videoRef}
            className="annotate-video"
            src={`/api/videos/${selectedId}/file`}
            controls
            onTimeUpdate={syncFrameFromVideo}
            onLoadedMetadata={syncFrameFromVideo}
          />
        ) : (
          <p className="muted">No videos yet.</p>
        )}
        <div className="toolbar">
          <button type="button" onClick={() => step(-1)}>
            −1 frame
          </button>
          <button type="button" onClick={() => step(1)}>
            +1 frame
          </button>
          <span className="frame-readout">
            Frame <strong>{currentFrame}</strong> · fps {fps.toFixed(2)}
          </span>
        </div>
        <div className="row wrap">
          <button type="button" onClick={() => setStartF(currentFrame)}>
            Set start of lift
          </button>
          <button type="button" onClick={() => setHoleF(currentFrame)}>
            Set max depth (hole)
          </button>
          <button type="button" onClick={() => setEndF(currentFrame)}>
            Set end of lift
          </button>
        </div>
        <p className="muted small">
          Start: {startF} · Hole: {holeF} · End: {endF}
        </p>
      </section>

      <section className="panel">
        <h2>Labels</h2>
        <div className="label-grid">
          {LABEL_DEFS.map((l) => (
            <label key={l.key} className="check">
              <input
                type="checkbox"
                checked={labels[l.key] ?? false}
                onChange={(e) => setLabels((prev) => ({ ...prev, [l.key]: e.target.checked }))}
              />
              {l.title}
            </label>
          ))}
        </div>
        <button type="button" className="primary" onClick={() => void onSave()}>
          Save annotation
        </button>
        {status ? <p className="status">{status}</p> : null}
      </section>
    </div>
  );
}
