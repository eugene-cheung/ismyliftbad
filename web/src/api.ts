const prefix = "";

export async function fetchVideos() {
  const r = await fetch(`${prefix}/api/videos`);
  if (!r.ok) throw new Error(await r.text());
  return r.json() as Promise<
    {
      id: number;
      relPath: string;
      displayName: string;
      fps: number;
      durationSec: number;
      frameCount: number;
    }[]
  >;
}

export async function registerVideo(relPath: string, meet?: string, weightClass?: string) {
  const r = await fetch(`${prefix}/api/videos/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ relPath, meet, weightClass }),
  });
  if (!r.ok) throw new Error(await r.text());
  return r.json() as Promise<{ video: { id: number; relPath: string } }>;
}

export async function saveAnnotation(body: {
  videoId: number;
  startFrame: number;
  holeFrame: number;
  endFrame: number;
  labels: Record<string, boolean>;
}) {
  const r = await fetch(`${prefix}/api/annotations`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function inferVideo(file: File) {
  const fd = new FormData();
  fd.append("file", file);
  const r = await fetch(`${prefix}/api/infer`, { method: "POST", body: fd });
  if (!r.ok) throw new Error(await r.text());
  return r.json() as Promise<InferResponse>;
}

export type InferResponse = {
  fps: number;
  width: number;
  height: number;
  frames: {
    frameIndex: number;
    timeSec: number;
    nodes: { x: number; y: number; v: number }[] | null;
  }[];
  graph: { numNodes: number; edges: [number, number][] };
  probabilities: Record<string, number>;
  meters: { depth: number; lockout: number; barPath: number };
  note?: string | null;
};
