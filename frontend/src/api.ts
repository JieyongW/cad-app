// API client utilities for the cadrille frontend.

export type Mode = "text" | "llm_text" | "pc" | "img";

export interface InferPayload {
  prompt?: string;
  ext?: string;
  source?: "mesh" | "image";
  max_new_tokens?: number;
  temperature?: number;
  use_agent?: boolean;
  use_llm_fallback?: boolean;
  max_rounds?: number;
  n_candidates?: number;
  target_chamfer?: number;
}

export interface GeometryReport {
  ok: boolean;
  checks: Record<string, boolean | null>;
  metrics: {
    volume?: number | null;
    bbox?: [number, number, number] | null;
    n_solids?: number | null;
    n_components?: number | null;
    n_naked_edges?: number | null;
    chamfer_distance?: number | null;
  };
  errors: string[];
  warnings: string[];
}

export type WsEvent =
  | { type: "token"; data: string }
  | { type: "done"; code: string; ok?: boolean; job_id?: string;
      n_attempts?: number; report?: GeometryReport | null }
  | { type: "error"; message: string }
  | { type: "agent_start" }
  | { type: "candidate_start"; i: number; temperature: number }
  | { type: "candidate_done"; i: number; code: string }
  | { type: "agent_round"; round: number; message: string }
  | { type: "agent_attempt"; round: number; ok: boolean;
      source?: string;
      stage?: string | null; error?: string | null;
      summary?: string | null; report?: GeometryReport | null }
  | { type: "agent_repair_start"; round: number }
  | { type: "agent_repair_error"; round: number; error: string };

export interface StreamHandlers {
  onToken: (t: string) => void;
  onDone: (ev: Extract<WsEvent, { type: "done" }>) => void;
  onError?: (msg: string) => void;
  onAgentEvent?: (ev: WsEvent) => void;
  onClose?: () => void;
}

export function inferStream(
  mode: Mode,
  payload: InferPayload,
  blob: Blob | null,
  handlers: StreamHandlers,
): () => void {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${location.host}/ws/infer`;
  const ws = new WebSocket(url);
  let closed = false;

  ws.onopen = async () => {
    ws.send(JSON.stringify({ mode, payload }));
    if (blob) ws.send(await blob.arrayBuffer());
  };
  ws.onmessage = (ev) => {
    if (typeof ev.data !== "string") return;
    let parsed: WsEvent;
    try { parsed = JSON.parse(ev.data); } catch { return; }
    if (parsed.type === "token") handlers.onToken(parsed.data);
    else if (parsed.type === "done") handlers.onDone(parsed);
    else if (parsed.type === "error") handlers.onError?.(parsed.message);
    else handlers.onAgentEvent?.(parsed);
  };
  ws.onerror = () => { if (!closed) handlers.onError?.("WebSocket error"); };
  ws.onclose = () => { handlers.onClose?.(); };
  return () => {
    closed = true;
    if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) ws.close();
  };
}

export interface ExecuteResult {
  ok: boolean;
  job_id?: string;
  stage?: string;
  error?: string;
  traceback?: string;
  report?: GeometryReport;
  summary?: string;
}

export async function executeCadquery(code: string, timeout = 30, validate = true): Promise<ExecuteResult> {
  const r = await fetch(`/api/cadquery/execute`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ code, timeout, validate }),
  });
  if (!r.ok) {
    const txt = await r.text();
    return { ok: false, error: `HTTP ${r.status}: ${txt}` };
  }
  return r.json();
}

export const fileUrl = (jobId: string, kind: "stl" | "step") =>
  `/api/files/${jobId}/${kind}`;

export interface HealthInfo {
  model_loaded: boolean;
  checkpoint: string;
  output_dir: string;
  llm_text_enabled: boolean;
  agent_enabled: boolean;
  llm_fallback_enabled: boolean;
}

export async function getHealth(): Promise<HealthInfo | null> {
  try {
    const r = await fetch("/api/health");
    if (!r.ok) return null;
    return r.json();
  } catch {
    return null;
  }
}
