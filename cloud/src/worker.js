// 노트북(live.py --push) -> POST /push (칸 상태 JSON, 토큰 필요) -> Hub(Durable Object 1개) -> 보는 사람 /events (SSE).
// 지도(map.json)와 배경(bev.jpg)은 live.py가 시작할 때 /setup/* 로 올려 Hub 저장소에 둔다 (cam이 바뀌어도 재배포 불필요).
// 웹 화면은 tools/live_web.html 그대로 (로컬 --serve와 같은 파일).
import { DurableObject } from "cloudflare:workers";
import html from "../../tools/live_web.html";

const enc = new TextEncoder();

export class Hub extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.clients = new Set();
    this.msg = null; // 마지막 칸 상태 (메모리만: 1초마다 저장하면 무료 쓰기 한도를 금방 씀)
  }

  send(w, text) {
    w.write(enc.encode(text)).catch(() => this.clients.delete(w));
  }

  async fetch(req) {
    const path = new URL(req.url).pathname;
    if (path === "/events") {
      const { readable, writable } = new TransformStream();
      const w = writable.getWriter();
      this.clients.add(w);
      this.send(w, this.msg ? `data: ${this.msg}\n\n` : ": hello\n\n");
      req.signal?.addEventListener("abort", () => { this.clients.delete(w); w.close().catch(() => {}); });
      return new Response(readable, { headers: { "content-type": "text/event-stream", "cache-control": "no-store" } });
    }
    if (path === "/push") {
      this.msg = await req.text();
      for (const w of this.clients) this.send(w, `data: ${this.msg}\n\n`);
      return new Response(`ok ${this.clients.size}`);
    }
    if (path === "/setup/map") { await this.ctx.storage.put("map", await req.text()); return new Response("ok"); }
    if (path === "/setup/bev") { await this.ctx.storage.put("bev", await req.arrayBuffer()); return new Response("ok"); }
    const key = { "/map.json": "map", "/bev.jpg": "bev" }[path];
    const body = key && await this.ctx.storage.get(key);
    if (!body) return new Response("아직 live.py --push 가 연결되지 않음", { status: 404 });
    return new Response(body, { headers: { "content-type": key === "map" ? "application/json" : "image/jpeg", "cache-control": "no-store" } });
  }
}

export default {
  async fetch(req, env) {
    const path = new URL(req.url).pathname;
    if (path === "/") return new Response(html, { headers: { "content-type": "text/html; charset=utf-8" } });
    if (path === "/push" || path.startsWith("/setup/")) {
      if (req.method !== "POST" || !env.PUSH_TOKEN || req.headers.get("authorization") !== `Bearer ${env.PUSH_TOKEN}`)
        return new Response("unauthorized", { status: 401 });
    } else if (!["/events", "/map.json", "/bev.jpg"].includes(path)) {
      return new Response("not found", { status: 404 });
    }
    return env.HUB.get(env.HUB.idFromName("live")).fetch(req);
  },
};
