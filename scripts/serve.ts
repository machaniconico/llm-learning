import sirv from "sirv";
import { createServer } from "node:http";
const serve = sirv("dist", { dev: true });
createServer((req, res) => {
  res.setHeader("Access-Control-Allow-Origin", "*");
  if (!req.url?.startsWith("/llm-learning/")) {
    res.writeHead(404).end();
    return;
  }
  req.url = req.url.slice("/llm-learning".length);
  serve(req, res);
}).listen(Number(process.env.PLAYWRIGHT_PORT ?? 4321), "127.0.0.1", () =>
  console.log("Serving dist"),
);
