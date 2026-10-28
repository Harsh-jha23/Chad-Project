let stopped = false;
let controller = null;

const SPACE_URL = "https://harshkumarjha23-chad-api.hf.space";

function post(message) {
  self.postMessage(message);
}

async function load() {
  post({ type: "ready", device: "Hugging Face Space", isolated: false });
}

async function generate(data) {
  stopped = false;
  controller = new AbortController();

  try {
    const messages = data.messages || [];
    const lastUserMessage = [...messages].reverse().find(
      (item) => item.role === "user" && typeof item.content === "string"
    );

    if (!lastUserMessage) {
      throw new Error("Please enter a message first.");
    }

    const response = await fetch(`${SPACE_URL}/gradio_api/call/respond`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ data: [lastUserMessage.content] }),
      signal: controller.signal
    });

    if (!response.ok) {
      throw new Error(`Hugging Face API error: ${response.status}`);
    }

    const result = await response.json();

    if (!result.event_id) {
      throw new Error("No event ID returned by Hugging Face API.");
    }

    const resultResponse = await fetch(
      `${SPACE_URL}/gradio_api/call/respond/${result.event_id}`,
      { signal: controller.signal }
    );

    if (!resultResponse.ok) {
      throw new Error(`Chat response error: ${resultResponse.status}`);
    }

    const reader = resultResponse.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let answer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done || stopped) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        if (!line.startsWith("data:")) continue;

        const payload = line.slice(5).trim();
        if (!payload || payload === "[DONE]") continue;

        try {
          const parsed = JSON.parse(payload);
          const candidate = Array.isArray(parsed) ? parsed[0] : parsed;
          if (typeof candidate === "string") answer = candidate;
          else if (candidate?.content) answer = candidate.content;
        } catch {}
      }
    }

    if (!answer && buffer.startsWith("data:")) {
      try {
        const parsed = JSON.parse(buffer.slice(5).trim());
        answer = Array.isArray(parsed) ? parsed[0] : parsed;
      } catch {}
    }

    if (stopped) {
      post({ type: "done", text: answer || "" });
      return;
    }

    if (typeof answer !== "string" || !answer.trim()) {
      throw new Error("Empty reply received. Check the Hugging Face Space logs.");
    }

    post({ type: "token", text: answer });
    post({ type: "done", text: answer });
  } catch (error) {
    if (error.name === "AbortError") {
      post({ type: "done", text: "" });
    } else {
      post({ type: "error", message: error.message || String(error) });
    }
  } finally {
    controller = null;
  }
}

self.addEventListener("message", async (event) => {
  try {
    if (event.data.type === "load") {
      await load();
    } else if (event.data.type === "generate") {
      await generate(event.data);
    } else if (event.data.type === "stop") {
      stopped = true;
      controller?.abort();
    }
  } catch (error) {
    post({ type: "error", message: error.message || String(error) });
  }
});
