
let stopped = false;
let controller = null;

const SPACE_URL = "https://harshkumarjha23-chad-api.hf.space";

function post(message) {
  self.postMessage(message);
}

function extractAnswer(value) {
  if (typeof value === "string") {
    return value;
  }

  if (Array.isArray(value)) {
    // Gradio may return [answer] or nested arrays.
    for (let i = value.length - 1; i >= 0; i--) {
      const answer = extractAnswer(value[i]);
      if (answer.trim()) return answer;
    }
    return "";
  }

  if (value && typeof value === "object") {
    if (value.role === "assistant" && value.content != null) {
      return extractAnswer(value.content);
    }

    if (value.content != null) {
      return extractAnswer(value.content);
    }

    if (value.text != null) {
      return extractAnswer(value.text);
    }

    if (value.data != null) {
      return extractAnswer(value.data);
    }
  }

  return "";
}

async function load() {
  // The model is hosted by Hugging Face, not loaded in this browser.
  post({
    type: "ready",
    device: "Hugging Face Space",
    isolated: false
  });
}

async function generate(data) {
  stopped = false;
  controller = new AbortController();

  try {
    const messages = Array.isArray(data.messages)
      ? data.messages
      : [];

    const lastUserMessage = [...messages]
      .reverse()
      .find(
        (item) =>
          item?.role === "user" &&
          typeof item.content === "string"
      );

    if (!lastUserMessage || !lastUserMessage.content.trim()) {
      throw new Error("Please enter a message first.");
    }

    // Start a Gradio API request.
    const response = await fetch(
      `${SPACE_URL}/gradio_api/call/respond`,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          data: [lastUserMessage.content.trim()]
        }),
        signal: controller.signal
      }
    );

    if (!response.ok) {
      const details = await response.text();
      throw new Error(
        `Hugging Face request failed (${response.status}): ${details.slice(0, 300)}`
      );
    }

    const requestResult = await response.json();

    if (!requestResult.event_id) {
      throw new Error(
        `Gradio did not return an event ID: ${JSON.stringify(requestResult)}`
      );
    }

    // Read the server-sent event stream for the completed response.
    const resultResponse = await fetch(
      `${SPACE_URL}/gradio_api/call/respond/${encodeURIComponent(requestResult.event_id)}`,
      {
        method: "GET",
        signal: controller.signal
      }
    );

    if (!resultResponse.ok) {
      const details = await resultResponse.text();
      throw new Error(
        `Chat response failed (${resultResponse.status}): ${details.slice(0, 300)}`
      );
    }

    if (!resultResponse.body) {
      throw new Error("The Hugging Face API returned an empty response stream.");
    }

    const reader = resultResponse.body.getReader();
    const decoder = new TextDecoder();

    let buffer = "";
    let answer = "";
    let serverError = "";

    function processEvent(block) {
      const lines = block.split(/\r?\n/);
      let eventName = "";
      const dataLines = [];

      for (const line of lines) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trimStart());
        }
      }

      if (dataLines.length === 0) return;

      const payload = dataLines.join("\n");

      if (payload === "[DONE]") return;

      let parsed;

      try {
        parsed = JSON.parse(payload);
      } catch {
        if (eventName === "error") {
          serverError = payload || "Unknown Gradio error.";
        }
        return;
      }

      if (eventName === "error") {
        serverError =
          extractAnswer(parsed) ||
          JSON.stringify(parsed);
        return;
      }

      const extracted = extractAnswer(parsed);

      if (extracted.trim()) {
        answer = extracted.trim();
      }
    }

    while (true) {
      const { value, done } = await reader.read();

      if (done || stopped) break;

      buffer += decoder.decode(value, { stream: true });

      // SSE events are separated by a blank line.
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() || "";

      for (const block of blocks) {
        processEvent(block);
      }
    }

    // Flush any remaining bytes and process the final event.
    if (!stopped) {
      buffer += decoder.decode();

      if (buffer.trim()) {
        processEvent(buffer);
      }
    }

    if (stopped) {
      post({ type: "done", text: answer });
      return;
    }

    if (serverError) {
      throw new Error(`Gradio generation error: ${serverError}`);
    }

    if (!answer) {
      throw new Error(
        "Gradio returned no text. Check the API response format and Space logs."
      );
    }

    post({ type: "token", text: answer });
    post({ type: "done", text: answer });

  } catch (error) {
    if (error.name === "AbortError") {
      post({ type: "done", text: "" });
    } else {
      post({
        type: "error",
        message: error.message || String(error)
      });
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
    post({
      type: "error",
      message: error.message || String(error)
    });
  }
});
