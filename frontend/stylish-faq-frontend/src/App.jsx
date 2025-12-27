
import { useEffect, useRef, useState } from "react";
import UploadDropzone from "./components/UploadDropzone.jsx";
import ChatMessage from "./components/ChatMessage.jsx";
import TypingIndicator from "./components/TypingIndicator.jsx";
import "./styles.css";

const API_BASE = "http://localhost:8000";

export default function App() {
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [provider, setProvider] = useState("grok");
  const [uploading, setUploading] = useState(false);
  const [typing, setTyping] = useState(false);
  const [dark, setDark] = useState(true);
  const listRef = useRef(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  useEffect(() => {
    if (listRef.current) {
      listRef.current.scrollTop = listRef.current.scrollHeight;
    }
  }, [messages, typing]);

  const send = async () => {
    if (!question.trim()) return;

    const userMsg = { role: "user", content: question };
    setMessages((m) => [...m, userMsg]);
    setTyping(true);

    const form = new FormData();
    form.append("question", question);
    form.append("provider", provider);

    const t0 = performance.now();
    const res = await fetch(`${API_BASE}/ask`, { method: "POST", body: form });
    const json = await res.json();
    const t1 = performance.now();

    const clientRoundtripMs = (t1 - t0).toFixed(2);
    const assistantMsg = {
      role: "assistant",
      content: json.answer,
      timings: { client_ms: clientRoundtripMs, ...json.timings },
      provider_meta: json.provider_meta,
      provider: json.provider
    };

    setMessages((m) => [...m, assistantMsg]);
    setTyping(false);
    setQuestion("");
  };

  const uploadPdf = async (file) => {
    setUploading(true);

    const form = new FormData();
    form.append("file", file);

    const res = await fetch(`${API_BASE}/upload`, { method: "POST", body: form });
    const json = await res.json();
    setUploading(false);

    // Defensive mapping: handle both canonical and legacy keys
    const fileName = json.file_name ?? json.name ?? json.doc_id ?? "Unknown file";
    const count    = json.chunks_indexed ?? json.count ?? 0;

    setMessages((m) => [
      ...m,
      { role: "assistant", content: `Indexed "${fileName}" with ${count} chunks.` }
    ]);
  };

  return (
    <>
      {/* Header */}
      <header className="header">
        <div className="container header-inner">
          <div className="title">Chatbot</div>

          <div className="header-actions">
            <label>
              LLM
              <select
                className="select"
                value={provider}
                onChange={(e) => setProvider(e.target.value)}
              >
                <option value="grok"> Llama</option>
                <option value="openai">OpenAI</option>
              </select>
            </label>

            <button
              className="theme-toggle"
              onClick={() => setDark(!dark)}
              title="Toggle theme"
            >
              {dark ? "☀️" : "🌙"}
            </button>
          </div>
        </div>
      </header>

      {/* Main */}
      <main className="container" style={{ paddingTop: 16, paddingBottom: 80 }}>
        {/* Upload */}
        <div className="card" style={{ marginBottom: 16 }}>
          <UploadDropzone uploading={uploading} onUpload={uploadPdf} />
        </div>

        {/* Grid: Chat + Tips */}
        <div className="grid grid-3">
          {/* Chat Card */}
          <div className="card">
            <div ref={listRef} className="chat-wrap">
              {messages.length === 0 && (
                <div className="badge gray">
                  Upload your PDFs and ask: “What is....?”
                </div>
              )}

              {messages.map((m, i) => (
                <ChatMessage key={i} message={m} />
              ))}

              {typing && <TypingIndicator />}
            </div>

            {/* Input row */}
            <div style={{ display: "flex", gap: 8, marginTop: 12 }}>
              <textarea
                className="textarea"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Type your question…"
              />
              <button className="btn" onClick={send} disabled={typing}>
                Ask
              </button>
            </div>
          </div>

          {/* Tips card */}
          <div className="card">
            <h4 style={{ marginTop: 0, textAlign: "center" }}>Tips</h4>
            <ul className="badges">
              <li className="badge badge-uploading">Upload PDFs—policy, procedures, FAQs.</li>
              <li className="badge badge-ask">Ask specific questions for precise answers.</li>
              <li className="badge badge-switch">Switch LLM provider to compare output & latency.</li>
              <li className="badge badge-cache">Repeat a question to see Cache HIT to see the memory.</li>
            </ul>
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="footer">
        <div className="container footer-inner">
          <div className="footer-note">
            Built for WOOD • RAG over PDFs • FAISS • Llama/OpenAI • Timings • Cache
          </div>
        </div>
      </footer>
    </>
  );
}
