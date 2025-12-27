
export default function ChatMessage({message}) {
  const isUser = message.role === "user";

  return (
    <div className={`msg-row ${isUser ? "user" : "assistant"}`}>
      <div className={`msg-bubble ${isUser ? "user" : "assistant"}`}>
        {!isUser && (
          <div className="assistant-label">
            <span>✨ Assistant</span>
          </div>
        )}

        <div>{message.content}</div>

        {message.timings && (
          <div className="badges">
            <Badge label="Client" value={`${message.timings.client_ms} ms`} tone="gray"/>
            <Badge label="Embed" value={`${message.timings.embedding_ms} ms`} tone="blue"/>
            <Badge label="Retrieve" value={`${message.timings.retrieval_ms} ms`} tone="purple"/>
            <Badge label="LLM (provider)" value={`${message.timings.llm_provider_ms} ms`} tone="orange"/>
            <Badge label="LLM (total)" value={`${message.timings.llm_total_ms} ms`} tone="amber"/>
            <Badge label="End‑to‑end" value={`${message.timings.end_to_end_ms} ms`} tone="green"/>
          </div>
        )}

        {message.provider_meta?.cache_hit !== undefined && (
          <div className={`cache-status ${message.provider_meta.cache_hit ? "cache-hit" : "cache-miss"}`}>
            {message.provider_meta.cache_hit ? "Cache HIT (served from cache)" : "Cache MISS (fresh generation)"}
          </div>
        )}

        {message.provider_meta?.x_request_id && (
          <div className="badge gray" style={{marginTop: 6}}>
            <strong>Request ID:</strong> {message.provider_meta.x_request_id}
          </div>
        )}

        {message.provider_meta?.openai_processing_ms && (
          <div className="badge gray" style={{marginTop: 6}}>
            <strong>OpenAI processing:</strong> {message.provider_meta.openai_processing_ms} ms
          </div>
        )}
      </div>
    </div>
  );
}

function Badge({label, value, tone="gray"}) {
  return (
    <div className={`badge ${tone}`}>
      <strong>{label}</strong>: {value}
    </div>
  );
}
