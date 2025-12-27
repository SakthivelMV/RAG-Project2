
import {useRef, useState} from "react";

export default function UploadDropzone({onUpload, uploading}) {
  const ref = useRef(null);
  const [dragActive, setDragActive] = useState(false);

  const onFile = async (fileList) => {
    const file = fileList?.[0];
    if (!file) return;
    if (file.type !== "application/pdf") {
      alert("Please select a PDF file.");
      return;
    }
    await onUpload(file);
  };

  const handleClick = () => ref.current?.click();
  const handleChange = (e) => onFile(e.target.files);

  const prevent = (e) => { e.preventDefault(); e.stopPropagation(); };
  const onDragEnter = (e) => { prevent(e); setDragActive(true); };
  const onDragLeave = (e) => { prevent(e); setDragActive(false); };
  const onDragOver  = (e) => { prevent(e); };
  const onDrop      = (e) => {
    prevent(e);
    setDragActive(false);
    const files = e.dataTransfer.files;
    onFile(files);
  };

  return (
    <div
      className={`dropzone ${dragActive ? "drag-active" : ""}`}
      onClick={handleClick}
      onDragEnter={onDragEnter}
      onDragLeave={onDragLeave}
      onDragOver={onDragOver}
      onDrop={onDrop}
      style={{opacity: uploading ? 0.6 : 1}}
      title="Drop a PDF or click to select"
    >
      <input
        ref={ref}
        type="file"
        accept="application/pdf"
        style={{display:"none"}}
        onChange={handleChange}
      />
      <div className="drop-icon" style={{fontSize: 24, color: "var(--brand)"}}>📄</div>
      <div className="drop-desc">
        <div className="drop-title">Drag & drop your PDF, or click to select</div>
        <div className="drop-sub">We will index it and make it searchable.</div>
      </div>
      {uploading && <div className="drop-progress">Uploading & indexing........</div>}
    </div>
  );
}
