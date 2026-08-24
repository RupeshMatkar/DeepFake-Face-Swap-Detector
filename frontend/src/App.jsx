import { useState, useRef, useEffect } from 'react';

const ALLOWED_TYPES = ['video/mp4', 'video/x-msvideo', 'video/quicktime', 'video/x-matroska', 'video/webm'];
const ALLOWED_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv', '.webm'];
const MAX_SIZE_MB = 50;
const MAX_SIZE_BYTES = MAX_SIZE_MB * 1024 * 1024;

function App() {
  const [file, setFile] = useState(null);
  const [error, setError] = useState(null);
  const [jobId, setJobId] = useState(null);
  const [status, setStatus] = useState(null); // 'queued', 'processing', 'completed', 'failed'
  const [result, setResult] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);

  const fileInputRef = useRef(null);

  useEffect(() => {
    let intervalId;
    if (jobId && (status === 'queued' || status === 'processing' || status === null)) {
      intervalId = setInterval(async () => {
        try {
          const res = await fetch(`/api/jobs/${jobId}`);
          if (!res.ok) {
            throw new Error(`Failed to fetch job status: ${res.statusText}`);
          }
          const data = await res.json();
          setStatus(data.status);

          if (data.status === 'completed') {
            setResult(data.result);
            clearInterval(intervalId);
          } else if (data.status === 'failed') {
            setError(data.error || 'Processing failed');
            clearInterval(intervalId);
          }
        } catch (err) {
          setError(err.message || 'Network error while checking status');
          setStatus('failed');
          clearInterval(intervalId);
        }
      }, 2000);
    }
    return () => clearInterval(intervalId);
  }, [jobId, status]);

  const validateFile = (selectedFile) => {
    setError(null);
    if (!selectedFile) return false;

    // Check size
    if (selectedFile.size > MAX_SIZE_BYTES) {
      setError(`File size exceeds ${MAX_SIZE_MB}MB limit.`);
      return false;
    }

    // Check extension
    const extension = selectedFile.name.substring(selectedFile.name.lastIndexOf('.')).toLowerCase();
    if (!ALLOWED_EXTENSIONS.includes(extension) && !ALLOWED_TYPES.includes(selectedFile.type)) {
      setError(`Invalid file type. Allowed types: ${ALLOWED_EXTENSIONS.join(', ')}`);
      return false;
    }

    return true;
  };

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    if (validateFile(selectedFile)) {
      setFile(selectedFile);
    } else {
      setFile(null);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const droppedFile = e.dataTransfer.files[0];
    if (validateFile(droppedFile)) {
      setFile(droppedFile);
    }
  };

  const handleUpload = async () => {
    if (!file) return;

    setIsUploading(true);
    setError(null);
    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch('/api/analyze', {
        method: 'POST',
        body: formData,
      });

      if (!res.ok) {
        const errorData = await res.json().catch(() => ({}));
        throw new Error(errorData.detail || `Upload failed: ${res.statusText}`);
      }

      const data = await res.json();
      setJobId(data.job_id);
      setStatus('queued');
    } catch (err) {
      setError(err.message || 'Network error during upload');
    } finally {
      setIsUploading(false);
    }
  };

  const handleReset = () => {
    setFile(null);
    setError(null);
    setJobId(null);
    setStatus(null);
    setResult(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const formatSize = (bytes) => {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  };

  return (
    <div className="app-container">
      <header className="app-header">
        <h1>Deepfake Face-Swap Detector</h1>
        <p>Upload a video to analyze if it contains AI-generated deepfake face swaps.</p>
      </header>

      <main className="app-main">
        {/* Upload Section */}
        {!jobId && !result && (
          <div className="card upload-card">
            <div
              className={`dropzone ${isDragging ? 'dragging' : ''}`}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current.click()}
            >
              <input
                type="file"
                ref={fileInputRef}
                onChange={handleFileChange}
                accept={ALLOWED_EXTENSIONS.join(',')}
                style={{ display: 'none' }}
              />
              <div className="dropzone-content">
                <svg className="upload-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
                </svg>
                {file ? (
                  <div className="file-info">
                    <span className="file-name">{file.name}</span>
                    <span className="file-size">{formatSize(file.size)}</span>
                  </div>
                ) : (
                  <>
                    <p className="dropzone-text">Drag and drop a video file here, or click to select</p>
                    <p className="dropzone-hint">Supported formats: MP4, AVI, MOV, MKV, WEBM (Max {MAX_SIZE_MB}MB)</p>
                  </>
                )}
              </div>
            </div>

            {error && <div className="error-message">{error}</div>}

            <div className="actions">
              <button
                className="btn primary-btn"
                onClick={handleUpload}
                disabled={!file || isUploading}
              >
                {isUploading ? (
                  <span className="btn-content">
                    <span className="spinner"></span> Uploading...
                  </span>
                ) : 'Analyze Video'}
              </button>
              {file && (
                <button className="btn secondary-btn" onClick={handleReset} disabled={isUploading}>
                  Clear
                </button>
              )}
            </div>
          </div>
        )}

        {/* Status Section */}
        {jobId && status && status !== 'completed' && status !== 'failed' && (
          <div className="card status-card">
            <h2>Analyzing Video...</h2>
            <div className="status-indicator">
              <div className="dots-container">
                <div className="dot"></div>
                <div className="dot"></div>
                <div className="dot"></div>
              </div>
            </div>
            <div className="status-text">
              Status: <span className={`status-badge ${status}`}>{status.toUpperCase()}</span>
            </div>
            <p className="status-hint">This may take a few moments depending on the video length.</p>
          </div>
        )}

        {/* Error State for processing */}
        {status === 'failed' && (
          <div className="card error-card">
            <svg className="error-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
            <h2>Analysis Failed</h2>
            <p className="error-message">{error}</p>
            <button className="btn primary-btn" onClick={handleReset}>Try Another Video</button>
          </div>
        )}

        {/* Result Card */}
        {status === 'completed' && result && (
          <div className="card result-card">
            <div className="result-header">
              <h2>Analysis Complete</h2>
            </div>

            <div className="verdict-container">
              <div className={`verdict-badge ${result.is_fake ? 'fake' : 'real'}`}>
                {result.is_fake ? 'FAKE' : 'REAL'}
              </div>
            </div>

            <div className="confidence-container">
              <div className="confidence-label">
                <span>Fake Probability</span>
                <span>{(result.fake_probability * 100).toFixed(1)}%</span>
              </div>
              <div className="confidence-bar-bg">
                <div
                  className={`confidence-bar-fill ${result.is_fake ? 'fake-fill' : 'real-fill'}`}
                  style={{ width: `${Math.max(0, Math.min(100, result.fake_probability * 100))}%` }}
                ></div>
              </div>
            </div>

            <div className="stats-container">
              <h3>Frame Statistics</h3>
              <div className="stats-grid">
                <div className="stat-item">
                  <span className="stat-value">{result.frames_scored || 0}</span>
                  <span className="stat-label">Frames Scored</span>
                </div>
                <div className="stat-item">
                  <span className="stat-value">{result.frames_skipped || 0}</span>
                  <span className="stat-label">Frames Skipped (No Face)</span>
                </div>
              </div>
            </div>

            <button className="btn primary-btn analyze-another-btn" onClick={handleReset}>
              Analyze Another Video
            </button>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
