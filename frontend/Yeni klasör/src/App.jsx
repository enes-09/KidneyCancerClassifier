import { useState, useEffect } from 'react';

const CLASSES = ['Clearcell', 'Papillary', 'Chromophobe', 'Oncocytoma', 'Benign'];

function ModelSelector({ models, currentModel, onSelect, loading, isOpen, onToggle }) {
  return (
    <div className="card">
      <div className="card-header clickable" onClick={onToggle}>
        <div>
          <div className="card-title">Model Selection</div>
          <div className="card-description">
            {currentModel ? `Active: ${currentModel}` : 'Select a Model'}
          </div>
        </div>
        <div className="card-toggle-indicator">
          {isOpen ? '[ Hide ]' : '[ Change ]'}
        </div>
      </div>
      
      {isOpen && (
        <div className="model-list">
          {models.length === 0 && (
            <div style={{ fontSize: 11, color: 'var(--text-muted)', padding: '8px 0' }}>
              Waiting for ML service connection...
            </div>
          )}
          {models.map((m, i) => {
            const key = `${m.encoder}_${m.norm_method}`;
            const isActive = currentModel === key;
            return (
              <div
                key={i}
                className={`model-option ${isActive ? 'active' : ''} ${loading ? 'loading' : ''}`}
                onClick={() => !loading && onSelect(m.encoder, m.norm_method)}
              >
                <div className="model-info">
                  <div className="model-name">{m.encoder}</div>
                  <div className="model-meta">{m.norm_method} · {m.feat_dim}-dim</div>
                </div>
                <div className="model-folds">{m.fold_count > 0 ? `${m.fold_count} fold` : 'best'}</div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

function ImageUploader({ file, preview, onFileChange, onRemove }) {
  const [dragover, setDragover] = useState(false);

  const handleDrop = (e) => {
    e.preventDefault();
    setDragover(false);
    const dropped = e.dataTransfer.files[0];
    if (dropped && dropped.type.startsWith('image/')) {
      onFileChange(dropped);
    }
  };

  const handleDragOver = (e) => { e.preventDefault(); setDragover(true); };
  const handleDragLeave = () => setDragover(false);

  const handleInputChange = (e) => {
    const selected = e.target.files[0];
    if (selected) onFileChange(selected);
  };

  const formatSize = (bytes) => {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
  };

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <div className="card-title">Upload Image</div>
          <div className="card-description">Pathology slide image</div>
        </div>
      </div>

      {!file ? (
        <label
          className={`upload-zone ${dragover ? 'dragover' : ''}`}
          onDrop={handleDrop}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
        >
          <input
            type="file"
            accept="image/*"
            onChange={handleInputChange}
            style={{ display: 'none' }}
          />
          <div className="upload-text">Drag & drop slide image or click to browse</div>
          <div className="upload-hint">PNG, JPG formats supported</div>
        </label>
      ) : (
        <div className="upload-zone has-file">
          <img src={preview} alt="Preview" className="upload-preview" />
          <div className="upload-file-info">
            <span className="upload-file-name" title={file.name}>{file.name}</span>
            <span className="upload-file-size">{formatSize(file.size)}</span>
            <button className="upload-remove" onClick={onRemove} title="Remove">✕</button>
          </div>
        </div>
      )}
    </div>
  );
}

function PredictionResult({ result, groundTruth }) {
  if (!result) return null;

  const { predicted_class, confidence, probabilities, patch_count, total_patches } = result;

  const eliminated = total_patches != null ? total_patches - patch_count : null;
  const keptPct = total_patches ? ((patch_count / total_patches) * 100).toFixed(1) : null;

  let verdictType = 'neutral';
  let verdictLabel = `Prediction: ${predicted_class}`;
  let verdictDetail = 'Ground truth could not be detected from filename.';

  if (groundTruth) {
    if (predicted_class.toLowerCase() === groundTruth.toLowerCase()) {
      verdictType = 'correct';
      verdictLabel = 'CORRECT PREDICTION';
      verdictDetail = `Ground Truth (from filename): ${groundTruth} | Prediction: ${predicted_class}`;
    } else {
      verdictType = 'incorrect';
      verdictLabel = 'WRONG PREDICTION';
      verdictDetail = `Ground Truth (from filename): ${groundTruth} | Prediction: ${predicted_class}`;
    }
  }

  const winnerClass = predicted_class;

  return (
    <>
      {/* Verdict Banner */}
      <div className={`result-verdict ${verdictType}`}>
        <div className="verdict-label">{verdictLabel}</div>
        <div className="verdict-detail">{verdictDetail}</div>
      </div>

      {/* Stats */}
      <div className="prediction-details">
        <div className="detail-card">
          <div className="detail-card-value">{predicted_class}</div>
          <div className="detail-card-label">Class</div>
        </div>
        <div className="detail-card">
          <div className="detail-card-value">{(confidence * 100).toFixed(1)}%</div>
          <div className="detail-card-label">Confidence</div>
        </div>
        <div className="detail-card">
          <div className="detail-card-value">{result.inference_time_seconds || result.total_time_seconds || '-'}s</div>
          <div className="detail-card-label">Time</div>
        </div>
      </div>

      {/* Patch Stats — compact inline */}
      <div className="card" style={{ padding: '10px 16px' }}>
        <div className="patch-stats">
          <div className="patch-stat-row">
            <span className="patch-stat-label">Total</span>
            <span className="patch-stat-value total">{total_patches ?? '—'}</span>
          </div>
          <div className="patch-stat-divider" />
          <div className="patch-stat-row">
            <span className="patch-stat-label">Eliminated</span>
            <span className="patch-stat-value eliminated">{eliminated != null ? `−${eliminated}` : '—'}</span>
          </div>
          <div className="patch-stat-divider" />
          <div className="patch-stat-row highlight">
            <span className="patch-stat-label">Used for inference</span>
            <span className="patch-stat-value kept">
              {patch_count}
              {keptPct != null && <span className="patch-stat-pct"> ({keptPct}%)</span>}
            </span>
          </div>
        </div>
      </div>

      {/* Probability Bars */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">Class Probabilities</div>
          </div>
        </div>
        <div className="prob-bars">
          {CLASSES.map(cls => {
            const prob = probabilities[cls] || 0;
            const pct = (prob * 100).toFixed(1);
            const isWinner = cls === winnerClass;
            return (
              <div className="prob-row" key={cls}>
                <div className="prob-label">{cls}</div>
                <div className="prob-bar-track">
                  <div
                    className={`prob-bar-fill ${isWinner ? 'winner' : ''}`}
                    style={{ width: `${Math.min(Math.max(prob * 100, 2), 100)}%` }}
                  />
                </div>
                <span className="prob-value-outside">{pct}%</span>
              </div>
            );
          })}
        </div>
      </div>
    </>
  );
}

function HeatmapViewer({ result }) {
  if (!result || !result.heatmap) return null;

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <div className="card-title">Attention Heatmap</div>
          <div className="card-description">Regions the model focused on</div>
        </div>
      </div>
      <div className="heatmap-container">
        <div className="heatmap-panel">
          <div className="heatmap-panel-header">Original Slide</div>
          <img
            src={`data:image/jpeg;base64,${result.original}`}
            alt="Original"
            className="heatmap-image"
          />
        </div>
        <div className="heatmap-panel">
          <div className="heatmap-panel-header">Attention Heatmap</div>
          <img
            src={`data:image/jpeg;base64,${result.heatmap}`}
            alt="Heatmap"
            className="heatmap-image"
          />
        </div>
      </div>
    </div>
  );
}

const API_BASE = 'http://localhost:8080/api';

function App() {
  const [models, setModels] = useState([]);
  const [currentModel, setCurrentModel] = useState(null);
  const [modelLoading, setModelLoading] = useState(false);
  const [serviceStatus, setServiceStatus] = useState('disconnected');
  const [modelSelectorOpen, setModelSelectorOpen] = useState(true);

  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [groundTruth, setGroundTruth] = useState(null);

  const [result, setResult] = useState(null);
  const [predicting, setPredicting] = useState(false);
  const [predictMode, setPredictMode] = useState(null);

  const [toast, setToast] = useState(null);

  const showToast = (message, type = 'error') => {
    setToast({ message, type });
    setTimeout(() => setToast(null), 4000);
  };

  const fetchModels = async (showLoading = false) => {
    try {
      if (showLoading) setServiceStatus('loading');
      const res = await fetch(`${API_BASE}/models`);
      if (!res.ok) throw new Error('API error');
      const data = await res.json();
      setModels(data.models || []);
      setCurrentModel(data.current || null);
      setServiceStatus('connected');
    } catch {
      setServiceStatus('disconnected');
    }
  };

  useEffect(() => {
    fetchModels(true);
  }, []);

  useEffect(() => {
    const interval = setInterval(() => {
      if (!predicting && !modelLoading) {
        fetchModels(false);
      }
    }, 10000);
    return () => clearInterval(interval);
  }, [predicting, modelLoading]);

  const handleModelSelect = async (encoder, normMethod) => {
    const key = `${encoder}_${normMethod}`;
    if (currentModel === key) return;

    setModelLoading(true);
    try {
      const res = await fetch(`${API_BASE}/load-model`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ encoder, normMethod }),
      });
      if (!res.ok) throw new Error('Model could not be loaded');
      const data = await res.json();
      setCurrentModel(data.config);
      showToast(`Model loaded: ${encoder} + ${normMethod}`, 'success');
      setModelSelectorOpen(false);
    } catch (e) {
      showToast(`Model load error: ${e.message}`);
    } finally {
      setModelLoading(false);
    }
  };

  const handleFileChange = (f) => {
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResult(null);

    // Auto-detect Ground Truth from filename
    const filename = f.name.toLowerCase();
    let detected = null;
    for (const cls of CLASSES) {
      if (filename.includes(cls.toLowerCase())) {
        detected = cls;
        break;
      }
    }
    setGroundTruth(detected);
  };

  const handleFileRemove = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    setGroundTruth(null);
  };

  const handlePredict = async (withHeatmap = false) => {
    if (!file || !currentModel) return;

    setPredicting(true);
    setPredictMode(withHeatmap ? 'heatmap' : 'predict');
    setResult(null);

    const formData = new FormData();
    formData.append('file', file);

    const endpoint = withHeatmap ? 'predict-with-heatmap' : 'predict';

    try {
      const res = await fetch(`${API_BASE}/${endpoint}`, {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || 'Prediction failed');
      }
      const data = await res.json();
      setResult(data);
    } catch (e) {
      showToast(`Prediction error: ${e.message}`);
    } finally {
      setPredicting(false);
      setPredictMode(null);
    }
  };

  const canPredict = file && currentModel && !predicting;

  return (
    <div className="app">
      {/* Header */}
      <header className="header">
        <div className="header-brand">
          <div className="header-title">Kidney Cancer Classifier</div>
          <div className="header-subtitle">CLAM / Pathology Classification Interface · Developer: Enes Kerim Kulpu</div>
        </div>
        <div className="header-status">
          <div className={`status-dot ${serviceStatus}`}></div>
          {serviceStatus === 'connected' && 'Service Connected'}
          {serviceStatus === 'disconnected' && 'No Connection'}
          {serviceStatus === 'loading' && 'Connecting...'}
        </div>
      </header>

      {/* Main Content */}
      <div className="main-content">
        {/* Sidebar */}
        <aside className="sidebar">
          <ModelSelector
            models={models}
            currentModel={currentModel}
            onSelect={handleModelSelect}
            loading={modelLoading}
            isOpen={modelSelectorOpen}
            onToggle={() => setModelSelectorOpen(!modelSelectorOpen)}
          />

          <ImageUploader
            file={file}
            preview={preview}
            onFileChange={handleFileChange}
            onRemove={handleFileRemove}
          />

          <div className="actions">
            <button
              className="btn btn-primary"
              disabled={!canPredict}
              onClick={() => handlePredict(true)}
            >
              {predicting && predictMode === 'heatmap' ? (
                <><div className="btn-spinner"></div> Analyzing...</>
              ) : (
                <>Predict + Generate Heatmap</>
              )}
            </button>
            <button
              className="btn btn-secondary"
              disabled={!canPredict}
              onClick={() => handlePredict(false)}
            >
              {predicting && predictMode === 'predict' ? (
                <><div className="btn-spinner"></div> Predicting...</>
              ) : (
                <>Quick Predict (No Heatmap)</>
              )}
            </button>
          </div>
        </aside>

        {/* Results */}
        <main className="results-panel">
          {predicting && (
            <div className="loading-overlay">
              <div className="loading-spinner-ring"></div>
              <div className="loading-text">
                {predictMode === 'heatmap' ? 'Generating Prediction + Heatmap...' : 'Running Prediction...'}
              </div>
              <div className="loading-subtext">
                Slide is being tiled into patches and features are being extracted
              </div>
            </div>
          )}

          {!predicting && !result && (
            <div className="empty-state">
              <div className="empty-state-title">Ready for Analysis</div>
              <div className="empty-state-desc">
                Select a model from the left panel, upload an image, and start prediction.
              </div>
            </div>
          )}

          {!predicting && result && (
            <>
              <PredictionResult result={result} groundTruth={groundTruth} />
              <HeatmapViewer result={result} />
            </>
          )}
        </main>
      </div>

      {/* Toast */}
      {toast && (
        <div className={`toast ${toast.type}`}>
          {toast.message}
        </div>
      )}
    </div>
  );
}

export default App;
