
import { useState } from "react";

import {
  ShieldCheck,
  LayoutDashboard,
  ScanSearch,
  History,
  Settings,
  Bell,
  Globe,
  Activity,
  LockKeyhole,
  ArrowUpRight,
  ShieldAlert,
  CheckCircle2,
  LoaderCircle,
  Radar,
  Zap,
  BrainCircuit,
  TrendingUp,
  TrendingDown,
  BarChart3
} from "lucide-react";

const API_URL = "http://127.0.0.1:8000";

function App() {
  const [url, setUrl] = useState("");
  const [loading, setLoading] = useState(false);

  const [result, setResult] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [scanHistory, setScanHistory] = useState([]);

  const [error, setError] = useState("");
  const [explanationError, setExplanationError] = useState("");

  async function scanURL(e) {
    e.preventDefault();

    if (!url.trim()) return;

    setLoading(true);
    setResult(null);
    setExplanation(null);
    setError("");
    setExplanationError("");

    const scannedURL = url.trim();

    try {
      // 1. Get URL prediction
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          url: scannedURL
        })
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "Unable to scan this URL."
        );
      }

      setResult(data);
      setScanHistory((previous) => [
        {
          id: `${Date.now()}-${Math.random()}`,
          url: data.url || scannedURL,
          prediction: data.prediction,
          scannedAt: new Date().toLocaleString()
        },
        ...previous
      ]);

      // 2. Get SHAP explanation
      try {
        const explainResponse = await fetch(
          `${API_URL}/explain`,
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json"
            },
            body: JSON.stringify({
              url: scannedURL
            })
          }
        );

        const explainData = await explainResponse.json();

        if (!explainResponse.ok) {
          throw new Error(
            explainData.detail || "SHAP explanation failed."
          );
        }

        setExplanation(explainData);

      } catch (err) {
        setExplanationError(err.message);
      }

    } catch (err) {
      setError(
        err.message.includes("Failed to fetch")
          ? "Cannot connect to FastAPI. Check whether your backend is running."
          : err.message
      );

    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app-shell">

      {/* SIDEBAR */}
      <aside className="sidebar">

        <div className="brand">
          <div className="brand-icon">
            <ShieldCheck size={25} />
          </div>

          <div>
            <h2>
              PhishGuard<span>AI</span>
            </h2>
            <p>SECURITY INTELLIGENCE</p>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav>
          <a className="nav-item active" href="#overview">
            <LayoutDashboard size={18} />
            Overview
          </a>

          <a className="nav-item" href="#scanner">
            <ScanSearch size={18} />
            URL Scanner
          </a>

          <a className="nav-item" href="#activity">
            <History size={18} />
            Scan Activity
          </a>
        </nav>

        <div className="nav-label tools-label">SYSTEM</div>

        <nav>
          <a className="nav-item" href="#status">
            <Settings size={18} />
            System Status
          </a>
        </nav>

        <div className="sidebar-bottom">

          <div className="protection-card">
            <div className="protection-icon">
              <LockKeyhole size={18} />
            </div>

            <h4>Protection active</h4>

            <p>
              URL detection engine is connected.
            </p>

            <span>
              <i /> API connected
            </span>
          </div>

          <div className="profile">
            <div className="avatar">PG</div>

            <div>
              <strong>Security Admin</strong>
              <small>Administrator</small>
            </div>

            <Settings size={17} />
          </div>

        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="main-content">

        <header className="topbar">

          <div className="breadcrumb">
            Workspace <span>/</span> Overview
          </div>

          <div className="top-actions">

            <div className="system-pill">
              <i /> All systems operational
            </div>

            <button
              className="icon-button"
              aria-label="Notifications"
            >
              <Bell size={19} />
            </button>

            <div className="top-avatar">PG</div>

          </div>
        </header>

        <section className="dashboard" id="overview">

          {/* WELCOME */}
          <div className="welcome-row">

            <div>
              <div className="eyebrow">
                <span /> CYBERSECURITY INTELLIGENCE PLATFORM
              </div>

              <h1>
                Security <span>Overview</span>
              </h1>

              <p>
                Monitor suspicious URLs and identify potential phishing threats.
              </p>
            </div>

            <div className="live-badge">
              <Activity size={15} />
              LIVE MONITORING
            </div>

          </div>

          {/* STATISTICS */}
          <div className="stats-grid">

            <div className="stat-card">
              <div className="stat-top">
                <span>Total scans</span>
                <div className="stat-icon blue">
                  <ScanSearch />
                </div>
              </div>

              <h2>{scanHistory.length}</h2>
              <p>Successful scans this session</p>
            </div>

            <div className="stat-card">
              <div className="stat-top">
                <span>Threats detected</span>
                <div className="stat-icon red">
                  <ShieldAlert />
                </div>
              </div>

              <h2>{scanHistory.filter((scan) => scan.prediction === "Phishing").length}</h2>
              <p>URLs classified as phishing</p>
            </div>

            <div className="stat-card">
              <div className="stat-top">
                <span>Safe URLs</span>
                <div className="stat-icon green">
                  <ShieldCheck />
                </div>
              </div>

              <h2>{scanHistory.filter((scan) => scan.prediction === "Legitimate").length}</h2>
              <p>URLs classified as legitimate</p>
            </div>

            <div className="stat-card">
              <div className="stat-top">
                <span>Detection engine</span>
                <div className="stat-icon purple">
                  <Radar />
                </div>
              </div>

              <h2 className="engine-value">Active</h2>

              <p>
                <span className="online-dot" />
                ML prediction service
              </p>
            </div>

          </div>

          {/* URL SCANNER */}
          <section className="scanner-panel" id="scanner">

            <div className="section-heading">

              <div className="scanner-heading-icon">
                <ScanSearch size={21} />
              </div>

              <div>
                <h2>Intelligent URL Scanner</h2>
                <p>
                  Analyze a URL using your machine learning detection model.
                </p>
              </div>

              <span className="model-tag">
                <Zap size={13} />
                ML POWERED
              </span>

            </div>

            <form onSubmit={scanURL}>

              <label htmlFor="url-input">
                ENTER URL TO ANALYZE
              </label>

              <div className="url-input-wrap">

                <Globe size={20} />

                <input
                  id="url-input"
                  type="text"
                  placeholder="https://example.com"
                  value={url}
                  onChange={(e) => setUrl(e.target.value)}
                  maxLength={2048}
                />

                <button
                  type="submit"
                  disabled={loading || !url.trim()}
                >
                  {loading ? (
                    <>
                      <LoaderCircle className="spin" size={17} />
                      Scanning...
                    </>
                  ) : (
                    <>
                      <ScanSearch size={17} />
                      Scan URL
                    </>
                  )}
                </button>

              </div>

              <div className="input-hint">
                <LockKeyhole size={13} />
                URL features are extracted locally. The scanner does not visit the website.
              </div>

            </form>

            {/* SCAN ERROR */}
            {error && (
              <div className="result-box error-box">
                <ShieldAlert size={22} />

                <div>
                  <strong>Scan failed</strong>
                  <p>{error}</p>
                </div>
              </div>
            )}

            {/* PREDICTION RESULT */}
            {result && (
              <div
                className={`result-box ${
                  result.prediction === "Phishing"
                    ? "danger-result"
                    : "safe-result"
                }`}
              >

                {result.prediction === "Phishing" ? (
                  <ShieldAlert size={26} />
                ) : (
                  <CheckCircle2 size={26} />
                )}

                <div className="result-content">

                  <strong>
                    {result.prediction === "Phishing"
                      ? "Potential phishing URL detected"
                      : "Classified as legitimate"}
                  </strong>

                  <p>{result.message}</p>

                  <small>{result.url}</small>

                </div>

                <span className="result-label">
                  {result.prediction.toUpperCase()}
                </span>

              </div>
            )}

            {/* SHAP EXPLANATION ERROR */}
            {explanationError && (
              <div className="result-box error-box">
                <ShieldAlert size={22} />

                <div>
                  <strong>SHAP explanation unavailable</strong>
                  <p>{explanationError}</p>
                </div>
              </div>
            )}

            {/* SHAP EXPLANATION PANEL */}
            {explanation && (
              <div className="shap-panel">

                <div className="shap-heading">

                  <div className="shap-title-icon">
                    <BrainCircuit size={23} />
                  </div>

                  <div>
                    <h3>AI Decision Explanation</h3>
                    <p>
                      Understand what influenced the model's prediction.
                    </p>
                  </div>

                  <span className="model-tag">
                    <Zap size={13} />
                    SHAP ANALYSIS
                  </span>

                </div>

                {/* CONFIDENCE */}
                <div className="confidence-card">

                  <div>
                    <span>Model prediction confidence</span>
                    <p>{explanation.prediction}</p>
                  </div>

                  <strong>
                    {explanation.confidence}%
                  </strong>

                </div>

                {/* FEATURE CONTRIBUTIONS */}
                <div className="shap-feature-heading">
                  <h4>Top 5 influential features</h4>
                  <span>SHAP VALUES</span>
                </div>

                {explanation.top_features.map((item, index) => {

                  const isPhishing =
                    item.direction === "Phishing";

                  return (
                    <div
                      className="shap-feature"
                      key={`${item.feature}-${index}`}
                    >

                      <div className="shap-feature-info">

                        <div className="shap-feature-name">
                          <span className="feature-number">
                            {index + 1}
                          </span>

                          <strong>{item.feature}</strong>
                        </div>

                        <span
                          className={
                            isPhishing
                              ? "impact-danger"
                              : "impact-safe"
                          }
                        >
                          {isPhishing ? (
                            <TrendingUp size={14} />
                          ) : (
                            <TrendingDown size={14} />
                          )}

                          {item.direction}
                        </span>

                      </div>

                      <div className="shap-feature-value">
                        SHAP impact: {item.impact}
                      </div>

                    </div>
                  );
                })}

                {/* SHAP FEATURE IMPACT CHART */}
                <div className="shap-chart">
                  <div className="shap-chart-heading">
                    <div>
                      <h4><BarChart3 size={17} /> Feature impact visualization</h4>
                      <p>Relative magnitude and direction of each feature's contribution</p>
                    </div>
                    <span>LOCAL EXPLANATION</span>
                  </div>

                  {(() => {
                    const maxImpact = Math.max(
                      ...explanation.top_features.map((item) => Math.abs(Number(item.impact))),
                      0.000001
                    );

                    return explanation.top_features.map((item, index) => {
                      const isPhishing = item.direction === "Phishing";
                      const barWidth = (Math.abs(Number(item.impact)) / maxImpact) * 100;

                      return (
                        <div className="impact-chart-row" key={`chart-${item.feature}-${index}`}>
                          <div className="impact-chart-label">
                            <span>{item.feature}</span>
                            <strong>{Number(item.impact).toFixed(4)}</strong>
                          </div>

                          <div className="impact-chart-track">
                            <div
                              className={`impact-chart-bar ${isPhishing ? "bar-phishing" : "bar-legitimate"}`}
                              style={{ width: `${barWidth}%` }}
                              title={`${item.direction}: ${item.impact}`}
                            />
                          </div>

                          <div className={`impact-chart-direction ${isPhishing ? "impact-danger" : "impact-safe"}`}>
                            {item.direction}
                          </div>
                        </div>
                      );
                    });
                  })()}
                  <p className="impact-chart-caption">
                    Bars compare absolute SHAP impact within this scan. Direction indicates which class the model output is pushed toward.
                  </p>
                </div>

                <div className="shap-legend">

                  <span className="legend-danger">
                    <i /> Pushes towards Phishing
                  </span>

                  <span className="legend-safe">
                    <i /> Pushes towards Legitimate
                  </span>

                </div>

                <div className="shap-note">
                  SHAP explains how features influence the model's output.
                  It does not prove that a website is malicious or safe.
                </div>

              </div>
            )}

          </section>

          {/* LOWER DASHBOARD */}
          <div className="lower-grid" id="activity">

            {/* RECENT ACTIVITY */}
            <section className="activity-panel">

              <div className="panel-title">
                <div>
                  <h3>Scan history</h3>
                  <p>{scanHistory.length} scans in this browser session</p>
                </div>
                <div className="history-actions">
                  {scanHistory.length > 0 && (
                    <button
                      type="button"
                      className="clear-history-button"
                      onClick={() => setScanHistory([])}
                    >
                      Clear history
                    </button>
                  )}
                  <History size={19} />
                </div>
              </div>

              {scanHistory.length > 0 ? (
                <div className="history-list">
                  {scanHistory.map((scan) => (
                    <div className="activity-row" key={scan.id}>
                      <div className={`activity-icon ${scan.prediction === "Phishing" ? "red" : "green"}`}>
                        {scan.prediction === "Phishing" ? <ShieldAlert /> : <CheckCircle2 />}
                      </div>
                      <div className="activity-details">
                        <strong title={scan.url}>{scan.url}</strong>
                        <small>{scan.scannedAt} · URL scan</small>
                      </div>
                      <span className={`activity-status ${scan.prediction === "Phishing" ? "status-danger" : "status-safe"}`}>
                        {scan.prediction}
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="empty-state">
                  <ScanSearch size={27} />
                  <p>No scans in this session yet.</p>
                  <small>Your successful scan history will appear here.</small>
                </div>
              )}

            </section>

                        {/* DETECTION ENGINE */}
            <section className="engine-panel" id="status">

              <div className="panel-title">

                <div>
                  <h3>Detection engine</h3>
                  <p>Backend service overview</p>
                </div>

                <Activity size={19} />

              </div>

              <div className="engine-row">
                <span>ML prediction API</span>
                <strong><i /> Connected</strong>
              </div>

              <div className="engine-row">
                <span>Model type</span>
                <strong>XGBoost</strong>
              </div>

              <div className="engine-row">
                <span>Model registry</span>
                <strong>MLflow</strong>
              </div>

              <div className="engine-row">
                <span>Analysis mode</span>
                <strong>URL-only</strong>
              </div>

              <div className="engine-row">
                <span>Explainability</span>
                <strong>SHAP</strong>
              </div>

            </section>

          </div>  

          {/* FOOTER */}
          <footer>

            <span>
              PhishGuard AI · URL Threat Intelligence
            </span>

            <span>
              Powered by Machine Learning
              <ArrowUpRight size={13} />
            </span>

          </footer>

        </section>
      </main>
    </div>
  );
}

export default App;
