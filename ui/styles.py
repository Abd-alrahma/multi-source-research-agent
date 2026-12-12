"""Custom CSS design system and inline SVG branding for ResearchFlow AI."""

from __future__ import annotations

RESEARCHFLOW_SVG_LOGO = """
<svg width="28" height="28" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect width="32" height="32" rx="8" fill="url(#rf_grad)"/>
  <circle cx="9" cy="16" r="2.6" fill="#F1F5F9"/>
  <circle cx="23" cy="9.5" r="2.4" fill="#22D3EE"/>
  <circle cx="23" cy="16" r="2.4" fill="#F1F5F9"/>
  <circle cx="23" cy="22.5" r="2.4" fill="#22C55E"/>
  <path d="M11.5 15L20.6 10.3M11.6 16H20.6M11.5 17L20.6 21.7" stroke="#F1F5F9" stroke-width="1.6" stroke-linecap="round"/>
  <defs>
    <linearGradient id="rf_grad" x1="0" y1="0" x2="32" y2="32" gradientUnits="userSpaceOnUse">
      <stop stop-color="#6366F1"/>
      <stop offset="1" stop-color="#0EA5E9"/>
    </linearGradient>
  </defs>
</svg>
"""


CUSTOM_CSS = """
<style>
:root {
  --rf-bg: #0B1120;
  --rf-surface: #111827;
  --rf-card: #172033;
  --rf-accent: #6366F1;
  --rf-cyan: #22D3EE;
  --rf-success: #22C55E;
  --rf-warning: #F59E0B;
  --rf-error: #EF4444;
  --rf-text: #F1F5F9;
  --rf-muted: #94A3B8;
  --rf-border: rgba(148, 163, 184, 0.16);
}

.stApp {
  background: radial-gradient(circle at top right, rgba(99, 102, 241, 0.10), transparent 40%),
              radial-gradient(circle at top left, rgba(34, 211, 238, 0.06), transparent 35%),
              var(--rf-bg);
  color: var(--rf-text);
}

section[data-testid="stSidebar"] {
  background-color: var(--rf-surface);
  border-right: 1px solid var(--rf-border);
}

.rf-brand {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 6px 0 12px 0;
  border-bottom: 1px solid var(--rf-border);
  margin-bottom: 12px;
}

.rf-brand-title {
  font-size: 1.15rem;
  font-weight: 700;
  letter-spacing: -0.01em;
  color: var(--rf-text);
  margin: 0;
}

.rf-brand-sub {
  font-size: 0.75rem;
  color: var(--rf-muted);
  margin: 0;
}

.rf-hero {
  background: linear-gradient(135deg, rgba(99, 102, 241, 0.14), rgba(34, 211, 238, 0.08));
  border: 1px solid var(--rf-border);
  border-radius: 14px;
  padding: 20px 24px;
  margin-bottom: 16px;
}

.rf-hero h1 {
  font-size: 1.5rem;
  font-weight: 700;
  margin: 0 0 6px 0;
  color: var(--rf-text);
}

.rf-hero p {
  font-size: 0.92rem;
  color: var(--rf-muted);
  margin: 0;
}

.rf-card {
  background-color: var(--rf-card);
  border: 1px solid var(--rf-border);
  border-radius: 12px;
  padding: 14px 16px;
  margin-bottom: 10px;
  transition: border-color 0.2s ease, transform 0.2s ease;
}

.rf-card:hover {
  border-color: rgba(99, 102, 241, 0.45);
}

.rf-card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 8px;
}

.rf-card-title {
  font-weight: 600;
  font-size: 0.95rem;
  color: var(--rf-text);
}

.rf-badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 600;
}

.rf-badge-idle { background: rgba(148, 163, 184, 0.16); color: #94A3B8; }
.rf-badge-running { background: rgba(34, 211, 238, 0.18); color: #22D3EE; }
.rf-badge-completed { background: rgba(34, 197, 94, 0.18); color: #22C55E; }
.rf-badge-empty { background: rgba(245, 158, 11, 0.18); color: #F59E0B; }
.rf-badge-failed { background: rgba(239, 68, 68, 0.18); color: #EF4444; }
.rf-badge-skipped { background: rgba(148, 163, 184, 0.12); color: #64748B; }

.rf-meta-row {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  font-size: 0.8rem;
  color: var(--rf-muted);
}

.rf-error-box {
  margin-top: 8px;
  padding: 6px 10px;
  border-radius: 8px;
  background: rgba(239, 68, 68, 0.12);
  border: 1px solid rgba(239, 68, 68, 0.3);
  color: #FCA5A5;
  font-size: 0.78rem;
}

.rf-graph-flow {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 12px;
  background: var(--rf-surface);
  border: 1px solid var(--rf-border);
  border-radius: 12px;
}

.rf-node-pill {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 7px 12px;
  border-radius: 8px;
  background: var(--rf-card);
  border: 1px solid var(--rf-border);
  font-size: 0.83rem;
}

.rf-node-parallel {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
}

.rf-bar-track {
  width: 100%;
  height: 10px;
  border-radius: 999px;
  background: rgba(148, 163, 184, 0.14);
  overflow: hidden;
  position: relative;
}

.rf-bar-fill {
  height: 100%;
  border-radius: 999px;
  transition: width 0.25s ease;
}

.rf-logs-terminal {
  background: #070B14;
  border: 1px solid var(--rf-border);
  border-radius: 12px;
  padding: 12px 14px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
  font-size: 0.78rem;
  line-height: 1.5;
  max-height: 460px;
  overflow-y: auto;
}

.rf-log-line {
  padding: 3px 0;
  border-bottom: 1px solid rgba(148, 163, 184, 0.08);
  word-break: break-word;
}

/* Support Arabic and English mixed text cleanly */
.stChatMessage p, .stChatMessage li, .rf-bidi {
  unicode-bidi: plaintext;
}

@media (max-width: 900px) {
  .rf-node-parallel {
    grid-template-columns: 1fr;
  }
}
</style>
"""
