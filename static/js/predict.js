let predictionHistory = [];

function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2800);
}

function setLoading(loading) {
  const btn = document.getElementById('submitBtn');
  const btnText = document.getElementById('btnText');
  btn.disabled = loading;
  if (loading) {
    btnText.innerHTML = '<span class="spinner"></span>Analyzing...';
    showLoadingState();
  } else {
    btnText.textContent = 'Analyze & Predict →';
  }
}

function showLoadingState() {
  const card = document.getElementById('resultCard');
  card.className = 'result-card';
  card.innerHTML = `
    <div class="loading-state">
      <div class="loading-dots">
        <span></span><span></span><span></span>
      </div>
      <div style="font-family:var(--font-mono);font-size:12px;color:var(--text3);">Processing prediction...</div>
    </div>
  `;
}

function buildCircle(pct, approved) {
  const r = 47;
  const circ = 2 * Math.PI * r;
  const filled = (pct / 100) * circ;
  const fillClass = approved ? 'fill-approved' : 'fill-rejected';
  return `
    <svg viewBox="0 0 110 110">
      <circle class="track" cx="55" cy="55" r="${r}" stroke-dasharray="${circ}" stroke-dashoffset="0"/>
      <circle class="${fillClass}" cx="55" cy="55" r="${r}"
        stroke-dasharray="${circ}"
        stroke-dashoffset="${circ - filled}"/>
    </svg>
  `;
}

function showResult(data) {
  const card = document.getElementById('resultCard');
  const approved = data.approved;
  const confidence = data.confidence;
  const approveP = data.approve_probability;
  const rejectP = data.reject_probability;

  card.className = 'result-card ' + (approved ? 'approved' : 'rejected');
  card.innerHTML = `
    <div class="result-content">
      <span class="result-icon">${approved ? '✅' : '❌'}</span>
      <div class="result-verdict ${approved ? 'approved' : 'rejected'}">${approved ? 'APPROVED' : 'REJECTED'}</div>
      <div class="result-label">Loan Decision</div>
      <div class="confidence-ring">
        ${buildCircle(confidence, approved)}
        <div class="confidence-text">
          <span class="confidence-num">${confidence.toFixed(1)}</span>
          <span class="confidence-pct">% CONF.</span>
        </div>
      </div>
      <div class="prob-bars">
        <div class="prob-row">
          <span class="prob-row-label">APPROVE</span>
          <div class="prob-bar-wrap">
            <div class="prob-bar approve" style="width:0%" data-target="${approveP}"></div>
          </div>
          <span class="prob-val">${approveP.toFixed(1)}%</span>
        </div>
        <div class="prob-row">
          <span class="prob-row-label">REJECT</span>
          <div class="prob-bar-wrap">
            <div class="prob-bar reject" style="width:0%" data-target="${rejectP}"></div>
          </div>
          <span class="prob-val">${rejectP.toFixed(1)}%</span>
        </div>
      </div>
    </div>
  `;

  // Animate bars
  requestAnimationFrame(() => {
    card.querySelectorAll('.prob-bar').forEach(bar => {
      const target = bar.dataset.target;
      bar.style.width = target + '%';
    });
  });

  addHistory(data);
}

function addHistory(data) {
  predictionHistory.unshift(data);
  if (predictionHistory.length > 5) predictionHistory.pop();

  const list = document.getElementById('historyList');
  if (predictionHistory.length === 0) {
    list.innerHTML = '<div style="font-size:12px;color:var(--text3);text-align:center;padding:12px 0;">No predictions yet</div>';
    return;
  }

  list.innerHTML = predictionHistory.map((p, i) => `
    <div class="history-item">
      <span class="history-badge ${p.approved ? 'a' : 'r'}">${p.approved ? 'APPROVED' : 'REJECTED'}</span>
      <span class="history-conf">${p.confidence.toFixed(1)}%</span>
    </div>
  `).join('');
}

async function runPrediction() {
  const form = document.getElementById('loanForm');

  const applicantIncome = parseFloat(document.getElementById('applicant_income').value);
  const loanAmount = parseFloat(document.getElementById('loan_amount').value);

  if (!applicantIncome || applicantIncome <= 0) {
    showToast('Please enter a valid Applicant Income.');
    return;
  }

  if (!loanAmount || loanAmount <= 0) {
    showToast('Please enter a valid Loan Amount.');
    return;
  }

  const payload = {
    gender: document.getElementById('gender').value,
    married: document.getElementById('married').value,
    dependents: document.getElementById('dependents').value,
    education: document.getElementById('education').value,
    self_employed: document.getElementById('self_employed').value,
    applicant_income: applicantIncome,
    coapplicant_income: parseFloat(document.getElementById('coapplicant_income').value) || 0,
    loan_amount: loanAmount,
    loan_term: parseFloat(document.getElementById('loan_term').value),
    credit_history: parseFloat(document.getElementById('credit_history').value),
    property_area: document.getElementById('property_area').value,
  };

  setLoading(true);

  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });

    const data = await res.json();

    if (!res.ok || data.error) {
      showToast('Error: ' + (data.error || 'Unknown error'));
      const card = document.getElementById('resultCard');
      card.className = 'result-card';
      card.innerHTML = `
        <div class="result-empty">
          <div class="result-empty-icon" style="color:var(--danger);">!</div>
          <div class="result-empty-title" style="color:var(--danger);">Prediction Failed</div>
          <div class="result-empty-sub">${data.error || 'Server error. Please try again.'}</div>
        </div>
      `;
    } else {
      showResult(data);
    }
  } catch (err) {
    showToast('Connection error. Is Flask running?');
    const card = document.getElementById('resultCard');
    card.className = 'result-card';
    card.innerHTML = `
      <div class="result-empty">
        <div class="result-empty-icon" style="color:var(--danger);">!</div>
        <div class="result-empty-title" style="color:var(--danger);">Connection Failed</div>
        <div class="result-empty-sub">Cannot reach the backend. Ensure Flask is running on port 5000.</div>
      </div>
    `;
  } finally {
    setLoading(false);
  }
}
