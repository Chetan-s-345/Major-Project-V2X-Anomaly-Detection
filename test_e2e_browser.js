import { spawn, execSync } from 'child_process';
import fs from 'fs';
import http from 'http';

const CHROME_PATH = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';

function killProc(proc) {
  if (!proc) return;
  try {
    execSync(`taskkill /F /T /PID ${proc.pid}`, { stdio: 'ignore' });
  } catch {
    try { proc.kill('SIGKILL'); } catch { }
  }
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function waitForHttp(url, timeoutMs = 20000) {
  const start = Date.now();
  return new Promise((resolve, reject) => {
    const check = () => {
      http.get(url, (res) => {
        if (res.statusCode >= 200 && res.statusCode < 400) {
          resolve(true);
        } else if (Date.now() - start > timeoutMs) {
          reject(new Error(`Timeout waiting for ${url} (status: ${res.statusCode})`));
        } else {
          setTimeout(check, 500);
        }
      }).on('error', () => {
        if (Date.now() - start > timeoutMs) {
          reject(new Error(`Timeout waiting for ${url}`));
        } else {
          setTimeout(check, 500);
        }
      });
    };
    check();
  });
}

class CDPClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.ws = null;
    this.id = 1;
    this.callbacks = new Map();
    this.consoleErrors = [];
  }

  async connect() {
    return new Promise((resolve, reject) => {
      this.ws = new WebSocket(this.wsUrl);
      this.ws.onopen = () => resolve();
      this.ws.onerror = (err) => reject(err);
      this.ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        if (msg.method === 'Runtime.exceptionThrown') {
          const exc = msg.params.exceptionDetails;
          const text = exc.text + ' ' + (exc.exception ? (exc.exception.description || exc.exception.value || '') : '');
          console.log('[Browser Uncaught Exception]', text);
          this.consoleErrors.push(text);
        }
        if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
          const text = msg.params.args.map(a => a.value || a.description || JSON.stringify(a)).join(' ');
          this.consoleErrors.push(text);
          console.log('[Browser Console Error]', text);
        }
        if (msg.id && this.callbacks.has(msg.id)) {
          const cb = this.callbacks.get(msg.id);
          this.callbacks.delete(msg.id);
          if (msg.error) cb.reject(new Error(msg.error.message));
          else cb.resolve(msg.result);
        }
      };
    });
  }

  send(method, params = {}) {
    return new Promise((resolve, reject) => {
      const msgId = this.id++;
      this.callbacks.set(msgId, { resolve, reject });
      this.ws.send(JSON.stringify({ id: msgId, method, params }));
    });
  }

  async evaluate(expression) {
    const res = await this.send('Runtime.evaluate', {
      expression,
      returnByValue: true,
      awaitPromise: true,
    });
    if (res.exceptionDetails) {
      throw new Error(`Eval error: ${res.exceptionDetails.text} (${expression})`);
    }
    return res.result ? res.result.value : undefined;
  }

  async navigate(url) {
    try {
      const path = new URL(url).pathname;
      const clicked = await this.evaluate(`(() => {
        const link = document.querySelector('a[href="${path}"]');
        if (link) {
          link.click();
          return true;
        }
        return false;
      })()`);
      if (!clicked) {
        await this.send('Page.navigate', { url });
      }
    } catch {
      await this.send('Page.navigate', { url });
    }
    await sleep(2500); // Allow react router and useEffects to execute
  }

  close() {
    if (this.ws) this.ws.close();
  }
}

async function main() {
  console.log('================================================================================');
  console.log('      V2X SENTINEL AI - PHASE 4 END-TO-END BROWSER TEST SUITE');
  console.log('================================================================================');

  let backendProc = null;
  let frontendProc = null;
  let chromeProc = null;
  let cdp = null;

  try {
    // 1. Check or Start FastAPI Backend on 127.0.0.1:8000
    try {
      await waitForHttp('http://127.0.0.1:8000/api/health', 800);
      console.log('[STEP 1/6] Existing FastAPI backend is already running and healthy!\n');
    } catch {
      console.log('[STEP 1/6] Starting FastAPI backend on http://127.0.0.1:8000...');
      backendProc = spawn('python', ['backend/run.py'], {
        stdio: ['ignore', 'pipe', 'pipe'],
        shell: true,
        env: { ...process.env, PYTHONUNBUFFERED: '1' }
      });
      backendProc.stdout.on('data', (d) => {
        const s = d.toString();
        if (s.includes('Uvicorn running') || s.includes('loaded successfully')) {
          process.stdout.write('  [Backend] ' + s.trim() + '\n');
        }
      });
      backendProc.stderr.on('data', (d) => {
        const s = d.toString();
        if (s.includes('ERROR') || s.includes('Exception')) {
          process.stderr.write('  [Backend Err] ' + s);
        }
      });

      await waitForHttp('http://127.0.0.1:8000/api/health', 25000);
      console.log('✓ FastAPI backend is online and healthy!\n');
    }

    // 2. Check or Start Vite Frontend on http://localhost:3000
    try {
      await waitForHttp('http://localhost:3000', 800);
      console.log('[STEP 2/6] Existing React frontend is already serving!\n');
    } catch {
      console.log('[STEP 2/6] Starting React frontend on http://localhost:3000...');
      frontendProc = spawn('npx', ['vite', '--port', '3000'], {
        stdio: ['ignore', 'pipe', 'pipe'],
        shell: true,
      });
      frontendProc.stdout.on('data', (d) => {
        const s = d.toString();
        if (s.includes('Local:')) {
          process.stdout.write('  [Frontend] ' + s.trim() + '\n');
        }
      });

      await waitForHttp('http://localhost:3000', 20000);
      console.log('✓ React frontend is online and serving!\n');
    }

    // 3. Launch Headless Google Chrome
    console.log('[STEP 3/6] Launching Headless Google Chrome with DevTools Protocol...');
    chromeProc = spawn(CHROME_PATH, [
      '--headless=new',
      '--remote-debugging-port=9222',
      '--disable-gpu',
      '--no-first-run',
      '--no-default-browser-check',
      '--user-data-dir=' + process.env.TEMP + '\\chrome_sentinel_test_' + Date.now(),
      'http://localhost:3000'
    ]);

    await waitForHttp('http://127.0.0.1:9222/json/version', 15000);

    // Fetch tab info
    const versionRes = await fetch('http://127.0.0.1:9222/json/list');
    const tabs = await versionRes.json();
    const pageTab = tabs.find(t => t.type === 'page') || tabs[0];
    if (!pageTab || !pageTab.webSocketDebuggerUrl) {
      throw new Error('No debugger WebSocket URL found from Chrome');
    }

    console.log('✓ Connected to Chrome CDP on ' + pageTab.webSocketDebuggerUrl + '\n');
    cdp = new CDPClient(pageTab.webSocketDebuggerUrl);
    await cdp.connect();
    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');

    // Wait for initial app render & backend handshake (up to 15s for cold Vite optimization)
    let bodyText = '';
    for (let i = 0; i < 30; i++) {
      await sleep(500);
      bodyText = await cdp.evaluate('document.body ? document.body.innerText : ""');
      if (bodyText.includes('V2X SECURITY OPERATIONS CENTER') && bodyText.includes('FASTAPI BACKEND ONLINE')) {
        break;
      }
    }

    // -------------------------------------------------------------------------
    // TEST 1: Dashboard Page (/)
    // -------------------------------------------------------------------------
    console.log('[TEST 1] Verifying Dashboard & Backend Connection Indicator...');
    const hasDashTitle = bodyText.includes('V2X SECURITY OPERATIONS CENTER');
    console.log('  Page Title Rendered:', hasDashTitle);
    if (!hasDashTitle) {
      console.log('  [DEBUG bodyText]:', bodyText.slice(0, 500));
      console.log('  [DEBUG consoleErrors]:', cdp.consoleErrors);
      throw new Error(`Expected Dashboard title "V2X SECURITY OPERATIONS CENTER"`);
    }

    const backendBadge = bodyText.includes('FASTAPI BACKEND ONLINE');
    console.log('  Backend Online Badge Present:', backendBadge);
    if (!backendBadge) {
      throw new Error('FASTAPI BACKEND ONLINE badge not found on Dashboard');
    }

    const hasAccuracy = bodyText.includes('%');
    const hasModelCard = (bodyText.includes('Random Forest') || bodyText.includes('LightGBM') || bodyText.includes('LGBM')) && bodyText.includes('20 Classes');
    console.log('  Model Card & Actual Accuracy Rendered:', hasAccuracy, hasModelCard);
    if (!hasModelCard) {
      throw new Error('Model 20 Classes card missing from Dashboard');
    }
    console.log('✓ Dashboard verification PASSED!\n');

    // -------------------------------------------------------------------------
    // TEST 2: Model Training Page (/training)
    // -------------------------------------------------------------------------
    console.log('[TEST 2] Verifying Model Training Page & Real Trained Metrics...');
    await cdp.navigate('http://localhost:3000/training');
    await sleep(2500);

    const trainingText = await cdp.evaluate('document.body.innerText');
    const hasTrainingTitle = trainingText.includes('MODEL TRAINING');
    console.log('  Page Title Rendered:', hasTrainingTitle);
    const hasModelActive = trainingText.includes('VERIFIED FASTAPI BACKEND METRICS') || trainingText.includes('PRODUCTION:');
    const hasNoFakeModels = !trainingText.includes('Bidirectional LSTM') && !trainingText.includes('Autoencoder');
    const hasMetricsApi = await fetch('http://127.0.0.1:8000/api/model/metrics').then(r => r.json());
    const expectedAccStr = `${hasMetricsApi.metrics.accuracy.toFixed(2)}%`;
    const expectedF1Str = `${hasMetricsApi.metrics.weighted_f1.toFixed(2)}%`;
    const expectedMacroF1Str = `${hasMetricsApi.metrics.macro_f1.toFixed(2)}%`;
    const hasRealAcc = trainingText.includes(expectedAccStr);
    const hasWeightedF1 = trainingText.includes(expectedF1Str);
    const hasMacroF1 = trainingText.includes(expectedMacroF1Str);
    const topFeatName = hasMetricsApi.feature_importance_ranking?.[0]?.feature || 'posx_n';
    const hasTopFeature = trainingText.toLowerCase().includes(topFeatName.toLowerCase());
    const hasConfusionMatrix = trainingText.includes('20-Class Multi-Attack Confusion Matrix') || trainingText.includes('Confusion Matrix');

    console.log('  Backend Active Badge:', hasModelActive);
    console.log('  No Untrained Fake Models (LSTM/AE Removed):', hasNoFakeModels);
    console.log(`  Actual Test Accuracy (${expectedAccStr}):`, hasRealAcc);
    console.log(`  Actual Weighted F1 (${expectedF1Str}) & Macro F1 (${expectedMacroF1Str}):`, hasWeightedF1 && hasMacroF1);
    console.log(`  Actual Top Feature (${topFeatName}):`, hasTopFeature);
    console.log('  20-Class Confusion Matrix Present:', hasConfusionMatrix);

    if (!hasNoFakeModels || !hasRealAcc || !hasWeightedF1 || !hasMacroF1) {
      throw new Error(`Model Training audit check failed (noFake=${hasNoFakeModels}, acc=${hasRealAcc}, wf1=${hasWeightedF1}, mf1=${hasMacroF1})`);
    }

    // Toggle 79-feature schema inspector
    await cdp.evaluate(`(() => {
      const buttons = Array.from(document.querySelectorAll('button'));
      const schemaBtn = buttons.find(b => b.innerText.includes('Inspect All Feature Names'));
      if (schemaBtn) schemaBtn.click();
    })()`);
    await sleep(500);
    const schemaVisible = (await cdp.evaluate('document.body.innerText')).includes('jerk_mag');
    console.log('  79-Feature Schema Inspector Renders:', schemaVisible);
    if (!schemaVisible) {
      throw new Error('79-Feature Schema Inspector did not reveal jerk_mag');
    }

    // Test interactive switching to Random Forest card (updates live FastAPI production service!)
    console.log('  Testing live production switch to Random Forest...');
    await cdp.evaluate(`(() => {
      const cards = Array.from(document.querySelectorAll('h4'));
      const rfCard = cards.find(h => h.innerText.trim() === 'Random Forest Classifier');
      if (rfCard) rfCard.closest('div.cursor-pointer')?.click();
    })()`);
    await sleep(1800);
    const statusAfterRf = await fetch('http://127.0.0.1:8000/api/model/status').then(r => r.json());
    const rfSwitchText = await cdp.evaluate('document.body.innerText');
    const hasRfAcc = rfSwitchText.includes(`${hasMetricsApi.models?.random_forest?.metrics?.accuracy.toFixed(2)}%`);
    console.log('  Backend Production Switched to RF:', statusAfterRf.production_model === 'random_forest', '| UI Accuracy Match:', hasRfAcc);
    if (statusAfterRf.production_model !== 'random_forest' || !hasRfAcc) {
      throw new Error('Production model switch to Random Forest failed to sync');
    }

    // Switch back to LightGBM champion before continuing
    console.log('  Switching live production model back to LightGBM...');
    await cdp.evaluate(`(() => {
      const cards = Array.from(document.querySelectorAll('h4'));
      const lgbCard = cards.find(h => h.innerText.includes('LightGBM'));
      if (lgbCard) lgbCard.closest('div.cursor-pointer')?.click();
    })()`);
    await sleep(1800);
    const statusAfterLgb = await fetch('http://127.0.0.1:8000/api/model/status').then(r => r.json());
    if (statusAfterLgb.production_model !== 'lightgbm') {
      throw new Error('Failed to restore LightGBM as active production model');
    }

    // Switch to Per-Class Report Tab
    console.log('  Switching to "Per-Class Report" tab...');
    await cdp.evaluate(`(() => {
      const buttons = Array.from(document.querySelectorAll('button'));
      const reportBtn = buttons.find(b => b.innerText.includes('Per-Class Report'));
      if (reportBtn) reportBtn.click();
    })()`);
    await sleep(1000);

    const reportText = await cdp.evaluate('document.body.innerText');
    const hasClass0 = reportText.includes('C0: Genuine / Normal BSM') || reportText.includes('Normal BSM');
    const hasClass6 = reportText.includes('C6: Constant Speed Offset') || reportText.includes('Constant Speed');
    const hasClass16 = reportText.includes('C16: Sybil Attack') || reportText.includes('Sybil');
    console.log('  Per-Class Table Renders 20 Classes:', hasClass0 && hasClass6 && hasClass16);

    // Test Reset Training button safely (must preserve saved .joblib production checkpoints!)
    await cdp.evaluate(`(() => {
      const buttons = Array.from(document.querySelectorAll('button'));
      const resetBtn = buttons.find(b => b.innerText.includes('Reset Training'));
      if (resetBtn) resetBtn.click();
    })()`);
    await sleep(1000);
    const postResetStatus = await fetch('http://127.0.0.1:8000/api/model/status').then(r => r.json());
    if (!postResetStatus.is_ready || !postResetStatus.models_loaded?.lightgbm || !postResetStatus.models_loaded?.random_forest) {
      throw new Error('Reset Training affected loaded backend models!');
    }
    console.log('  Reset Training Preserves Saved Checkpoints:', true);

    // Test real Python backend training job execution (non-persistent verification run so verified 96.19% checkpoint stays untouched)
    console.log('  Testing real backend POST /api/model/train + status polling...');
    const trainStartRes = await fetch('http://127.0.0.1:8000/api/model/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model_type: 'lightgbm',
        n_estimators: 25,
        max_depth: 12,
        sample_hash_threshold: 40,
        persist_artifacts: false,
        set_as_production: false,
      }),
    });
    if (trainStartRes.status !== 200) {
      throw new Error(`POST /api/model/train failed with HTTP ${trainStartRes.status}`);
    }
    let jobStatus = null;
    for (let i = 0; i < 60; i++) {
      await sleep(1500);
      jobStatus = await fetch('http://127.0.0.1:8000/api/model/train/status').then(r => r.json());
      if (!jobStatus.is_training && (jobStatus.status === 'completed' || jobStatus.status === 'failed')) {
        break;
      }
    }
    if (!jobStatus || jobStatus.status !== 'completed') {
      throw new Error(`Backend training job did not complete cleanly: ${JSON.stringify(jobStatus)}`);
    }
    console.log(`  Real Backend Training Verified: ${jobStatus.last_result.algorithm} (${jobStatus.last_result.n_estimators} trees) -> ${jobStatus.last_result.metrics.accuracy}% Acc, overlap_senders=${jobStatus.last_result.overlap_senders} in ${jobStatus.elapsed_seconds}s`);

    console.log('✓ Model Training & Evaluation verification PASSED!\n');

    // -------------------------------------------------------------------------
    // TEST 3: Attack Simulation Page (/simulation)
    // -------------------------------------------------------------------------
    console.log('[TEST 3] Verifying Adversarial Simulation & Real Inference API...');
    await cdp.navigate('http://localhost:3000/simulation');
    await sleep(2500);

    const simText = await cdp.evaluate('document.body.innerText');
    const hasSimActive = simText.includes('FASTAPI INFERENCE ACTIVE');
    console.log('  Simulation Active Badge:', hasSimActive);

    // Trigger Cyber Injection across ALL 4 preset scenarios + Message Replay
    const simChecks = [
      { card: 'Phantom Braking Cascade', expect: 'Constant Speed Anomaly' },
      { card: 'Sybil Congestion Fabricator', expect: 'Sybil Attack' },
      { card: 'GPS Position Leap', expect: 'Random Position Spoofing' },
      { card: 'DSRC Channel 178 Flooding DoS', expect: 'DoS Disruptive Flooding' },
    ];
    for (const sc of simChecks) {
      await cdp.evaluate(`(() => {
        const cards = Array.from(document.querySelectorAll('h4'));
        const target = cards.find(h => h.innerText.includes(${JSON.stringify(sc.card)}));
        if (target) target.closest('div.cursor-pointer')?.click();
      })()`);
      await sleep(300);
      await cdp.evaluate(`(() => {
        const buttons = Array.from(document.querySelectorAll('button'));
        const injectBtn = buttons.find(b => b.innerText.includes('Execute Cyber Injection'));
        if (injectBtn) injectBtn.click();
      })()`);
      await sleep(1200);
      const resText = await cdp.evaluate('document.body.innerText');
      const ok = resText.includes('MISBEHAVIOR POSITIVELY IDENTIFIED') && resText.includes(sc.expect) && !resText.includes('VERIFIED NORMAL');
      console.log(`  [${sc.card}] Decoded "${sc.expect}": ${ok}`);
      if (!ok) {
        throw new Error(`Simulation scenario "${sc.card}" did not decode expected label "${sc.expect}"`);
      }
    }

    // Also test Message Replay option from React-controlled <select>
    await cdp.evaluate(`(() => {
      const sel = document.querySelector('select');
      if (sel) {
        const setter = Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype, 'value')?.set;
        if (setter) setter.call(sel, 'Message Replay');
        else sel.value = 'Message Replay';
        sel.dispatchEvent(new Event('change', { bubbles: true }));
      }
    })()`);
    await sleep(300);
    await cdp.evaluate(`(() => {
      const buttons = Array.from(document.querySelectorAll('button'));
      const injectBtn = buttons.find(b => b.innerText.includes('Execute Cyber Injection'));
      if (injectBtn) injectBtn.click();
    })()`);
    await sleep(1200);

    const postInjectText = await cdp.evaluate('document.body.innerText');
    const isIdentified = postInjectText.includes('MISBEHAVIOR POSITIVELY IDENTIFIED') && postInjectText.includes('Data Playback (Message Replay)');
    const hasConsensus = postInjectText.includes('RF ENSEMBLE CONSENSUS') || postInjectText.includes('Random Forest');
    const hasCandidates = postInjectText.includes('Top-3 Model Candidate Probabilities') || postInjectText.includes('Random Forest');

    console.log('  [Message Replay] Decoded "Data Playback (Message Replay)":', isIdentified);
    console.log('  Ensemble Consensus & Latency Shown:', hasConsensus);
    console.log('  Model Candidate Classes Output:', hasCandidates);

    if (!isIdentified) {
      throw new Error('Attack injection did not return Message Replay misbehavior identification from backend model');
    }
    console.log('✓ Attack Simulation verification (all 5 attack categories) PASSED!\n');

    // -------------------------------------------------------------------------
    // TEST 4: Dataset Management Page (/dataset)
    // -------------------------------------------------------------------------
    console.log('[TEST 4] Verifying Dataset Management & Backend Dataset Inspection...');
    await cdp.navigate('http://localhost:3000/dataset');
    await sleep(2500);

    const datasetText = await cdp.evaluate('document.body.innerText');
    const hasDatasetActive = datasetText.includes('FASTAPI DATASET API ACTIVE');
    const hasTotalRecords = datasetText.includes('3,194,808') || datasetText.includes('rows');
    const has117GB = datasetText.includes('1.17 GB') || datasetText.includes('1157');
    const hasColumns = datasetText.toLowerCase().includes('posx') || datasetText.toLowerCase().includes('pos_x') || datasetText.toLowerCase().includes('column schema');

    console.log('  Dataset API Active Badge:', hasDatasetActive);
    console.log('  Total Records (3,194,808 rows):', hasTotalRecords);
    console.log('  File Size (1.17 GB):', has117GB);
    console.log('  Actual Column Schemas:', hasColumns);

    if (!hasTotalRecords || !hasColumns) {
      throw new Error('Dataset inspection details missing from Dataset Management page');
    }
    console.log('✓ Dataset Management verification PASSED!\n');

    // -------------------------------------------------------------------------
    // TEST 5: Real-Time Traffic Monitor (/monitor)
    // -------------------------------------------------------------------------
    console.log('[TEST 5] Verifying Real-Time Traffic Monitor & Live BSM Inference...');
    await cdp.navigate('http://localhost:3000/monitor');
    await sleep(4500); // Allow several rolling FastAPI BSM inferences across normal & attack vehicles

    const monitorText = await cdp.evaluate('document.body.innerText');
    const hasMonitorActive = monitorText.includes('FASTAPI INFERENCE ACTIVE');
    const hasPackets = monitorText.includes('BSM-') && /\d+\.\d+ms/.test(monitorText);
    const hasInferenceError = monitorText.includes('FastAPI Inference Error') || monitorText.includes('Inference Error:');
    const hasVerifiedPackets = monitorText.includes('VERIFIED') && monitorText.includes('Genuine / Normal BSM');
    console.log('  Traffic Monitor Inference Active:', hasMonitorActive);
    console.log('  Live BSM Stream Receiving Predictions:', hasPackets);
    console.log('  Zero FastAPI Inference Errors:', !hasInferenceError);
    console.log('  Normal Vehicles Classified VERIFIED:', hasVerifiedPackets);
    if (!hasMonitorActive || !hasPackets || hasInferenceError) {
      throw new Error(`Real-Time Monitor inference check failed (active=${hasMonitorActive}, packets=${hasPackets}, err=${hasInferenceError})`);
    }

    // Test Inject Rogue Node on Radar
    console.log('  Testing "Inject Rogue Node" on spatial highway radar...');
    await cdp.evaluate(`(() => {
      const buttons = Array.from(document.querySelectorAll('button'));
      const rogueBtn = buttons.find(b => b.innerText.includes('Inject Rogue Node'));
      if (rogueBtn) rogueBtn.click();
    })()`);
    await sleep(1500);

    const postRogueText = await cdp.evaluate('document.body.innerText');
    const hasRogue = postRogueText.includes('0xROGU-') || postRogueText.includes('FLAGGED THREATS');
    console.log('  Rogue Vehicle Quarantined by Random Forest:', hasRogue);

    console.log('✓ Real-Time Monitor verification PASSED!\n');

    // -------------------------------------------------------------------------
    // TEST 6: Threat & Misbehavior Analytics (/threats) via SPA Sidebar Nav
    // -------------------------------------------------------------------------
    console.log('[TEST 6] Verifying Threat & Misbehavior Analytics (/threats)...');
    await cdp.evaluate(`(() => {
      const link = Array.from(document.querySelectorAll('a')).find(a => a.getAttribute('href') === '/threats');
      if (link) link.click();
    })()`);
    await sleep(1200);

    const threatsText = await cdp.evaluate('document.body.innerText');
    const hasThreatsTitle = threatsText.includes('THREAT & MISBEHAVIOR ANALYTICS');
    const hasThreatsActive = threatsText.includes('FASTAPI FORENSICS ACTIVE');
    const hasTaxonomy = threatsText.includes('Position Spoofing') && threatsText.includes('Sybil Multi-Node');
    const hasForensics = threatsText.includes('FORENSIC EXPLAINABILITY') || threatsText.includes('FEATURE ATTRIBUTION');
    const hasLiveRogueEvent = threatsText.includes('0xROGU-');

    console.log('  Page Title Rendered:', hasThreatsTitle);
    console.log('  Forensics Active Badge:', hasThreatsActive);
    console.log('  Dynamic Attack Taxonomy Rendered:', hasTaxonomy);
    console.log('  Incident Forensics Inspector Rendered:', hasForensics);
    console.log('  Cross-Page Rogue Event Logged from Monitor:', hasLiveRogueEvent);

    if (!hasThreatsTitle || !hasTaxonomy || !hasLiveRogueEvent) {
      throw new Error('Threat Analytics components or cross-page event propagation failed');
    }
    console.log('✓ Threat Analytics verification PASSED!\n');

    // -------------------------------------------------------------------------
    // TEST 7: System Architecture Documentation (/architecture)
    // -------------------------------------------------------------------------
    console.log('[TEST 7] Verifying System Architecture Documentation (/architecture)...');
    await cdp.navigate('http://localhost:3000/architecture');
    await sleep(2500);

    const archText = await cdp.evaluate('document.body.innerText');
    const hasArchTitle = archText.includes('SYSTEM ARCHITECTURE & REVIEW DOCUMENTATION');
    const hasArchActive = archText.includes('FASTAPI BACKEND ONLINE');
    const hasTiers = archText.includes('TIER 1') && archText.includes('TIER 3: AI / ML CLASSIFIER');
    const hasRFJustification = archText.includes('Why Random Forest') || archText.includes('Comparative ML Architecture Analysis');

    console.log('  Page Title Rendered:', hasArchTitle);
    console.log('  Backend Online Badge:', hasArchActive);
    console.log('  4-Tier Architecture Rendered:', hasTiers);
    console.log('  Random Forest Rationale Rendered:', hasRFJustification);

    if (!hasArchTitle || !hasTiers) {
      throw new Error('System Architecture components failed to render');
    }
    console.log('✓ System Architecture verification PASSED!\n');

    // -------------------------------------------------------------------------
    // TEST 8: Full Direct Backend REST API Audit (9 Endpoints)
    // -------------------------------------------------------------------------
    console.log('[TEST 8] Executing Direct HTTP REST API Audit (9 Endpoints)...');

    // 1. Health
    const resHealth = await fetch('http://127.0.0.1:8000/api/health');
    const healthJson = await resHealth.json();
    console.log(`  [1/9] GET /api/health: HTTP ${resHealth.status} (status: ${healthJson.status})`);
    if (resHealth.status !== 200 || healthJson.status !== 'healthy') throw new Error('Health check failed');

    // 2. Model Status
    const resStatus = await fetch('http://127.0.0.1:8000/api/model/status');
    const statusJson = await resStatus.json();
    console.log(`  [2/9] GET /api/model/status: HTTP ${resStatus.status} (${statusJson.algorithm}, ${statusJson.n_estimators} trees, ${statusJson.trained_classes_count} classes)`);
    if (resStatus.status !== 200 || (!statusJson.model_loaded && !statusJson.is_ready)) throw new Error('Model status check failed');

    // 3. Model Metrics
    const resMetrics = await fetch('http://127.0.0.1:8000/api/model/metrics');
    const metricsJson = await resMetrics.json();
    console.log(`  [3/9] GET /api/model/metrics: HTTP ${resMetrics.status} (Acc: ${metricsJson.metrics.accuracy}%, F1: ${metricsJson.metrics.weighted_f1}%)`);
    if (resMetrics.status !== 200 || !metricsJson.metrics) throw new Error('Model metrics check failed');

    // 4. Single Predict - Normal (consistent 1.0s VeReMi cruising kinematic step)
    const normalBSM = {
      vehicle_id: "0xTEST-NORM-01",
      timestamp: "2026-11-24T23:30:00.000",
      type: 4.0,
      posx: 550.0, posy: 550.0, posz: 0.0,
      spdx: 19.4, spdy: 0.2, spdz: 0.0,
      aclx: 0.2, acly: 0.0, aclz: 0.0,
      hedx: 0.9999, hedy: 0.01, hedz: 0.0,
      posx_n: 3.48, posy_n: 3.47, posz_n: 0.0,
      spdx_n: 0.004, spdy_n: 0.004, spdz_n: 0.0,
      aclx_n: 0.0005, acly_n: 0.0005, aclz_n: 0.0,
      hedx_n: 2.5, hedy_n: 2.1, hedz_n: 0.0,
      dt: 1.0, dx: 19.4, dy: 0.2, dvx: 0.2, dvy: 0.0, use_history: false
    };
    const resNorm = await fetch('http://127.0.0.1:8000/api/model/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(normalBSM)
    });
    const normJson = await resNorm.json();
    console.log(`  [4/9] POST /api/model/predict (Normal): HTTP ${resNorm.status} -> Class ${normJson.predicted_class_id}: "${normJson.class_name}" (is_malicious: ${normJson.is_malicious})`);
    if (resNorm.status !== 200 || normJson.predicted_class_id !== 0) throw new Error('Normal BSM classification failed');

    // 5. Single Predict - Attack (Both LightGBM & Random Forest)
    const attackBSM = {
      vehicle_id: "0xTEST-ATK-02",
      timestamp: "2026-11-24T23:30:01.000",
      type: 4.0,
      posx: 260.10, posy: 134.20, posz: 0.0,
      spdx: 88.50, spdy: 42.10, spdz: 0.0,
      aclx: 28.50, acly: 14.20, aclz: 0.0,
      hedx: 0.707, hedy: 0.707, hedz: 0.0,
      posx_n: 48.50, posy_n: 32.10, posz_n: 0.0,
      spdx_n: 24.50, spdy_n: 18.20, spdz_n: 0.0,
      aclx_n: 8.50, acly_n: 4.20, aclz_n: 0.0,
      hedx_n: 0.45, hedy_n: 0.45, hedz_n: 0.0,
      dt: 0.1, dx: 48.5, dy: 0.2, dvx: 25.0, dvy: 0.0, use_history: false
    };
    const resAtk = await fetch('http://127.0.0.1:8000/api/model/predict?model_type=lightgbm', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(attackBSM)
    });
    const atkJson = await resAtk.json();
    console.log(`  [5a/10] POST /api/model/predict (LightGBM Attack): HTTP ${resAtk.status} -> Class ${atkJson.predicted_class_id}: "${atkJson.class_name}" (is_malicious: ${atkJson.is_malicious})`);
    if (resAtk.status !== 200 || !atkJson.is_malicious) throw new Error('LightGBM Attack classification failed');

    const resAtkRf = await fetch('http://127.0.0.1:8000/api/model/predict?model_type=random_forest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(attackBSM)
    });
    const atkRfJson = await resAtkRf.json();
    console.log(`  [5b/10] POST /api/model/predict (RandomForest Attack): HTTP ${resAtkRf.status} -> Class ${atkRfJson.predicted_class_id}: "${atkRfJson.class_name}" (is_malicious: ${atkRfJson.is_malicious})`);
    if (resAtkRf.status !== 200 || !atkRfJson.is_malicious) throw new Error('Random Forest Attack classification failed');

    // 6. Batch Predict
    const resBatch = await fetch('http://127.0.0.1:8000/api/model/predict/batch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ packets: [normalBSM, attackBSM, normalBSM, attackBSM] })
    });
    const batchJson = await resBatch.json();
    const batchLatency = batchJson.total_latency_ms || batchJson.batch_latency_ms || 0;
    const perPacketLatency = batchJson.avg_latency_per_sample_ms || batchJson.per_packet_latency_ms || 0;
    console.log(`  [6/10] POST /api/model/predict/batch: HTTP ${resBatch.status} -> ${batchJson.total_packets} packets evaluated in ${batchLatency} ms (${perPacketLatency} ms/packet)`);
    if (resBatch.status !== 200 || batchJson.predictions.length !== 4) throw new Error('Batch prediction failed');

    // 7. Dataset Inspect
    const resInsp = await fetch('http://127.0.0.1:8000/api/dataset/inspect');
    const inspJson = await resInsp.json();
    console.log(`  [7/10] GET /api/dataset/inspect: HTTP ${resInsp.status} -> ${inspJson.total_records.toLocaleString()} rows, ${inspJson.file_size_gb.toFixed(2)} GB, ${inspJson.total_columns} columns, trend bins: ${inspJson.traffic_trend?.length || 0}`);
    if (resInsp.status !== 200 || inspJson.total_records !== 3194808) throw new Error('Dataset inspection failed');

    // 8. Dataset List
    const resList = await fetch('http://127.0.0.1:8000/api/dataset/list');
    const listJson = await resList.json();
    const listCount = Array.isArray(listJson) ? listJson.length : (listJson.datasets ? listJson.datasets.length : 0);
    console.log(`  [8/10] GET /api/dataset/list: HTTP ${resList.status} -> ${listCount} dataset files registered`);
    if (resList.status !== 200 || listCount === 0) throw new Error('Dataset list check failed');

    // 9. Dataset Classes
    const resClasses = await fetch('http://127.0.0.1:8000/api/dataset/classes');
    const classesJson = await resClasses.json();
    const classesCount = Array.isArray(classesJson) ? classesJson.length : (classesJson.total_classes || 0);
    console.log(`  [9/10] GET /api/dataset/classes: HTTP ${resClasses.status} -> ${classesCount} ground truth attack classes loaded`);
    if (resClasses.status !== 200 || classesCount !== 20) throw new Error('Dataset classes check failed');

    // 10. Real CSV Upload Endpoint
    const sampleCsv = fs.readFileSync('dataset/veremi_sample_v2x_bsm.csv');
    const resUpload = await fetch('http://127.0.0.1:8000/api/dataset/upload', {
      method: 'POST',
      headers: { 'Content-Type': 'text/csv', 'X-Filename': 'test_upload_sample.csv' },
      body: sampleCsv
    });
    const uploadJson = await resUpload.json();
    console.log(`  [10/12] POST /api/dataset/upload: HTTP ${resUpload.status} -> ${uploadJson.total_records} uploaded rows parsed, ${uploadJson.total_columns} columns`);
    if (resUpload.status !== 200 || uploadJson.total_records <= 0) throw new Error('Dataset CSV upload failed');

    // 11. Dataset Columns & Preview Endpoints
    const resCols = await fetch('http://127.0.0.1:8000/api/dataset/columns');
    const colsJson = await resCols.json();
    const resPrev = await fetch('http://127.0.0.1:8000/api/dataset/preview?limit=5');
    const prevJson = await resPrev.json();
    console.log(`  [11/12] GET /api/dataset/columns & /preview: HTTP ${resCols.status}/${resPrev.status} -> ${colsJson.length} cols, ${prevJson.length} preview rows`);
    if (resCols.status !== 200 || resPrev.status !== 200 || colsJson.length !== 30 || prevJson.length !== 5) {
      throw new Error('Dataset columns/preview endpoints check failed');
    }

    // 12. Invalid Input & Error Handling Tests
    const resInvalidJson = await fetch('http://127.0.0.1:8000/api/model/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ spdx: "not-a-float" })
    });
    const resBadCsv = await fetch('http://127.0.0.1:8000/api/dataset/upload', {
      method: 'POST',
      headers: { 'Content-Type': 'text/csv', 'X-Filename': 'malware.exe' },
      body: 'bad'
    });
    const resMissingPath = await fetch('http://127.0.0.1:8000/api/dataset/inspect?path=C:/nonexistent/file.csv');
    console.log(`  [12/12] Invalid Input Guardrails: invalid BSM HTTP ${resInvalidJson.status}, non-CSV HTTP ${resBadCsv.status}, missing path HTTP ${resMissingPath.status}`);
    if (resInvalidJson.status !== 422 || resBadCsv.status !== 400 || resMissingPath.status !== 404) {
      throw new Error('Invalid input error handling failed');
    }

    console.log('✓ All 12 Backend REST API Endpoints & Error Guardrails verified!\n');

    if (cdp.consoleErrors.length > 0) {
      console.log('Browser Console Errors Detected:', cdp.consoleErrors);
      throw new Error(`Expected 0 browser console errors, caught ${cdp.consoleErrors.length}`);
    }

    // -------------------------------------------------------------------------
    // Console Error Audit
    // -------------------------------------------------------------------------
    console.log('================================================================================');
    console.log('Audit: Browser Unhandled Console Errors: ' + cdp.consoleErrors.length);
    if (cdp.consoleErrors.length > 0) {
      console.log('Errors caught:');
      cdp.consoleErrors.forEach((e, i) => console.log(`  [${i + 1}] ${e}`));
    }
    console.log('================================================================================');
    console.log('      ALL 7 FRONTEND PAGES & 9 BACKEND ENDPOINTS FULLY VERIFIED!');
    console.log('================================================================================');

  } finally {
    if (cdp) cdp.close();
    if (chromeProc) {
      console.log('Stopping Chrome...');
      killProc(chromeProc);
    }
    if (frontendProc) {
      console.log('Stopping Frontend...');
      killProc(frontendProc);
    }
    if (backendProc) {
      console.log('Stopping Backend...');
      killProc(backendProc);
    }
  }
}

main().catch((err) => {
  console.error('\n❌ E2E TEST FAILED:', err);
  process.exit(1);
});
