/**
 * V2X SENTINEL AI - Frontend API Service
 * Connects React UI to the FastAPI backend microservices.
 */

const CONFIGURED_BASE_URL = (import.meta.env?.VITE_API_BASE_URL || '').replace(/\/$/, '');
let resolvedBaseUrl = CONFIGURED_BASE_URL;

function getFallbackBackendUrl() {
  if (typeof window === 'undefined') return 'http://127.0.0.1:8000';
  const host = window.location.hostname || '127.0.0.1';
  return `http://${host}:8000`;
}

/**
 * Helper for fetch with timeout, automatic non-proxy fallback, and JSON error handling
 */
async function fetchWithTimeout(endpoint, options = {}, timeoutMs = 8000) {
  const attemptFetch = async (baseUrl) => {
    const controller = new AbortController();
    const id = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(`${baseUrl}${endpoint}`, {
        ...options,
        signal: controller.signal,
        headers: {
          'Content-Type': 'application/json',
          ...(options.headers || {})
        }
      });
      clearTimeout(id);
      return response;
    } catch (err) {
      clearTimeout(id);
      throw err;
    }
  };

  let response;
  try {
    response = await attemptFetch(resolvedBaseUrl);
    // If served via static server without Vite /api proxy, fall back cleanly to :8000
    if (response.status === 404 && resolvedBaseUrl === '' && endpoint.startsWith('/api/')) {
      const fallbackUrl = getFallbackBackendUrl();
      const fallbackRes = await attemptFetch(fallbackUrl);
      if (fallbackRes.ok) {
        resolvedBaseUrl = fallbackUrl;
        response = fallbackRes;
      }
    }
  } catch (err) {
    if (resolvedBaseUrl === '' && endpoint.startsWith('/api/') && err?.name !== 'AbortError') {
      const fallbackUrl = getFallbackBackendUrl();
      response = await attemptFetch(fallbackUrl);
      if (response.ok) {
        resolvedBaseUrl = fallbackUrl;
      }
    } else {
      throw err;
    }
  }

  if (!response.ok) {
    const errBody = await response.json().catch(() => ({}));
    throw new Error(errBody.detail || `HTTP Error ${response.status}: ${response.statusText}`);
  }

  return await response.json();
}

export const apiService = {
  // Check backend health
  async getHealth() {
    return await fetchWithTimeout('/api/health');
  },

  // Machine Learning Model Status
  async getModelStatus(modelType = null) {
    const q = modelType ? `?model_type=${encodeURIComponent(modelType)}` : '';
    return await fetchWithTimeout(`/api/model/status${q}`);
  },

  // Machine Learning Actual Evaluation Metrics
  async getModelMetrics(modelType = null) {
    const q = modelType ? `?model_type=${encodeURIComponent(modelType)}` : '';
    return await fetchWithTimeout(`/api/model/metrics${q}`);
  },

  // Switch Live Deployed Production Model
  async selectProductionModel(modelType) {
    return await fetchWithTimeout('/api/model/select', {
      method: 'POST',
      body: JSON.stringify({ model_type: modelType })
    });
  },

  // Real Backend Model Training Pipeline
  async startModelTraining(config) {
    return await fetchWithTimeout('/api/model/train', {
      method: 'POST',
      body: JSON.stringify(config)
    }, 15000);
  },

  async getTrainingStatus() {
    return await fetchWithTimeout('/api/model/train/status');
  },

  async resetTrainingBanner() {
    return await fetchWithTimeout('/api/model/train/reset', {
      method: 'POST'
    });
  },

  // Single BSM Prediction
  async predictBSM(bsmPacket, modelType = null) {
    const q = modelType ? `?model_type=${encodeURIComponent(modelType)}` : '';
    return await fetchWithTimeout(`/api/model/predict${q}`, {
      method: 'POST',
      body: JSON.stringify(bsmPacket)
    });
  },

  // Batch BSM Prediction
  async predictBatchBSM(packets, modelType = null) {
    const q = modelType ? `?model_type=${encodeURIComponent(modelType)}` : '';
    return await fetchWithTimeout(`/api/model/predict/batch${q}`, {
      method: 'POST',
      body: JSON.stringify({ packets, model_type: modelType })
    });
  },

  // Dataset Endpoints
  async getDatasetList() {
    return await fetchWithTimeout('/api/dataset/list');
  },

  async getDatasetClasses(datasetPath = null) {
    const q = datasetPath ? `?path=${encodeURIComponent(datasetPath)}` : '';
    return await fetchWithTimeout(`/api/dataset/classes${q}`);
  },

  async inspectDataset(datasetPath = null, previewCount = 25) {
    const query = new URLSearchParams();
    if (datasetPath) query.append('path', datasetPath);
    if (previewCount) query.append('preview_count', previewCount);
    return await fetchWithTimeout(`/api/dataset/inspect?${query.toString()}`, {}, 45000);
  },

  // Streaming raw CSV upload & inspection (no multipart dependency needed)
  async uploadDatasetFile(file) {
    const controller = new AbortController();
    const id = setTimeout(() => controller.abort(), 60000);
    try {
      const response = await fetch(`${API_BASE_URL}/api/dataset/upload`, {
        method: 'POST',
        signal: controller.signal,
        headers: {
          'Content-Type': 'text/csv',
          'X-Filename': file?.name || 'uploaded_trace.csv'
        },
        body: file
      });
      clearTimeout(id);
      if (!response.ok) {
        const errBody = await response.json().catch(() => ({}));
        throw new Error(errBody.detail || `HTTP Error ${response.status}: ${response.statusText}`);
      }
      return await response.json();
    } catch (err) {
      clearTimeout(id);
      throw err;
    }
  }
};

export default apiService;
