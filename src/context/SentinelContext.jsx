import React, { createContext, useContext, useState, useEffect, useRef } from 'react';
import {
  SYSTEM_METRICS,
  RECENT_DETECTION_EVENTS,
  ML_MODELS,
  ATTACK_CATEGORIES,
  FEATURE_IMPORTANCE,
  CONFUSION_MATRIX_DATA,
  CLASSIFICATION_REPORT
} from '../data/mockV2XData';
import { BENCHMARK_DATASETS, SAMPLE_CSV_ROWS } from '../data/datasetSamples';
import apiService from '../services/api';

export const TRAINING_STAGES = [
  {
    id: 1,
    name: 'Ingesting & Sampling VeReMi Dataset',
    shortName: 'Data Ingestion',
    description: 'Chunk-reading CSV records via Knuth multiplicative hash on sender ID to preserve intact vehicle trajectories.',
  },
  {
    id: 2,
    name: 'Engineering 79 Strictly Causal Physical Features',
    shortName: 'Causal Features',
    description: 'Computing past-only kinematic deltas, yaw rates, jerk, Sybil grid proxies, and trailing replay windows.',
  },
  {
    id: 3,
    name: 'Unseen-Sender GroupShuffleSplit (0 Overlap)',
    shortName: 'Group Split',
    description: 'Separating development and untouched holdout senders with zero vehicle overlap + train-only StandardScaler.',
  },
  {
    id: 4,
    name: 'Fitting Classifier & Decision Boundaries',
    shortName: 'Model Fit',
    description: 'Training LightGBM Gradient Boosted Forest or balanced Random Forest across all 20 VeReMi classes.',
  },
  {
    id: 5,
    name: 'Evaluating 20-Class Confusion & Unseen Holdout',
    shortName: 'Evaluation',
    description: 'Computing test accuracy, Weighted/Macro F1, 20x20 confusion matrix, Binary ROC-AUC, and feature importances.',
  },
  {
    id: 6,
    name: 'Saving Artifacts & Hot-Reloading Service',
    shortName: 'Deploy Sync',
    description: 'Atomically persisting .joblib checkpoints & evaluation_results.json and reloading FastAPI inference service.',
  },
];

const SentinelContext = createContext();

export const SentinelProvider = ({ children }) => {
  // Navigation & System Status
  const [metrics, setMetrics] = useState(SYSTEM_METRICS);
  const [isLiveStreaming, setIsLiveStreaming] = useState(true);
  const [streamSpeed, setStreamSpeed] = useState(1); // 1x, 2x, 5x

  // Backend Integration State (Phase 3 & 4)
  const [backendConnected, setBackendConnected] = useState(false);
  const [modelStatus, setModelStatus] = useState(null);
  const [modelMetrics, setModelMetrics] = useState(null);
  const [isModelMetricsLoading, setIsModelMetricsLoading] = useState(true);

  // Real Dataset Backend Integration
  const [datasetList, setDatasetList] = useState([]);
  const [datasetInspection, setDatasetInspection] = useState(null);
  const [isDatasetLoading, setIsDatasetLoading] = useState(false);

  // Datasets State (Page 2) - Defaults to VeReMi Extension
  const [selectedDataset, setSelectedDataset] = useState(BENCHMARK_DATASETS[0]);
  const [datasetRows, setDatasetRows] = useState(SAMPLE_CSV_ROWS);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadSuccessMessage, setUploadSuccessMessage] = useState(null);

  // Model Training State (Page 3) - Supports both LightGBM & Random Forest
  const [selectedModelId, setSelectedModelId] = useState('lightgbm');
  const [productionModelId, setProductionModelId] = useState('lightgbm');
  const [isTraining, setIsTraining] = useState(false);
  const [trainingProgress, setTrainingProgress] = useState(0);
  const [currentEpoch, setCurrentEpoch] = useState(0);
  const [currentTrees, setCurrentTrees] = useState(0);
  const [trainingCompleted, setTrainingCompleted] = useState(false);
  const [trainingStageIndex, setTrainingStageIndex] = useState(0);
  const [trainingJobStatus, setTrainingJobStatus] = useState(null);
  const trainingIntervalRef = useRef(null);
  const [hyperparameters, setHyperparameters] = useState({
    nEstimators: 400,
    maxDepth: 18,
    learningRate: 0.07,
    numLeaves: 127,
    testSplit: 0.2,
    randomSeed: 42,
    minSamplesSplit: 3,
    criterion: 'gini',
    maxFeatures: 'sqrt',
    bootstrap: true,
    threshold: 0.5,
  });

  // Recent Detection Events (Page 1 & 5)
  const [threatEvents, setThreatEvents] = useState(RECENT_DETECTION_EVENTS);
  const [activeFilterSeverity, setActiveFilterSeverity] = useState('ALL');
  const [selectedEventForModal, setSelectedEventForModal] = useState(null);

  // Attack Injection / Simulation (Page 6)
  const [injectionResult, setInjectionResult] = useState(null);

  // Toast Notifications
  const [toasts, setToasts] = useState([]);

  const addToast = (type, title, message) => {
    const id = Date.now();
    setToasts(prev => [{ id, type, title, message, time: 'Just now' }, ...prev.slice(0, 4)]);
    setTimeout(() => {
      setToasts(prev => prev.filter(t => t.id !== id));
    }, 6000);
  };

  const removeToast = (id) => {
    setToasts(prev => prev.filter(t => t.id !== id));
  };

  // Helper to map backend preview rows safely to UI table format
  const mapPreviewRowsToTable = (previewRows) => {
    if (!previewRows || previewRows.length === 0) return [];
    return previewRows.map((r, i) => {
      const classId = Math.round(Number(r.class ?? r.label ?? 0));
      const isAttack = !isNaN(classId) ? classId !== 0 : String(r.label || '').toLowerCase() !== 'normal';
      const spdx = Number(r.spdx ?? 0);
      const spdy = Number(r.spdy ?? 0);
      const speedKmh = r.speed_kmh !== undefined
        ? Number(r.speed_kmh)
        : Math.sqrt(spdx * spdx + spdy * spdy) * 3.6;
      const headingDeg = r.heading_deg !== undefined
        ? Number(r.heading_deg)
        : ((Math.atan2(Number(r.hedy ?? 0), Number(r.hedx ?? 1)) * 180) / Math.PI + 360) % 360;

      return {
        id: r.messageID || r.id || `BSM-${i + 1}`,
        timestamp: r.sendTime !== undefined ? Number(r.sendTime).toFixed(3) : (r.timestamp || `0.${i}s`),
        senderId: r.senderPseudo ? `0x${Number(r.senderPseudo).toString(16).toUpperCase()}` : (r.sender_id || r.senderId || `0xVEH-${i}`),
        posX: Number(r.posx ?? r.pos_x ?? 0).toFixed(2),
        posY: Number(r.posy ?? r.pos_y ?? 0).toFixed(2),
        speedKmh: isNaN(speedKmh) ? '0.0' : speedKmh.toFixed(1),
        headingDeg: isNaN(headingDeg) ? '0.0' : headingDeg.toFixed(1),
        accelX: Number(r.aclx ?? r.accel_x ?? 0).toFixed(2),
        rssiDbm: r.rssi_dbm ? Number(r.rssi_dbm).toFixed(1) : '-68.0',
        freqHz: r.msg_freq_hz ? Number(r.msg_freq_hz).toFixed(1) : '10.0',
        label: isAttack ? 'Anomalous' : 'Normal',
        attackType: isAttack ? (r.attack_type || `Class ${classId}`) : 'None'
      };
    });
  };

  // Switch live deployed production model ('lightgbm' | 'random_forest') & sync Dashboard + Model Training
  const selectBackendModel = async (modelId) => {
    const backendKey = modelId === 'random_forest' ? 'random_forest' : 'lightgbm';
    setSelectedModelId(backendKey);

    setHyperparameters(prev => ({
      ...prev,
      nEstimators: backendKey === 'lightgbm' ? 400 : 200,
      maxDepth: backendKey === 'lightgbm' ? 18 : 30,
    }));

    if (!backendConnected) return;
    try {
      const statusData = await apiService.selectProductionModel(backendKey);
      const metricsData = await apiService.getModelMetrics(backendKey);
      setModelStatus(statusData);
      setModelMetrics(metricsData);
      setProductionModelId(statusData.production_model || backendKey);
      if (metricsData?.metrics) {
        setMetrics(prev => ({
          ...prev,
          detectionRate: metricsData.metrics.accuracy || prev.detectionRate,
          primaryModel: statusData.model_name || prev.primaryModel,
          averageLatencyMs: metricsData.timing?.per_sample_latency_ms
            ? Number(metricsData.timing.per_sample_latency_ms).toFixed(3)
            : prev.averageLatencyMs,
        }));
      }
      addToast(
        'info',
        'Production Model Switched',
        `Live FastAPI inference switched to ${statusData.algorithm} (${metricsData.metrics?.accuracy}% accuracy, ${metricsData.metrics?.weighted_f1}% Weighted F1).`
      );
    } catch (err) {
      addToast('danger', 'Model Switch Failed', err.message || 'Could not switch production model on FastAPI.');
    }
  };

  // Load dataset inspection from real FastAPI backend
  const loadDatasetInspection = async (preferredPath = null) => {
    setIsDatasetLoading(true);
    try {
      const insp = await apiService.inspectDataset(preferredPath);
      setDatasetInspection(insp);

      // Update active dataset metadata with actual numbers from disk
      setSelectedDataset(prev => ({
        ...prev,
        id: insp.filename === 'mixalldata_clean.csv' ? 'veremi-extension' : insp.filename,
        name: insp.filename === 'mixalldata_clean.csv' ? 'VeReMi Extension Full Dataset (1.17 GB)' : (insp.filename || prev.name),
        filename: insp.filename,
        size: insp.file_size_gb >= 0.1 ? `${insp.file_size_mb.toFixed(1)} MB (${insp.file_size_gb.toFixed(2)} GB)` : `${insp.file_size_mb.toFixed(2)} MB (${(insp.file_size_bytes / 1024).toFixed(1)} KB)`,
        records: insp.total_records,
        features: insp.total_columns,
        anomalies: insp.attack_count,
        anomalyRate: `${insp.anomaly_rate_pct}%`,
        missingValues: insp.columns_info ? insp.columns_info.reduce((acc, c) => acc + (c.missing_count || 0), 0) : 0,
        source: `Inspected from ${insp.dataset_path}`,
        description: `${insp.total_records.toLocaleString()} records, ${insp.total_columns} columns, ${insp.task_type}.`
      }));

      // Map real preview rows
      if (insp.preview_rows && insp.preview_rows.length > 0) {
        setDatasetRows(mapPreviewRowsToTable(insp.preview_rows));
      }

      setIsDatasetLoading(false);
      return insp;
    } catch (err) {
      console.warn('Dataset inspection request failed:', err.message);
      setIsDatasetLoading(false);
      return null;
    }
  };

  // Initial Backend Connection & Model Artifacts Fetching
  useEffect(() => {
    let isMounted = true;

    const connectBackend = async () => {
      try {
        const [statusData, metricsData, listData] = await Promise.all([
          apiService.getModelStatus(),
          apiService.getModelMetrics(),
          apiService.getDatasetList().catch(() => [])
        ]);

        if (isMounted) {
          setBackendConnected(true);
          setModelStatus(statusData);
          setModelMetrics(metricsData);
          setDatasetList(listData);
          if (statusData?.active_model) {
            setSelectedModelId(statusData.active_model);
            setProductionModelId(statusData.production_model || statusData.active_model);
            setHyperparameters(prev => ({
              ...prev,
              nEstimators: statusData.n_estimators || (statusData.active_model === 'lightgbm' ? 400 : 200),
              maxDepth: statusData.active_model === 'lightgbm' ? 18 : 30,
            }));
          }
          setIsModelMetricsLoading(false);

          if (metricsData?.metrics) {
            setMetrics(prev => ({
              ...prev,
              detectionRate: metricsData.metrics.accuracy || prev.detectionRate,
              primaryModel: statusData?.model_name || prev.primaryModel,
              totalAnalyzed: 3194808,
              anomalousMessages: 1294269,
              normalMessages: 1900539,
              averageLatencyMs: metricsData.timing?.per_sample_latency_ms
                ? Number(metricsData.timing.per_sample_latency_ms).toFixed(3)
                : prev.averageLatencyMs,
            }));
          }

          addToast(
            'success',
            'FastAPI Backend Online',
            `Connected to ${statusData.algorithm} (${statusData.n_estimators} trees, ${statusData.trained_classes_count} classes, ${statusData.overall_accuracy_pct}% test accuracy).`
          );

          // Eagerly inspect primary dataset in background
          loadDatasetInspection().catch(() => {});
        }
      } catch (err) {
        if (isMounted) {
          console.warn('FastAPI backend not currently reachable via /api:', err.message);
          setBackendConnected(false);
          setIsModelMetricsLoading(false);
        }
      }
    };

    connectBackend();
    return () => { isMounted = false; };
  }, []);

  // Update dashboard telemetry counters & incident feed ONLY from actual scored ML inference events
  const recordLiveInference = (prediction, meta = {}) => {
    if (!prediction) return;
    setMetrics(prev => ({
      ...prev,
      totalAnalyzed: prev.totalAnalyzed + 1,
      normalMessages: prev.normalMessages + (prediction.is_malicious ? 0 : 1),
      anomalousMessages: prev.anomalousMessages + (prediction.is_malicious ? 1 : 0),
      averageLatencyMs: prediction.inference_latency_ms != null
        ? Number(prediction.inference_latency_ms).toFixed(3)
        : prev.averageLatencyMs,
      lastUpdated: new Date().toISOString(),
    }));

    if (prediction.is_malicious && meta.logEvent) {
      const totalTrees = modelStatus?.n_estimators || hyperparameters.nEstimators || 400;
      const conf = Number(prediction.confidence_pct || 0);
      const evt = {
        id: meta.eventId || ('EVT-' + Math.floor(1000 + Math.random() * 9000)),
        timestamp: 'Just now',
        vehicleId: prediction.vehicle_id || meta.vehicleId || '0xV2X-NODE',
        rsuLocation: meta.rsuLocation || 'RSU-02 Highway I-95 N',
        attackType: prediction.class_name,
        severity: prediction.severity || 'HIGH',
        confidence: conf.toFixed(1),
        anomalyScore: Number(prediction.anomaly_score || 0).toFixed(3),
        decisionTreesVotingMalicious: `${Math.round((conf / 100) * totalTrees)} / ${totalTrees} Trees (${conf.toFixed(1)}%)`,
        details: `${prediction.model_used || 'ML Sentinel'} classified telemetry as ${prediction.class_name} (${prediction.category}, Class ${prediction.predicted_class_id}) at ${conf.toFixed(1)}% confidence.`,
        action: prediction.action || 'Automated Revocation & Quarantine Triggered',
        isRealApi: true,
        modelUsed: prediction.model_used,
        topCandidates: prediction.top_candidates || [],
      };
      setThreatEvents(prev => [evt, ...prev.slice(0, 24)]);
    }
  };

  // Clean up training interval on unmount
  useEffect(() => {
    return () => {
      if (trainingIntervalRef.current) {
        clearInterval(trainingIntervalRef.current);
      }
    };
  }, []);

  // Real Backend ML Training Execution (polls FastAPI /api/model/train/status)
  const startTrainingSimulation = async () => {
    if (isTraining) return;
    if (!backendConnected) {
      addToast('danger', 'Backend Offline', 'Start the FastAPI backend server before launching genuine Python ML training.');
      return;
    }

    if (trainingIntervalRef.current) {
      clearInterval(trainingIntervalRef.current);
      trainingIntervalRef.current = null;
    }

    const backendKey = selectedModelId === 'random_forest' ? 'random_forest' : 'lightgbm';
    const targetTrees = Math.max(10, Number(hyperparameters.nEstimators) || (backendKey === 'lightgbm' ? 400 : 200));
    const maxDepth = Math.max(3, Number(hyperparameters.maxDepth) || (backendKey === 'lightgbm' ? 18 : 30));

    try {
      const initialJob = await apiService.startModelTraining({
        model_type: backendKey,
        n_estimators: targetTrees,
        max_depth: maxDepth,
        learning_rate: Number(hyperparameters.learningRate) || 0.07,
        num_leaves: Number(hyperparameters.numLeaves) || 127,
        test_split: Number(hyperparameters.testSplit) || 0.2,
        random_seed: Number(hyperparameters.randomSeed) ?? 42,
        persist_artifacts: true,
        set_as_production: true,
      });

      setTrainingJobStatus(initialJob);
      setIsTraining(true);
      setTrainingCompleted(false);
      setTrainingProgress(initialJob.progress_pct || 2);
      setTrainingStageIndex(Math.max(0, initialJob.stage_index || 0));
      setCurrentTrees(0);
      addToast('info', 'Backend Training Started', `Started genuine Python ${backendKey} pipeline (${targetTrees} trees, unseen-sender split).`);

      const pollJob = async () => {
        try {
          const job = await apiService.getTrainingStatus();
          setTrainingJobStatus(job);
          setTrainingProgress(job.progress_pct ?? 0);
          setTrainingStageIndex(Math.max(0, job.stage_index ?? 0));
          setCurrentEpoch(Math.max(1, (job.stage_index ?? 0) + 1));
          setCurrentTrees(Math.min(targetTrees, Math.round(((job.progress_pct ?? 0) / 100) * targetTrees)));

          if (job.status === 'completed') {
            if (trainingIntervalRef.current) {
              clearInterval(trainingIntervalRef.current);
              trainingIntervalRef.current = null;
            }
            setIsTraining(false);
            setTrainingCompleted(true);
            setTrainingProgress(100);
            setCurrentTrees(targetTrees);

            const [freshStatus, freshMetrics] = await Promise.all([
              apiService.getModelStatus(backendKey),
              apiService.getModelMetrics(backendKey),
            ]);
            if (freshStatus) {
              setModelStatus(freshStatus);
              setProductionModelId(freshStatus.production_model || backendKey);
            }
            if (freshMetrics) {
              setModelMetrics(freshMetrics);
              setMetrics(prev => ({
                ...prev,
                detectionRate: freshMetrics.metrics?.accuracy || prev.detectionRate,
                primaryModel: freshStatus?.model_name || prev.primaryModel,
                averageLatencyMs: freshMetrics.timing?.per_sample_latency_ms
                  ? Number(freshMetrics.timing.per_sample_latency_ms).toFixed(3)
                  : prev.averageLatencyMs,
              }));
            }
            const r = job.last_result;
            addToast(
              'success',
              'Backend Model Training Completed',
              `${r?.algorithm || backendKey}: ${r?.metrics?.accuracy ?? freshMetrics?.metrics?.accuracy}% Accuracy, ${r?.metrics?.weighted_f1 ?? freshMetrics?.metrics?.weighted_f1}% Weighted F1 on ${(r?.test_samples || freshMetrics?.test_samples || 0).toLocaleString()} unseen packets.`
            );
          } else if (job.status === 'failed') {
            if (trainingIntervalRef.current) {
              clearInterval(trainingIntervalRef.current);
              trainingIntervalRef.current = null;
            }
            setIsTraining(false);
            addToast('danger', 'Backend Training Failed', job.error || job.message || 'Unknown error in Python training worker.');
          }
        } catch (pollErr) {
          console.warn('Training status poll error:', pollErr.message);
        }
      };

      trainingIntervalRef.current = setInterval(pollJob, 1500);
    } catch (err) {
      setIsTraining(false);
      addToast('danger', 'Cannot Start Backend Training', err.message || 'Training endpoint returned an error.');
    }
  };

  // Reset UI/job progress banner ONLY (never deletes saved production .joblib checkpoints on disk)
  const resetTraining = async () => {
    if (isTraining) {
      addToast('info', 'Training Active', 'Please wait for the active backend training job to finish before resetting the progress banner.');
      return;
    }
    if (trainingIntervalRef.current) {
      clearInterval(trainingIntervalRef.current);
      trainingIntervalRef.current = null;
    }
    setIsTraining(false);
    setTrainingCompleted(false);
    setTrainingProgress(0);
    setCurrentEpoch(0);
    setCurrentTrees(0);
    setTrainingStageIndex(0);
    setTrainingJobStatus(null);
    if (backendConnected) {
      await apiService.resetTrainingBanner().catch(() => {});
    }
    addToast('info', 'Training View Reset', 'Training progress banner cleared. Saved production .joblib checkpoints remain intact on disk.');
  };

  // Real CSV Dataset Upload & Backend Inspection (with clean fallback if offline)
  const simulateFileUpload = async (file) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.csv')) {
      addToast('danger', 'Invalid Dataset Format', 'Please upload a valid .csv V2X BSM dataset file.');
      return;
    }

    setIsUploading(true);
    setUploadProgress(15);
    setUploadSuccessMessage(null);

    if (backendConnected) {
      try {
        setUploadProgress(45);
        const insp = await apiService.uploadDatasetFile(file);
        setUploadProgress(100);
        setDatasetInspection(insp);
        setSelectedDataset({
          id: 'uploaded-' + Date.now(),
          name: insp.filename,
          filename: insp.filename,
          size: `${insp.file_size_mb.toFixed(2)} MB`,
          records: insp.total_records,
          features: insp.total_columns,
          anomalies: insp.attack_count,
          anomalyRate: `${insp.anomaly_rate_pct}%`,
          missingValues: insp.columns_info ? insp.columns_info.reduce((acc, c) => acc + (c.missing_count || 0), 0) : 0,
          source: 'Uploaded CSV (Backend Chunked Inspection)',
          description: `${insp.total_records.toLocaleString()} BSM records verified across ${insp.total_columns} columns.`
        });
        if (insp.preview_rows && insp.preview_rows.length > 0) {
          setDatasetRows(mapPreviewRowsToTable(insp.preview_rows));
        }
        setUploadSuccessMessage(
          `Dataset "${insp.filename}" verified: ${insp.total_records.toLocaleString()} records across ${insp.total_columns} columns (${insp.anomaly_rate_pct}% anomalous).`
        );
        addToast('success', 'CSV Uploaded & Inspected', `Parsed ${insp.total_records.toLocaleString()} real BSM records in ${insp.inspection_time_seconds}s.`);
        setIsUploading(false);
        return;
      } catch (err) {
        setIsUploading(false);
        setUploadProgress(0);
        addToast('danger', 'CSV Upload Failed', err.message || 'Backend CSV parser rejected the uploaded file.');
        return;
      }
    }

    // Offline client-side real CSV parser fallback
    const reader = new FileReader();
    reader.onload = (e) => {
      const text = String(e.target?.result || '');
      const lines = text.split(/\r?\n/).filter(l => l.trim().length > 0);
      const headers = lines[0] ? lines[0].split(',').map(h => h.trim()) : [];
      const rowCount = Math.max(0, lines.length - 1);
      setIsUploading(false);
      setUploadProgress(100);
      setSelectedDataset({
        id: 'local-' + Date.now(),
        name: file.name,
        filename: file.name,
        size: `${(file.size / (1024 * 1024)).toFixed(2)} MB`,
        records: rowCount,
        features: headers.length,
        anomalies: 0,
        anomalyRate: 'N/A (Offline)',
        missingValues: 0,
        source: 'Local Browser CSV Inspection (Backend Offline)',
        description: `Parsed ${rowCount.toLocaleString()} rows and ${headers.length} columns locally.`
      });
      setUploadSuccessMessage(`Local CSV "${file.name}" parsed: ${rowCount.toLocaleString()} rows, ${headers.length} columns.`);
      addToast('info', 'Local CSV Parsed', `${rowCount.toLocaleString()} rows loaded cleanly.`);
    };
    reader.readAsText(file.slice(0, 5 * 1024 * 1024));
  };

  // Attack Injection Action using REAL FastAPI Backend Prediction (Causal Kinematic Sequence)
  const injectAttackSimulation = async (attackParams) => {
    const eventId = 'EVT-' + Math.floor(1000 + Math.random() * 9000);
    const vehicleId = attackParams.vehicleId || '0xROGUE-VEH';
    const isDoS = attackParams.attackType === 'DoS / Channel Flooding';
    const dt = (attackParams.frequency && attackParams.frequency > 20) || isDoS ? 0.25 : 1.0;
    const speedDeltaMs = (attackParams.speedDelta || 0.0) * 0.277;
    const posLeap = attackParams.posLeap || 0.0;
    const isReplay = attackParams.attackType === 'Message Replay';
    const isSybil = attackParams.attackType === 'Sybil Attack';

    // VeReMi baseline interval is 1.0s; spoofed step applies coordinate leap, zero motion replay, or high-rate flood
    const nominalSpdx = 14.2;
    const nominalSpdy = 0.8;
    const dxVal = isReplay ? 0.0 : (posLeap !== 0 ? posLeap + nominalSpdx * dt : nominalSpdx * dt);
    const dyVal = isReplay ? 0.0 : nominalSpdy * dt;

    const bsmPayload = {
      vehicle_id: vehicleId,
      timestamp: new Date().toLocaleTimeString(),
      type: 4.0,
      posx: 520.4 + dxVal,
      posy: 310.2 + dyVal,
      posz: 0.0,
      posx_n: posLeap > 10 ? 28.5 : 3.45,
      posy_n: 3.47,
      posz_n: 0.0,
      spdx: nominalSpdx + speedDeltaMs,
      spdy: isSybil ? 14.5 : nominalSpdy,
      spdz: 0.0,
      spdx_n: isSybil ? 0.45 : 0.004,
      spdy_n: 0.004,
      spdz_n: 0.0,
      aclx: Math.abs(speedDeltaMs) > 5 ? (speedDeltaMs / dt) * 0.25 : 0.15,
      acly: isSybil ? 6.2 : -0.05,
      aclz: 0.0,
      aclx_n: 0.0005,
      acly_n: 0.0005,
      aclz_n: 0.0,
      hedx: isSybil ? 0.1 : 0.998,
      hedy: isSybil ? 0.99 : 0.056,
      hedz: 0.0,
      hedx_n: 2.5,
      hedy_n: 2.1,
      hedz_n: 0.0,
      dt: dt,
      dx: dxVal,
      dy: dyVal,
      dvx: speedDeltaMs,
      dvy: isSybil ? 12.0 : 0.0,
      use_history: false
    };

    const backendModelKey = (productionModelId || selectedModelId) === 'random_forest' ? 'random_forest' : 'lightgbm';
    let realPrediction = null;
    try {
      realPrediction = await apiService.predictBSM(bsmPayload, backendModelKey);
      if (realPrediction) {
        recordLiveInference(realPrediction, { eventId, vehicleId, rsuLocation: attackParams.rsuLocation || 'RSU-02 Highway I-95 N', logEvent: false });
      }
    } catch (err) {
      console.warn('Real API prediction request failed:', err.message);
    }

    const totalTrees = modelStatus?.n_estimators || hyperparameters.nEstimators || 400;
    const confidencePct = realPrediction ? realPrediction.confidence_pct : 0;
    const isMalicious = realPrediction ? realPrediction.is_malicious : false;
    const detectedAttack = realPrediction ? realPrediction.class_name : attackParams.attackType;
    const detectedCategory = realPrediction ? realPrediction.category : 'API Offline';
    const latencyStr = realPrediction ? `${realPrediction.inference_latency_ms} ms` : 'N/A';

    const newEvent = {
      id: eventId,
      timestamp: 'Just now',
      vehicleId: vehicleId,
      rsuLocation: attackParams.rsuLocation || 'RSU-02 Highway I-95 N',
      attackType: detectedAttack,
      severity: isMalicious ? (attackParams.severity || realPrediction?.severity || 'CRITICAL') : 'NONE',
      confidence: confidencePct.toFixed(1),
      anomalyScore: realPrediction ? realPrediction.anomaly_score.toFixed(3) : '0.000',
      decisionTreesVotingMalicious: `${Math.round((confidencePct / 100) * totalTrees)} / ${totalTrees} Trees (${confidencePct.toFixed(1)}%)`,
      details: realPrediction
        ? `Backend ${realPrediction.model_used || backendModelKey} classified packet as ${detectedAttack} (${detectedCategory}, Class ${realPrediction.predicted_class_id}) with ${confidencePct}% probability.`
        : `Backend unreachable for packet inference on ${vehicleId}.`,
      action: realPrediction ? realPrediction.action : 'Backend Offline',
      isRealApi: !!realPrediction,
      modelUsed: realPrediction?.model_used || backendModelKey,
      topCandidates: realPrediction?.top_candidates || []
    };

    setThreatEvents(prev => [newEvent, ...prev]);
    setInjectionResult({
      ...newEvent,
      latency: latencyStr,
      status: realPrediction ? (isMalicious ? 'BLOCKED & ISOLATED' : 'VERIFIED NORMAL') : 'BACKEND OFFLINE',
      predictedClassId: realPrediction?.predicted_class_id
    });

    if (realPrediction) {
      if (isMalicious) {
        addToast(
          'danger',
          'MISBEHAVIOR CLASSIFIED!',
          `${realPrediction.model_used}: Flagged ${detectedAttack} on ${vehicleId} in ${latencyStr}! Quarantine broadcast.`
        );
      } else {
        addToast(
          'info',
          'BSM COMPLIANT',
          `${realPrediction.model_used}: Verified ${detectedAttack} on ${vehicleId} in ${latencyStr}. Forwarded to safety app.`
        );
      }
    } else {
      addToast('danger', 'Inference Unavailable', 'Could not reach FastAPI backend for live BSM evaluation.');
    }
  };

  return (
    <SentinelContext.Provider value={{
      metrics,
      isLiveStreaming,
      setIsLiveStreaming,
      streamSpeed,
      setStreamSpeed,
      backendConnected,
      modelStatus,
      modelMetrics,
      isModelMetricsLoading,
      datasetList,
      datasetInspection,
      isDatasetLoading,
      loadDatasetInspection,
      selectedDataset,
      setSelectedDataset,
      datasetRows,
      uploadProgress,
      isUploading,
      uploadSuccessMessage,
      simulateFileUpload,
      selectedModelId,
      setSelectedModelId,
      productionModelId,
      selectBackendModel,
      isTraining,
      trainingProgress,
      currentEpoch,
      currentTrees,
      trainingCompleted,
      trainingStageIndex,
      trainingJobStatus,
      trainingStages: TRAINING_STAGES,
      hyperparameters,
      setHyperparameters,
      startTrainingSimulation,
      resetTraining,
      threatEvents,
      setThreatEvents,
      activeFilterSeverity,
      setActiveFilterSeverity,
      selectedEventForModal,
      setSelectedEventForModal,
      injectionResult,
      injectAttackSimulation,
      recordLiveInference,
      toasts,
      addToast,
      removeToast,
    }}>
      {children}
    </SentinelContext.Provider>
  );
};

export const useSentinel = () => {
  const context = useContext(SentinelContext);
  if (!context) {
    throw new Error('useSentinel must be used within a SentinelProvider');
  }
  return context;
};
