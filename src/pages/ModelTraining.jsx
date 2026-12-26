import React, { useState, useEffect } from 'react';
import {
  Play,
  RotateCcw,
  CheckCircle2,
  Sliders,
  Download,
  Server,
  Layers,
  Activity,
  Award,
  Database,
  AlertCircle,
  Loader2,
  ShieldCheck,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import Card from '../components/common/Card';
import Button from '../components/common/Button';
import Badge from '../components/common/Badge';
import MetricCard from '../components/common/MetricCard';
import DemonstrationBanner from '../components/common/DemonstrationBanner';
import TrainingLossChart from '../components/charts/TrainingLossChart';
import ConfusionMatrix from '../components/charts/ConfusionMatrix';
import FeatureImportanceBar from '../components/charts/FeatureImportanceBar';
import ROCCurveChart from '../components/charts/ROCCurveChart';
import RandomForestTreeDiagram from '../components/charts/RandomForestTreeDiagram';
import { useSentinel } from '../context/SentinelContext';

const ModelTraining = () => {
  const {
    selectedModelId,
    productionModelId,
    selectBackendModel,
    selectedDataset,
    datasetInspection,
    isTraining,
    trainingProgress,
    currentEpoch,
    currentTrees,
    trainingCompleted,
    trainingStageIndex,
    trainingJobStatus,
    trainingStages,
    hyperparameters,
    setHyperparameters,
    startTrainingSimulation,
    resetTraining,
    addToast,
    backendConnected,
    modelMetrics,
    modelStatus,
  } = useSentinel();

  const [activeEvalTab, setActiveEvalTab] = useState('confusion'); // 'confusion' | 'report'
  const [activeAnalysisTab, setActiveAnalysisTab] = useState('features'); // 'features' | 'roc'
  const [estimatorInput, setEstimatorInput] = useState((hyperparameters.nEstimators || 400).toString());
  const [validationError, setValidationError] = useState(null);
  const [showSchemaList, setShowSchemaList] = useState(false);

  // Sync estimator text box when model changes
  useEffect(() => {
    setEstimatorInput((hyperparameters.nEstimators || 400).toString());
  }, [hyperparameters.nEstimators]);

  // Build ONLY genuine backend-implemented & evaluated models (LightGBM & Random Forest)
  const displayModels = React.useMemo(() => {
    const lgbEval = modelMetrics?.models?.lightgbm;
    const rfEval = modelMetrics?.models?.random_forest;
    const lgbAcc = lgbEval?.metrics?.accuracy ?? null;
    const rfAcc = rfEval?.metrics?.accuracy ?? null;

    return [
      {
        id: 'lightgbm',
        name: 'LightGBM Gradient Boosted Forest',
        algorithm: lgbEval?.algorithm || 'LGBMClassifier',
        type: 'Histogram Gradient Boosting (Production Default)',
        nEstimators: lgbEval?.n_estimators ?? 400,
        accuracy: lgbAcc,
        weightedF1: lgbEval?.metrics?.weighted_f1 ?? null,
        macroF1: lgbEval?.metrics?.macro_f1 ?? null,
        aucRoc: lgbEval?.metrics?.auc_roc ?? null,
        trainTime: lgbEval?.timing?.training_time_seconds ?? null,
        inferenceLatency: lgbEval?.timing?.per_sample_latency_ms ?? null,
        loaded: Boolean(modelStatus?.models_loaded?.lightgbm),
        isProduction: (productionModelId || modelStatus?.production_model || 'lightgbm') === 'lightgbm',
        isHighestAccuracy: lgbAcc != null && (rfAcc == null || lgbAcc >= rfAcc),
      },
      {
        id: 'random_forest',
        name: 'Random Forest Classifier',
        algorithm: rfEval?.algorithm || 'RandomForestClassifier',
        type: 'Balanced Bagging Decision Tree Ensemble',
        nEstimators: rfEval?.n_estimators ?? 200,
        accuracy: rfAcc,
        weightedF1: rfEval?.metrics?.weighted_f1 ?? null,
        macroF1: rfEval?.metrics?.macro_f1 ?? null,
        aucRoc: rfEval?.metrics?.auc_roc ?? null,
        trainTime: rfEval?.timing?.training_time_seconds ?? null,
        inferenceLatency: rfEval?.timing?.per_sample_latency_ms ?? null,
        loaded: Boolean(modelStatus?.models_loaded?.random_forest),
        isProduction: (productionModelId || modelStatus?.production_model) === 'random_forest',
        isHighestAccuracy: rfAcc != null && lgbAcc != null && rfAcc > lgbAcc,
      },
    ];
  }, [modelMetrics, modelStatus, productionModelId]);

  const selectedModel = displayModels.find((m) => m.id === selectedModelId) || displayModels[0];
  const productionModel = displayModels.find((m) => m.isProduction) || displayModels[0];

  const isReal = backendConnected && !!modelMetrics?.metrics;
  const displayAccuracy = isReal && modelMetrics.metrics.accuracy != null ? modelMetrics.metrics.accuracy.toFixed(2) : '--';
  const displayPrecision = isReal && modelMetrics.metrics.weighted_precision != null ? modelMetrics.metrics.weighted_precision.toFixed(2) : '--';
  const displayRecall = isReal && modelMetrics.metrics.weighted_recall != null ? modelMetrics.metrics.weighted_recall.toFixed(2) : '--';
  const displayF1 = isReal && modelMetrics.metrics.weighted_f1 != null ? modelMetrics.metrics.weighted_f1.toFixed(2) : '--';
  const displayMacroF1 = isReal && modelMetrics.metrics.macro_f1 != null ? modelMetrics.metrics.macro_f1.toFixed(2) : '--';
  const displayLatency = isReal && modelMetrics.timing?.per_sample_latency_ms != null ? Number(modelMetrics.timing.per_sample_latency_ms).toFixed(4) : '--';
  const displayAuc = isReal && modelMetrics.metrics.auc_roc != null ? Number(modelMetrics.metrics.auc_roc).toFixed(4) : '--';

  const handleEstimatorNumberChange = (valStr) => {
    setEstimatorInput(valStr);
    const parsed = parseInt(valStr, 10);
    if (!valStr || isNaN(parsed)) {
      setValidationError('Number of estimators is required.');
    } else if (parsed < 10) {
      setValidationError('Minimum 10 trees required.');
    } else if (parsed > 1000) {
      setValidationError('Maximum 1,000 trees supported.');
    } else {
      setValidationError(null);
      setHyperparameters((prev) => ({ ...prev, nEstimators: parsed }));
    }
  };

  const handleEstimatorSliderChange = (e) => {
    const val = parseInt(e.target.value, 10);
    setEstimatorInput(val.toString());
    setValidationError(null);
    setHyperparameters((prev) => ({ ...prev, nEstimators: val }));
  };

  const handlePresetSelect = (count) => {
    setEstimatorInput(count.toString());
    setValidationError(null);
    setHyperparameters((prev) => ({ ...prev, nEstimators: count }));
  };

  const handleReset = () => {
    resetTraining();
    const defTrees = selectedModelId === 'random_forest' ? 200 : 400;
    const defDepth = selectedModelId === 'random_forest' ? 30 : 18;
    setEstimatorInput(defTrees.toString());
    setValidationError(null);
    setHyperparameters((prev) => ({
      ...prev,
      nEstimators: defTrees,
      maxDepth: defDepth,
      learningRate: 0.07,
      numLeaves: 127,
      testSplit: 0.2,
      randomSeed: 42,
    }));
  };

  const handleDeployProduction = () => {
    selectBackendModel(selectedModelId);
  };

  const handleExportEvaluationReport = () => {
    if (!isReal) {
      addToast('danger', 'No Backend Evaluation Data', 'Connect FastAPI backend to export verified model metrics.');
      return;
    }
    const payload = {
      exported_at: new Date().toISOString(),
      active_production_model: productionModel.id,
      inspected_model: selectedModel.id,
      algorithm: modelMetrics.algorithm,
      n_estimators: modelMetrics.n_estimators,
      sample_size: modelMetrics.sample_size,
      train_samples: modelMetrics.train_samples,
      test_samples: modelMetrics.test_samples,
      train_senders: modelMetrics.train_senders,
      test_senders: modelMetrics.test_senders,
      split_strategy: modelMetrics.split_strategy,
      metrics: modelMetrics.metrics,
      timing: modelMetrics.timing,
      per_class_performance: modelMetrics.per_class_performance,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `v2x_sentinel_${selectedModel.id}_evaluation.json`;
    link.click();
    URL.revokeObjectURL(url);
    addToast('success', 'Evaluation Report Exported', `Downloaded verified metrics for ${modelMetrics.algorithm}.`);
  };

  const featureNamesList = modelMetrics?.feature_names || modelStatus?.features || [];
  const totalFeaturesCount = modelMetrics?.num_features || modelStatus?.features_count || featureNamesList.length || 79;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <h1 className="text-2xl lg:text-3xl font-extrabold text-white tracking-tight font-mono">
              MACHINE LEARNING MODEL TRAINING & EVALUATION
            </h1>
            <Badge variant={backendConnected ? 'SUCCESS' : 'DANGER'}>
              {backendConnected ? `PRODUCTION: ${productionModel.algorithm}` : 'BACKEND OFFLINE'}
            </Badge>
          </div>
          <p className="text-sm text-slate-400 mt-1">
            Train, benchmark, and switch live production VeReMi 20-class models via the FastAPI scikit-learn & LightGBM backend.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <Button
            variant="outline"
            icon={Download}
            size="sm"
            onClick={handleExportEvaluationReport}
            disabled={!isReal}
          >
            Export Evaluation JSON
          </Button>
          <Button
            variant="primary"
            icon={Server}
            size="sm"
            onClick={handleDeployProduction}
            disabled={!backendConnected}
          >
            Deploy Selected Model
          </Button>
        </div>
      </div>

      {/* Live Backend & Production Status Banner */}
      <DemonstrationBanner
        title={isReal ? 'Verified Production ML Evaluation & Live Model Registry' : 'FastAPI ML Backend Disconnected'}
        message={
          isReal
            ? `FastAPI serves BOTH trained models in memory: LightGBM (${modelMetrics?.models?.lightgbm?.metrics?.accuracy ?? '--'}% Acc) and Random Forest (${modelMetrics?.models?.random_forest?.metrics?.accuracy ?? '--'}% Acc). Currently DEPLOYED in live production: ${productionModel.name} (${productionModel.algorithm}). Evaluated strictly on ${modelMetrics.test_samples?.toLocaleString()} unseen-vehicle packets across ${modelMetrics.test_senders} held-out senders (0 overlapping vehicles).`
            : 'FastAPI backend is offline. Start uvicorn on port 8000 to inspect genuine backend evaluations and trigger real Python training.'
        }
      />

      {/* Currently Deployed Production Model Banner */}
      <div className="p-4 rounded-xl border border-emerald-500/40 bg-gradient-to-r from-emerald-950/30 via-cyan-950/30 to-slate-900/70 shadow-lg font-mono text-xs">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <div className="p-2.5 rounded-xl bg-emerald-500/15 border border-emerald-500/40 text-emerald-400 shrink-0">
              <Award className="w-6 h-6" />
            </div>
            <div>
              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-[10px] uppercase font-bold tracking-wider px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/40">
                  DEPLOYED IN PRODUCTION
                </span>
                <span className="text-white font-bold text-sm">
                  {isReal ? modelMetrics.model_name : 'Backend Offline'}
                </span>
              </div>
              <p className="text-slate-300 font-sans text-xs mt-1 leading-relaxed max-w-3xl">
                {isReal
                  ? `Split: ${modelMetrics.split_strategy || 'GroupShuffleSplit (sender)'} | Features: ${totalFeaturesCount} strictly causal physical & trajectory features | Batch test latency: ${displayLatency} ms/packet | Binary AUC-ROC: ${displayAuc}.`
                  : 'Connect FastAPI to display live deployed production metrics.'}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-5 shrink-0 border-t md:border-t-0 md:border-l border-slate-800 pt-3 md:pt-0 md:pl-4">
            <div>
              <span className="text-[10px] text-slate-400 block uppercase">TEST ACCURACY</span>
              <span className="text-base font-bold text-cyan-300">{displayAccuracy}%</span>
            </div>
            <div>
              <span className="text-[10px] text-slate-400 block uppercase">WEIGHTED F1</span>
              <span className="text-base font-bold text-emerald-400">{displayF1}%</span>
            </div>
            <div>
              <span className="text-[10px] text-slate-400 block uppercase">MACRO F1</span>
              <span className="text-base font-bold text-blue-400">{displayMacroF1}%</span>
            </div>
            <div>
              <span className="text-[10px] text-slate-400 block uppercase">LATENCY</span>
              <span className="text-base font-bold text-purple-400">{displayLatency} ms</span>
            </div>
          </div>
        </div>
      </div>

      {/* Row 1: Trained Backend Models Only (LightGBM vs Random Forest) */}
      <div>
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300 font-bold flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-cyan-400" />
            <span>Production ML Models (Click Card to Switch Live Production Engine)</span>
          </h3>
          <span className="text-[11px] font-mono text-emerald-400">
            Active Production Engine: <strong className="text-white">{productionModel.name}</strong>
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {displayModels.map((model) => {
            const isSelected = model.id === selectedModelId;
            return (
              <div
                key={model.id}
                onClick={() => selectBackendModel(model.id)}
                className={`p-4 rounded-xl border transition-all cursor-pointer relative ${
                  isSelected
                    ? 'border-cyan-400/80 bg-gradient-to-b from-cyan-950/40 to-slate-900/90 shadow-glow-cyan'
                    : 'border-slate-800 bg-slate-900/40 hover:border-slate-700 hover:bg-slate-900/70'
                }`}
              >
                <div className="absolute -top-2.5 right-3 flex items-center gap-1.5">
                  {model.isHighestAccuracy && (
                    <span className="text-[9px] font-mono font-bold px-2 py-0.5 rounded-full bg-cyan-500 text-slate-950 uppercase shadow-md">
                      CHAMPION METRIC
                    </span>
                  )}
                  {model.isProduction && (
                    <span className="text-[9px] font-mono font-bold px-2 py-0.5 rounded-full bg-emerald-500 text-slate-950 uppercase shadow-md">
                      DEPLOYED IN PRODUCTION
                    </span>
                  )}
                </div>

                <div className="flex items-center justify-between mt-1">
                  <div>
                    <h4 className="text-sm font-bold text-white">{model.name}</h4>
                    <p className="text-[11px] text-slate-400 font-mono mt-0.5">{model.type}</p>
                  </div>
                  <div
                    className={`w-4 h-4 rounded-full border flex items-center justify-center ${
                      isSelected ? 'border-cyan-400 bg-cyan-400' : 'border-slate-600'
                    }`}
                  >
                    {isSelected && <div className="w-1.5 h-1.5 rounded-full bg-slate-950" />}
                  </div>
                </div>

                <div className="mt-3 grid grid-cols-4 gap-2 text-xs font-mono pt-3 border-t border-slate-800/80">
                  <div>
                    <span className="text-[10px] text-slate-400 block">ACCURACY</span>
                    <span className="text-cyan-400 font-bold text-sm">
                      {model.accuracy != null ? `${model.accuracy.toFixed(2)}%` : '--'}
                    </span>
                  </div>
                  <div>
                    <span className="text-[10px] text-slate-400 block">WEIGHTED F1</span>
                    <span className="text-emerald-400 font-bold text-sm">
                      {model.weightedF1 != null ? `${model.weightedF1.toFixed(2)}%` : '--'}
                    </span>
                  </div>
                  <div>
                    <span className="text-[10px] text-slate-400 block">MACRO F1</span>
                    <span className="text-blue-400 font-bold text-sm">
                      {model.macroF1 != null ? `${model.macroF1.toFixed(2)}%` : '--'}
                    </span>
                  </div>
                  <div>
                    <span className="text-[10px] text-slate-400 block">LATENCY</span>
                    <span className="text-purple-400 font-bold text-sm">
                      {model.inferenceLatency != null ? `${Number(model.inferenceLatency).toFixed(4)} ms` : '--'}
                    </span>
                  </div>
                </div>

                <div className="mt-3 pt-2 border-t border-slate-800/60 flex items-center justify-between text-[10px] font-mono text-slate-400">
                  <span>
                    {model.algorithm} • {model.nEstimators} Trees • AUC: {model.aucRoc ?? '--'}
                    {model.trainTime != null ? ` • Fit: ${model.trainTime}s` : ''}
                  </span>
                  <span className={model.loaded ? 'text-emerald-400 font-bold' : 'text-amber-400'}>
                    {model.loaded ? 'LOADED IN RAM' : 'NOT LOADED'}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Row 2: Dataset, Split Integrity & 79-Feature Schema Verification */}
      <Card
        title="Verified Dataset, Group Split & 79-Feature Schema"
        subtitle="Zero-leakage sender-level separation on the real VeReMi Extension dataset"
        headerAction={
          <div className="flex items-center gap-2">
            <Database className="w-4 h-4 text-cyan-400" />
            <span className="text-xs font-mono text-cyan-400 font-bold">
              {datasetInspection?.filename || selectedDataset?.filename || 'mixalldata_clean.csv'}
            </span>
          </div>
        }
      >
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3 font-mono text-xs">
          <div className="p-3.5 rounded-xl border border-slate-800 bg-slate-900/60">
            <span className="text-[10px] text-slate-400 uppercase block">ACTIVE DATASET FILE</span>
            <span className="text-sm font-bold text-white block mt-1 truncate" title={datasetInspection?.dataset_path || ''}>
              {datasetInspection?.filename || selectedDataset?.filename || 'mixalldata_clean.csv'}
            </span>
            <span className="text-[10px] text-slate-400 mt-1 block">
              {(datasetInspection?.total_records || selectedDataset?.records || 3194808).toLocaleString()} total packets •{' '}
              {datasetInspection?.total_columns || selectedDataset?.features || 30} raw cols
            </span>
          </div>

          <div className="p-3.5 rounded-xl border border-slate-800 bg-slate-900/60">
            <span className="text-[10px] text-slate-400 uppercase block">DEVELOPMENT TRAIN SPLIT</span>
            <span className="text-sm font-bold text-cyan-400 block mt-1">
              {modelMetrics?.train_samples ? modelMetrics.train_samples.toLocaleString() : '--'} packets
            </span>
            <span className="text-[10px] text-slate-400 mt-1 block">
              {modelMetrics?.train_senders ? `${modelMetrics.train_senders.toLocaleString()} unique senders (80%)` : 'GroupShuffleSplit (sender)'}
            </span>
          </div>

          <div className="p-3.5 rounded-xl border border-slate-800 bg-slate-900/60">
            <span className="text-[10px] text-slate-400 uppercase block">UNTOUCHED HOLDOUT TEST</span>
            <span className="text-sm font-bold text-emerald-400 block mt-1">
              {modelMetrics?.test_samples ? modelMetrics.test_samples.toLocaleString() : '--'} packets
            </span>
            <span className="text-[10px] text-emerald-400/90 mt-1 block">
              {modelMetrics?.test_senders ? `${modelMetrics.test_senders.toLocaleString()} unseen senders • 0 overlap` : '20% sender-disjoint holdout'}
            </span>
          </div>

          <div className="p-3.5 rounded-xl border border-slate-800 bg-slate-900/60 flex flex-col justify-between">
            <div>
              <span className="text-[10px] text-slate-400 uppercase block">CAUSAL FEATURE SCHEMA</span>
              <span className="text-sm font-bold text-purple-400 block mt-1">
                {totalFeaturesCount} Engineered Features
              </span>
            </div>
            <button
              type="button"
              onClick={() => setShowSchemaList((prev) => !prev)}
              className="mt-1 text-[10px] text-cyan-400 hover:text-cyan-300 flex items-center gap-1 font-bold"
            >
              {showSchemaList ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
              <span>{showSchemaList ? 'Hide 79-Feature Schema' : 'Inspect All Feature Names'}</span>
            </button>
          </div>
        </div>

        {showSchemaList && featureNamesList.length > 0 && (
          <div className="mt-3 p-3 rounded-xl border border-slate-800 bg-slate-950/80">
            <div className="text-[10px] font-mono text-slate-400 uppercase mb-2">
              Verified {featureNamesList.length}-Feature Vector Schema Order (Matches StandardScaler & Models):
            </div>
            <div className="flex flex-wrap gap-1.5 max-h-40 overflow-y-auto">
              {featureNamesList.map((fname, idx) => (
                <span
                  key={fname}
                  className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-900 border border-slate-800 text-slate-300"
                >
                  <span className="text-cyan-500 mr-1">{idx + 1}.</span>
                  {fname}
                </span>
              ))}
            </div>
          </div>
        )}
      </Card>

      {/* Row 3: Real Backend Training Configuration & Live Stage Execution */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5">
          <Card
            title={`${selectedModel.id === 'random_forest' ? 'Random Forest' : 'LightGBM'} Training Configuration`}
            subtitle="Configure real Python backend pipeline parameters (POST /api/model/train)"
            headerAction={<Sliders className="w-4 h-4 text-cyan-400" />}
          >
            <div className="space-y-4 font-mono text-xs">
              {/* Number of Estimators */}
              <div>
                <div className="flex justify-between items-center text-slate-300 mb-1">
                  <label htmlFor="n-estimators-input" className="font-bold">
                    Number of Estimators (n_estimators)
                  </label>
                  <div className="flex items-center gap-1.5">
                    <input
                      id="n-estimators-input"
                      type="number"
                      min="10"
                      max="1000"
                      step="10"
                      value={estimatorInput}
                      onChange={(e) => handleEstimatorNumberChange(e.target.value)}
                      className={`w-20 px-2 py-0.5 rounded text-right bg-slate-950 border font-bold text-xs ${
                        validationError
                          ? 'border-red-500 text-red-400 focus:outline-none'
                          : 'border-cyan-500/50 text-cyan-400 focus:border-cyan-400'
                      }`}
                    />
                    <span className="text-slate-400 text-[11px]">Trees</span>
                  </div>
                </div>

                <input
                  type="range"
                  min="10"
                  max="600"
                  step="10"
                  value={Math.min(600, Number(hyperparameters.nEstimators) || 400)}
                  onChange={handleEstimatorSliderChange}
                  className="w-full accent-cyan-400 bg-slate-800 cursor-pointer"
                />

                <div className="flex items-center justify-between text-[10px] text-slate-400 mt-1">
                  <span>Presets:</span>
                  <div className="flex gap-1">
                    {[100, 200, 300, 400, 500].map((preset) => (
                      <button
                        key={preset}
                        type="button"
                        onClick={() => handlePresetSelect(preset)}
                        className={`px-1.5 py-0.5 rounded border transition-colors ${
                          hyperparameters.nEstimators === preset
                            ? 'bg-cyan-500 text-slate-950 font-bold border-cyan-400'
                            : 'bg-slate-900 text-slate-400 border-slate-800 hover:text-white'
                        }`}
                      >
                        {preset}
                      </button>
                    ))}
                  </div>
                </div>

                {validationError && (
                  <div className="mt-1.5 p-2 rounded-lg bg-red-950/40 border border-red-500/50 text-red-300 text-[11px] flex items-center gap-1.5">
                    <AlertCircle className="w-3.5 h-3.5 shrink-0 text-red-400" />
                    <span>{validationError}</span>
                  </div>
                )}
              </div>

              {/* Max Depth */}
              <div>
                <div className="flex justify-between text-slate-300 mb-1">
                  <span className="font-bold">Max Tree Depth (max_depth)</span>
                  <span className="text-cyan-400 font-bold">{hyperparameters.maxDepth} Levels</span>
                </div>
                <input
                  type="range"
                  min="6"
                  max="40"
                  step="2"
                  value={hyperparameters.maxDepth}
                  onChange={(e) =>
                    setHyperparameters({ ...hyperparameters, maxDepth: parseInt(e.target.value, 10) })
                  }
                  className="w-full accent-cyan-400 bg-slate-800 cursor-pointer"
                />
              </div>

              {/* Unseen-Sender Split & Random Seed (plus LightGBM controls) */}
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="text-slate-300 block mb-1 font-bold">Holdout Test Split</label>
                  <select
                    value={hyperparameters.testSplit}
                    onChange={(e) =>
                      setHyperparameters({ ...hyperparameters, testSplit: parseFloat(e.target.value) })
                    }
                    className="w-full px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-white focus:outline-none focus:border-cyan-500/50 cursor-pointer text-xs"
                  >
                    <option value={0.15}>15% Unseen Senders</option>
                    <option value={0.2}>20% Unseen Senders (Def)</option>
                    <option value={0.25}>25% Unseen Senders</option>
                    <option value={0.3}>30% Unseen Senders</option>
                  </select>
                </div>

                {selectedModelId === 'lightgbm' ? (
                  <div>
                    <label className="text-slate-300 block mb-1 font-bold">Learning Rate / Leaves</label>
                    <select
                      value={hyperparameters.learningRate}
                      onChange={(e) =>
                        setHyperparameters({ ...hyperparameters, learningRate: parseFloat(e.target.value) })
                      }
                      className="w-full px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-white focus:outline-none focus:border-cyan-500/50 cursor-pointer text-xs"
                    >
                      <option value={0.05}>lr=0.05 (127 leaves)</option>
                      <option value={0.07}>lr=0.07 (127 leaves • Def)</option>
                      <option value={0.1}>lr=0.10 (127 leaves)</option>
                    </select>
                  </div>
                ) : (
                  <div>
                    <label className="text-slate-300 block mb-1 font-bold">Class Weighting</label>
                    <div className="px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-emerald-400 text-xs">
                      balanced_subsample
                    </div>
                  </div>
                )}
              </div>

              {/* Action Buttons */}
              <div className="pt-3 border-t border-slate-800/80 flex items-center gap-3">
                <Button
                  variant="primary"
                  className="flex-1"
                  icon={Play}
                  loading={isTraining}
                  disabled={isTraining || Boolean(validationError) || !backendConnected}
                  onClick={startTrainingSimulation}
                >
                  {isTraining ? `Training ${selectedModel.algorithm}...` : 'Train Model'}
                </Button>

                <Button
                  variant="outline"
                  icon={RotateCcw}
                  disabled={isTraining}
                  onClick={handleReset}
                  title="Clear job progress banner only; saved production .joblib checkpoints are preserved"
                >
                  Reset Training
                </Button>
              </div>
              <p className="text-[10px] text-slate-400 font-sans">
                Reset Training clears only the UI pipeline banner and never deletes saved `.joblib` production checkpoints.
              </p>
            </div>
          </Card>
        </div>

        {/* Right 7 Cols: Backend Pipeline Stages & Convergence Curve */}
        <div className="lg:col-span-7 space-y-4">
          <div className="p-4 rounded-xl border border-slate-800 bg-slate-900/70 font-mono text-xs">
            <div className="flex items-center justify-between mb-3 border-b border-slate-800 pb-2">
              <div className="flex items-center gap-2">
                <Layers className="w-4 h-4 text-cyan-400" />
                <span className="text-white font-bold text-xs uppercase tracking-wider">
                  Backend Training Pipeline Status
                </span>
              </div>
              <span className="text-[10px] px-2 py-0.5 rounded bg-cyan-950 text-cyan-300 border border-cyan-800">
                {trainingCompleted
                  ? `${trainingStages.length} / ${trainingStages.length} Stages Completed`
                  : isTraining
                  ? `Stage ${Math.min(trainingStageIndex + 1, trainingStages.length)} / ${trainingStages.length} Running`
                  : isReal
                  ? 'Verified Checkpoint Loaded'
                  : 'Ready'}
              </span>
            </div>

            {isTraining && (
              <div className="mb-3 p-3 rounded-xl border border-cyan-500/40 bg-cyan-950/30">
                <div className="flex justify-between items-center text-cyan-300 mb-1.5 text-xs">
                  <span className="flex items-center gap-2">
                    <Loader2 className="w-3.5 h-3.5 animate-spin text-cyan-400" />
                    <span>{trainingJobStatus?.message || `Training ${selectedModel.algorithm}...`}</span>
                  </span>
                  <span className="font-bold text-white">{trainingProgress}%</span>
                </div>
                <div className="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
                  <div
                    className="h-full bg-gradient-to-r from-cyan-500 to-blue-500 transition-all duration-150"
                    style={{ width: `${trainingProgress}%` }}
                  />
                </div>
              </div>
            )}

            <div className="space-y-2">
              {trainingStages.map((stage, idx) => {
                const isDone = trainingCompleted || (isTraining && idx < trainingStageIndex);
                const isCurrent = isTraining && idx === trainingStageIndex;

                return (
                  <div
                    key={stage.id}
                    className={`p-2.5 rounded-lg border transition-all ${
                      isCurrent
                        ? 'border-cyan-400 bg-cyan-950/50 shadow-glow-cyan'
                        : isDone
                        ? 'border-emerald-500/40 bg-emerald-950/20'
                        : 'border-slate-800/80 bg-slate-950/40 opacity-75'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-3">
                      <div className="flex items-center gap-2.5 min-w-0">
                        {isDone ? (
                          <div className="w-5 h-5 rounded-full bg-emerald-500/20 text-emerald-400 flex items-center justify-center shrink-0 border border-emerald-500/50">
                            <CheckCircle2 className="w-3.5 h-3.5" />
                          </div>
                        ) : isCurrent ? (
                          <div className="w-5 h-5 rounded-full bg-cyan-500/20 text-cyan-400 flex items-center justify-center shrink-0 border border-cyan-500/50">
                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          </div>
                        ) : (
                          <div className="w-5 h-5 rounded-full bg-slate-800 text-slate-500 flex items-center justify-center shrink-0 border border-slate-700">
                            <span className="text-[10px] font-bold">{stage.id}</span>
                          </div>
                        )}
                        <div className="min-w-0">
                          <span className={`font-bold text-xs block truncate ${isCurrent ? 'text-cyan-300' : isDone ? 'text-emerald-300' : 'text-slate-300'}`}>
                            {stage.name}
                          </span>
                          <p className="text-[10px] text-slate-400 font-sans mt-0.5 leading-tight truncate">
                            {stage.description}
                          </p>
                        </div>
                      </div>

                      <span className="text-[10px] font-mono shrink-0">
                        {isDone ? (
                          <span className="text-emerald-400 font-bold">COMPLETED</span>
                        ) : isCurrent ? (
                          <span className="text-cyan-400 font-bold animate-pulse">RUNNING...</span>
                        ) : (
                          <span className="text-slate-500">READY</span>
                        )}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <Card
            title="Verified Training Convergence Curve"
            subtitle="Holdout accuracy and loss checkpoints across ensemble tree counts"
            headerAction={
              <span className="text-xs font-mono text-cyan-400 font-bold">
                {isTraining
                  ? `Running (${trainingProgress}%)`
                  : isReal
                  ? `${modelMetrics.n_estimators} Trees Verified`
                  : 'Offline'}
              </span>
            }
          >
            <TrainingLossChart
              currentEpoch={isTraining ? currentEpoch : 30}
              height={240}
              isUntrained={false}
            />
          </Card>
        </div>
      </div>

      {/* Row 4: Completed Training Summary Banner (when a live training job completes) */}
      {trainingCompleted && trainingJobStatus?.last_result && (
        <div className="p-4 rounded-xl border border-emerald-500/50 bg-gradient-to-r from-emerald-950/40 via-cyan-950/30 to-slate-900/80 shadow-glow-emerald font-mono text-xs">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div>
              <span className="text-[10px] uppercase font-bold tracking-wider px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/40">
                Python Backend Training Completed
              </span>
              <h4 className="text-white font-bold text-sm mt-1.5">
                {trainingJobStatus.last_result.algorithm} ({trainingJobStatus.last_result.n_estimators} Trees) Evaluated on{' '}
                {trainingJobStatus.last_result.test_samples?.toLocaleString()} Unseen Packets
              </h4>
              <p className="text-slate-300 font-sans text-xs mt-1">
                Accuracy: <strong className="text-cyan-300">{trainingJobStatus.last_result.metrics.accuracy}%</strong> | Weighted F1:{' '}
                <strong className="text-emerald-400">{trainingJobStatus.last_result.metrics.weighted_f1}%</strong> | Macro F1:{' '}
                <strong className="text-blue-400">{trainingJobStatus.last_result.metrics.macro_f1}%</strong> | Sender Overlap:{' '}
                <strong className="text-emerald-300">{trainingJobStatus.last_result.overlap_senders}</strong>
              </p>
            </div>
            <Button variant="outline" size="sm" icon={RotateCcw} onClick={handleReset}>
              Clear Banner
            </Button>
          </div>
        </div>
      )}

      {/* Row 5: Real Evaluation KPI Cards */}
      <div>
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            <Activity className="w-4 h-4 text-cyan-400" />
            <h3 className="text-xs font-mono uppercase tracking-wider text-slate-300 font-bold">
              {isReal
                ? `${modelMetrics.algorithm} Unseen Holdout Evaluation (${modelMetrics.test_samples?.toLocaleString()} Packets)`
                : 'Model Evaluation Metrics'}
            </h3>
          </div>
          <span className={`text-[10px] font-mono px-2 py-0.5 rounded border ${
            isReal ? 'bg-emerald-950 text-emerald-300 border-emerald-800' : 'bg-red-950 text-red-300 border-red-800'
          }`}>
            {isReal ? 'VERIFIED FASTAPI BACKEND METRICS' : 'BACKEND OFFLINE'}
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <MetricCard
            title="TEST ACCURACY"
            value={displayAccuracy === '--' ? '--' : `${displayAccuracy}%`}
            subtitle={isReal ? `${totalFeaturesCount} Features • 20 Classes` : 'Awaiting backend'}
            badgeText={isReal ? selectedModel.algorithm : 'OFFLINE'}
            accent="cyan"
            trend={isReal ? `Evaluated on ${modelMetrics.test_samples?.toLocaleString()} unseen packets` : '--'}
            trendPositive={true}
            footerNote={isReal ? `Trained on ${modelMetrics.train_samples?.toLocaleString()} packets` : 'GroupShuffleSplit'}
          />
          <MetricCard
            title="WEIGHTED PRECISION"
            value={displayPrecision === '--' ? '--' : `${displayPrecision}%`}
            subtitle={isReal ? 'Frequency-weighted precision' : 'Awaiting backend'}
            badgeText={isReal ? '20-CLASS' : 'OFFLINE'}
            accent="emerald"
            trend={isReal ? `Macro Precision: ${modelMetrics.metrics.macro_precision}%` : '--'}
            trendPositive={true}
            footerNote="Genuine holdout senders only"
          />
          <MetricCard
            title="WEIGHTED RECALL"
            value={displayRecall === '--' ? '--' : `${displayRecall}%`}
            subtitle={isReal ? 'Sensitivity across 20 classes' : 'Awaiting backend'}
            badgeText={isReal ? '20-CLASS' : 'OFFLINE'}
            accent="blue"
            trend={isReal ? `Macro Recall: ${modelMetrics.metrics.macro_recall}%` : '--'}
            trendPositive={true}
            footerNote="0 sender overlap verified"
          />
          <MetricCard
            title="WEIGHTED F1-SCORE"
            value={displayF1 === '--' ? '--' : `${displayF1}%`}
            subtitle={isReal ? `Macro-F1: ${displayMacroF1}%` : 'Awaiting backend'}
            badgeText={isReal ? `AUC: ${displayAuc}` : 'OFFLINE'}
            accent="purple"
            trend={isReal ? `CV 3-Fold Mean: ${modelMetrics.cv_results?.mean_cv_accuracy ?? '--'}%` : '--'}
            trendPositive={true}
            footerNote="VeReMi Extension 20-Class Benchmark"
          />
        </div>
      </div>

      {/* Row 6: Confusion Matrix & 20-Class Classification Report + Feature Importance & ROC */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-6 space-y-4">
          <Card
            title="Confusion Matrix & Per-Class Report"
            subtitle={isReal ? `Holdout evaluation across all 20 classes (${modelMetrics.test_samples?.toLocaleString()} packets)` : 'Connect backend to inspect evaluation'}
            headerAction={
              <div className="flex items-center gap-1 bg-slate-900 p-0.5 rounded-lg border border-slate-800 text-xs font-mono">
                <button
                  onClick={() => setActiveEvalTab('confusion')}
                  className={`px-2 py-0.5 rounded text-[10px] transition-colors ${
                    activeEvalTab === 'confusion'
                      ? 'bg-cyan-500 text-slate-950 font-bold'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  Confusion Matrix
                </button>
                <button
                  onClick={() => setActiveEvalTab('report')}
                  className={`px-2 py-0.5 rounded text-[10px] transition-colors ${
                    activeEvalTab === 'report'
                      ? 'bg-cyan-500 text-slate-950 font-bold'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  Per-Class Report (20 Classes)
                </button>
              </div>
            }
          >
            {activeEvalTab === 'confusion' ? (
              <div>
                <ConfusionMatrix />
                {isReal && (
                  <p className="mt-2 text-[10px] font-mono text-slate-400 border-t border-slate-800 pt-2 text-center">
                    Verified on {modelMetrics.test_samples?.toLocaleString()} unseen-sender test packets ({modelMetrics.test_senders} held-out senders).
                  </p>
                )}
              </div>
            ) : (
              <div className="overflow-x-auto max-h-[420px] font-mono text-xs">
                {isReal && modelMetrics.per_class_performance ? (
                  <table className="w-full text-left">
                    <thead className="sticky top-0 bg-slate-950">
                      <tr className="border-b border-cyber-border text-slate-400 text-[10px] uppercase">
                        <th className="py-2.5 px-3">Class</th>
                        <th className="py-2.5 px-3">Precision</th>
                        <th className="py-2.5 px-3">Recall</th>
                        <th className="py-2.5 px-3">F1-Score</th>
                        <th className="py-2.5 px-3 text-right">Support</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {modelMetrics.per_class_performance.map((row) => (
                        <tr key={row.class_id} className="hover:bg-slate-800/30">
                          <td className="py-2 px-3 font-bold text-white text-[11px]">
                            <span className="text-cyan-400 font-mono mr-1">C{row.class_id}:</span>
                            {row.class_name}
                          </td>
                          <td className="py-2 px-3 text-emerald-400">{row.precision.toFixed(2)}%</td>
                          <td className="py-2 px-3 text-cyan-400">{row.recall.toFixed(2)}%</td>
                          <td className="py-2 px-3 text-purple-400 font-bold">{row.f1_score.toFixed(2)}%</td>
                          <td className="py-2 px-3 text-right text-slate-400">{row.support.toLocaleString()}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                ) : (
                  <div className="p-6 text-center text-slate-400">
                    Connect FastAPI backend to load the actual 20-class classification report.
                  </div>
                )}
              </div>
            )}
          </Card>
        </div>

        <div className="lg:col-span-6 space-y-4">
          <Card
            title="Feature Importance & ROC Discrimination"
            subtitle="Normalized split importance and binary Normal vs Attack ROC curve"
            headerAction={
              <div className="flex items-center gap-1 bg-slate-900 p-0.5 rounded-lg border border-slate-800 text-xs font-mono">
                <button
                  onClick={() => setActiveAnalysisTab('features')}
                  className={`px-2 py-0.5 rounded text-[10px] transition-colors ${
                    activeAnalysisTab === 'features'
                      ? 'bg-cyan-500 text-slate-950 font-bold'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  Feature Importance
                </button>
                <button
                  onClick={() => setActiveAnalysisTab('roc')}
                  className={`px-2 py-0.5 rounded text-[10px] transition-colors ${
                    activeAnalysisTab === 'roc'
                      ? 'bg-cyan-500 text-slate-950 font-bold'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  ROC Curve
                </button>
              </div>
            }
          >
            {activeAnalysisTab === 'features' ? (
              <div>
                <FeatureImportanceBar height={240} />
                {isReal && modelMetrics.feature_importance_ranking?.length > 1 && (
                  <p className="mt-2 text-[10px] font-mono text-slate-400 border-t border-slate-800 pt-2">
                    Top splits: {modelMetrics.feature_importance_ranking[0].feature} ({modelMetrics.feature_importance_ranking[0].importance_pct.toFixed(2)}%) &{' '}
                    {modelMetrics.feature_importance_ranking[1].feature} ({modelMetrics.feature_importance_ranking[1].importance_pct.toFixed(2)}%) across {totalFeaturesCount} features.
                  </p>
                )}
              </div>
            ) : (
              <div>
                <ROCCurveChart height={240} />
                <div className="mt-2 flex items-center justify-between text-[11px] font-mono border-t border-slate-800 pt-2">
                  <span className="text-slate-400">Binary Normal vs Attack AUC-ROC:</span>
                  <span className="text-cyan-400 font-bold">{displayAuc}</span>
                </div>
              </div>
            )}
          </Card>
        </div>
      </div>

      {/* Row 7: Decision Tree Visualizer */}
      <Card
        title="Ensemble Tree Splitting Anatomy"
        subtitle={`Representative decision splits across the ${totalFeaturesCount}-feature V2X vector`}
        headerAction={<Badge variant="PURPLE">EXPLAINABLE AI</Badge>}
      >
        <RandomForestTreeDiagram />
      </Card>
    </div>
  );
};

export default ModelTraining;
