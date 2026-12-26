import React, { useState } from 'react';
import { useSentinel } from '../../context/SentinelContext';

// Short abbreviations for 20 classes for the compact matrix header
const CLASS_SHORT_NAMES = [
  'C0: Normal', 'C1: PosSpoof', 'C2: PosOffset', 'C3: RndPos', 'C4: RndPosOff',
  'C5: SpdAnom', 'C6: SpdOffset', 'C7: RndSpd', 'C8: RndSpdOff', 'C9: GhostVeh',
  'C10: Disrupt', 'C11: Replay', 'C12: StaleMsg', 'C13: DoSRand', 'C14: DoSDisr',
  'C15: SybilGrid', 'C16: SybilRnd', 'C17: HeadSpoof', 'C18: PosJump', 'C19: AccelOut'
];

const ConfusionMatrix = () => {
  const { modelMetrics, backendConnected } = useSentinel();
  const [viewMode, setViewMode] = useState('full20'); // 'full20' | 'binary'
  const [hoveredCell, setHoveredCell] = useState(null);

  const hasRealData = !!(modelMetrics?.confusion_matrix && modelMetrics.confusion_matrix.length === 20);
  const matrix20 = hasRealData ? modelMetrics.confusion_matrix : null;
  const binarySummary = modelMetrics?.binary_summary;

  const tn = binarySummary?.true_negative ?? 0;
  const fp = binarySummary?.false_positive ?? 0;
  const fn = binarySummary?.false_negative ?? 0;
  const tp = binarySummary?.true_positive ?? 0;
  const total = tn + fp + fn + tp;

  const precision = (tp + fp) > 0 ? ((tp / (tp + fp)) * 100).toFixed(2) : '--';
  const recall = (tp + fn) > 0 ? ((tp / (tp + fn)) * 100).toFixed(2) : '--';
  const specificity = (tn + fp) > 0 ? ((tn / (tn + fp)) * 100).toFixed(2) : '--';
  const accuracy = total > 0 ? (((tp + tn) / total) * 100).toFixed(2) : '--';

  const overallMultiAccuracy = modelMetrics?.metrics?.accuracy != null ? modelMetrics.metrics.accuracy.toFixed(2) : '--';
  const macroF1 = modelMetrics?.metrics?.macro_f1 != null ? modelMetrics.metrics.macro_f1.toFixed(2) : '--';
  const weightedF1 = modelMetrics?.metrics?.weighted_f1 != null ? modelMetrics.metrics.weighted_f1.toFixed(2) : '--';

  if (!hasRealData) {
    return (
      <div className="p-6 rounded-xl border border-dashed border-slate-800 bg-slate-950/60 text-center font-mono text-xs text-slate-400">
        {backendConnected
          ? 'Loading verified 20x20 confusion matrix from FastAPI evaluation metrics...'
          : 'Backend offline. Connect the FastAPI server to inspect the actual unseen-vehicle 20x20 confusion matrix.'}
      </div>
    );
  }

  return (
    <div className="space-y-4 font-mono">
      {/* View Switcher Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-1 border-b border-slate-800">
        <div className="flex items-center gap-2">
          <span className="text-xs uppercase font-bold text-slate-300">
            {viewMode === 'full20' ? '20-Class Multi-Attack Confusion Matrix' : 'Binary Normal vs Attack Overview'}
          </span>
          {modelMetrics?.test_samples && (
            <span className="text-[10px] px-2 py-0.5 rounded-full bg-emerald-950/70 text-emerald-400 border border-emerald-500/30">
              {modelMetrics.test_samples.toLocaleString()} Unseen Test Packets
            </span>
          )}
        </div>

        <div className="flex items-center gap-1 bg-slate-900 p-1 rounded-lg border border-slate-800 text-xs">
          <button
            onClick={() => setViewMode('full20')}
            className={`px-2.5 py-1 rounded text-[11px] font-semibold transition-all ${
              viewMode === 'full20'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-sm'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            20-Class Matrix
          </button>
          <button
            onClick={() => setViewMode('binary')}
            className={`px-2.5 py-1 rounded text-[11px] font-semibold transition-all ${
              viewMode === 'binary'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-sm'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            Binary 2x2 View
          </button>
        </div>
      </div>

      {/* VIEW 1: Full 20-Class Matrix */}
      {viewMode === 'full20' && matrix20 && (
        <div className="relative overflow-x-auto rounded-xl border border-cyber-border bg-slate-950/90 p-3">
          <div className="text-center text-[10px] text-cyan-400 uppercase tracking-widest font-bold pb-2">
            PREDICTED CLASS (COLUMNS: 0 TO 19)
          </div>

          <div className="min-w-[700px]">
            <table className="w-full text-center border-collapse text-[10px]">
              <thead>
                <tr>
                  <th className="p-1 text-slate-400 text-left text-[9px] w-20">Actual \ Pred</th>
                  {CLASS_SHORT_NAMES.map((name, idx) => (
                    <th key={idx} className="p-1 text-slate-300 font-bold border-b border-slate-800" title={name}>
                      C{idx}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {matrix20.map((row, actualIdx) => {
                  const rowSum = row.reduce((a, b) => a + b, 0);
                  return (
                    <tr key={actualIdx} className="hover:bg-slate-900/60 transition-colors">
                      <td className="p-1 text-left font-bold text-slate-400 whitespace-nowrap text-[9px] pr-2 border-r border-slate-800" title={CLASS_SHORT_NAMES[actualIdx]}>
                        C{actualIdx}: {CLASS_SHORT_NAMES[actualIdx].split(':')[1]}
                      </td>
                      {row.map((val, predIdx) => {
                        const isDiagonal = actualIdx === predIdx;
                        const cellRatio = rowSum > 0 ? val / rowSum : 0;
                        let bgStyle = 'bg-slate-950/40 text-slate-500';
                        if (isDiagonal) {
                          bgStyle = cellRatio > 0.7 
                            ? 'bg-emerald-500/30 text-emerald-200 font-bold border border-emerald-500/50' 
                            : 'bg-cyan-500/25 text-cyan-200 font-bold border border-cyan-500/40';
                        } else if (val > 100) {
                          bgStyle = 'bg-amber-950/30 text-amber-300';
                        } else if (val > 10) {
                          bgStyle = 'bg-slate-900 text-slate-300';
                        }

                        return (
                          <td
                            key={predIdx}
                            onMouseEnter={() => setHoveredCell({ actual: actualIdx, pred: predIdx, count: val, pct: (cellRatio * 100).toFixed(1) })}
                            onMouseLeave={() => setHoveredCell(null)}
                            className={`p-1 border border-slate-900/80 cursor-pointer transition-all ${bgStyle} hover:scale-110 hover:z-10`}
                          >
                            {val}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Hover Status Ribbon */}
          <div className="mt-2 pt-2 border-t border-slate-800 flex items-center justify-between text-[11px] text-slate-400">
            <div>
              {hoveredCell ? (
                <span className="text-white">
                  Actual: <strong className="text-amber-400">{CLASS_SHORT_NAMES[hoveredCell.actual]}</strong> &rarr; Predicted:{' '}
                  <strong className="text-cyan-400">{CLASS_SHORT_NAMES[hoveredCell.pred]}</strong> :{' '}
                  <strong className="text-white font-mono-numbers">{hoveredCell.count.toLocaleString()} samples</strong> ({hoveredCell.pct}% of actual class)
                </span>
              ) : (
                <span>Hover over any matrix cell to inspect exact class pair count & percentage. Diagonal indicates true positives.</span>
              )}
            </div>
            <div className="flex items-center gap-3 text-[10px]">
              <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded bg-emerald-500/40 border border-emerald-500" /> True Positive</span>
              <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded bg-amber-500/30 border border-amber-500" /> Misclassification</span>
            </div>
          </div>
        </div>
      )}

      {/* VIEW 2: Binary 2x2 Matrix */}
      {(viewMode === 'binary' || !matrix20) && (
        <div className="relative overflow-hidden rounded-xl border border-cyber-border bg-slate-950/80 p-4">
          <div className="text-center pb-3 text-xs uppercase tracking-widest text-slate-400 font-bold border-b border-slate-800">
            PREDICTED CLASS (SENTINEL AI)
          </div>

          <div className="grid grid-cols-12 gap-2 pt-3 items-center">
            <div className="col-span-2 text-center text-[10px] uppercase font-bold text-slate-400 rotate-[-90deg] whitespace-nowrap">
              ACTUAL TRUTH
            </div>

            <div className="col-span-10 grid grid-cols-2 gap-2">
              <div className="text-center text-xs text-cyan-400 font-semibold pb-1">
                PREDICTED NORMAL
              </div>
              <div className="text-center text-xs text-red-400 font-semibold pb-1">
                PREDICTED ATTACK
              </div>

              {/* Row 1: Actual Normal */}
              <div className="p-3.5 rounded-xl border border-emerald-500/30 bg-emerald-950/20 text-center hover:border-emerald-500/60 transition-colors">
                <span className="block text-[10px] text-emerald-400 font-semibold">
                  TRUE NEGATIVE (TN)
                </span>
                <span className="text-lg lg:text-xl font-bold text-white font-mono-numbers">
                  {tn.toLocaleString()}
                </span>
                <span className="block text-[10px] text-slate-400 mt-0.5">
                  {specificity}% Specificity
                </span>
              </div>

              <div className="p-3.5 rounded-xl border border-amber-500/30 bg-amber-950/20 text-center hover:border-amber-500/60 transition-colors">
                <span className="block text-[10px] text-amber-400 font-semibold">
                  FALSE POSITIVE (FP)
                </span>
                <span className="text-lg lg:text-xl font-bold text-amber-300 font-mono-numbers">
                  {fp.toLocaleString()}
                </span>
                <span className="block text-[10px] text-slate-400 mt-0.5">
                  {(100 - parseFloat(specificity)).toFixed(2)}% False Alarm
                </span>
              </div>

              {/* Row 2: Actual Attack */}
              <div className="p-3.5 rounded-xl border border-red-500/30 bg-red-950/20 text-center hover:border-red-500/60 transition-colors">
                <span className="block text-[10px] text-red-400 font-semibold">
                  FALSE NEGATIVE (FN)
                </span>
                <span className="text-lg lg:text-xl font-bold text-red-300 font-mono-numbers">
                  {fn.toLocaleString()}
                </span>
                <span className="block text-[10px] text-slate-400 mt-0.5">
                  {(100 - parseFloat(recall)).toFixed(2)}% Missed Attack
                </span>
              </div>

              <div className="p-3.5 rounded-xl border border-cyan-500/40 bg-cyan-950/20 text-center hover:border-cyan-500/70 shadow-sm shadow-cyan-950 transition-colors">
                <span className="block text-[10px] text-cyan-400 font-semibold">
                  TRUE POSITIVE (TP)
                </span>
                <span className="text-lg lg:text-xl font-bold text-white font-mono-numbers">
                  {tp.toLocaleString()}
                </span>
                <span className="block text-[10px] text-cyan-300 mt-0.5">
                  {recall}% Sensitivity
                </span>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Summary KPI Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
        <div className="p-2.5 rounded-lg border border-slate-800 bg-slate-900/60 text-center">
          <span className="text-slate-400 text-[10px] block">MULTI-CLASS ACCURACY</span>
          <span className="text-white font-bold text-sm text-cyan-400">{overallMultiAccuracy}%</span>
        </div>
        <div className="p-2.5 rounded-lg border border-slate-800 bg-slate-900/60 text-center">
          <span className="text-slate-400 text-[10px] block">WEIGHTED F1-SCORE</span>
          <span className="text-white font-bold text-sm text-emerald-400">{weightedF1}%</span>
        </div>
        <div className="p-2.5 rounded-lg border border-slate-800 bg-slate-900/60 text-center">
          <span className="text-slate-400 text-[10px] block">MACRO F1-SCORE</span>
          <span className="text-white font-bold text-sm text-blue-400">{macroF1}%</span>
        </div>
        <div className="p-2.5 rounded-lg border border-slate-800 bg-slate-900/60 text-center">
          <span className="text-slate-400 text-[10px] block">BINARY DETECTION (TPR)</span>
          <span className="text-white font-bold text-sm text-purple-400">{recall}%</span>
        </div>
      </div>
    </div>
  );
};

export default ConfusionMatrix;
