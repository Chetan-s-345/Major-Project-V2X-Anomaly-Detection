import React, { useState } from 'react';
import { GitBranch, Info } from 'lucide-react';
import { useSentinel } from '../../context/SentinelContext';

const RandomForestTreeDiagram = () => {
  const { modelMetrics } = useSentinel();
  const [selectedTreeIndex, setSelectedTreeIndex] = useState(42);
  const [activeNode, setActiveNode] = useState('root');

  const totalTrees = modelMetrics?.n_estimators || 400;
  const totalTrainSamples = modelMetrics?.train_samples || 413669;
  const top1 = modelMetrics?.feature_importance_ranking?.[0]?.feature || 'posx_n';
  const top2 = modelMetrics?.feature_importance_ranking?.[1]?.feature || 'dist_center';
  const top3 = modelMetrics?.feature_importance_ranking?.[2]?.feature || 'speed_mag';
  const algoLabel = modelMetrics?.algorithm || 'LGBMClassifier';

  return (
    <div className="space-y-4 font-mono text-xs">
      {/* Estimator Selector Bar */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 p-3 rounded-xl border border-slate-800 bg-slate-900/60">
        <div className="flex items-center gap-2">
          <GitBranch className="w-4 h-4 text-cyan-400" />
          <span className="text-white font-bold text-xs">
            Representative Tree Schematic ({algoLabel}): Tree #{selectedTreeIndex} of {totalTrees}
          </span>
          <span className="text-[10px] px-2 py-0.5 rounded bg-cyan-950 text-cyan-300 border border-cyan-800">
            Schematic View
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          <span className="text-[11px] text-slate-400">Sample Tree:</span>
          {[1, 14, 42, 108, 199].filter((n) => n <= totalTrees).map((idx) => (
            <button
              key={idx}
              onClick={() => setSelectedTreeIndex(idx)}
              className={`px-2 py-0.5 rounded text-[10px] font-mono transition-colors ${
                selectedTreeIndex === idx
                  ? 'bg-cyan-500 text-slate-950 font-bold'
                  : 'bg-slate-800 text-slate-400 hover:text-white'
              }`}
            >
              #{idx}
            </button>
          ))}
        </div>
      </div>

      {/* Visual Decision Tree Hierarchy */}
      <div className="p-4 rounded-xl border border-cyber-border bg-[#060A12] overflow-x-auto">
        <div className="min-w-[620px] flex flex-col items-center space-y-4">
          {/* Level 0: Root Node */}
          <div
            onClick={() => setActiveNode('root')}
            className={`p-3 rounded-xl border text-center transition-all cursor-pointer w-72 shadow-lg ${
              activeNode === 'root'
                ? 'border-cyan-400 bg-cyan-950/60 shadow-glow-cyan'
                : 'border-slate-700 bg-slate-900/90 hover:border-slate-500'
            }`}
          >
            <span className="text-[9px] text-slate-400 block uppercase font-bold">
              ROOT SPLIT (TOP FEATURE RANK #1)
            </span>
            <div className="text-cyan-300 font-bold text-xs mt-0.5">
              {top1} threshold check
            </div>
            <div className="text-[10px] text-slate-400 mt-1 flex justify-center gap-3">
              <span>Dev Set = {totalTrainSamples.toLocaleString()}</span>
            </div>
          </div>

          {/* Connectors */}
          <div className="w-96 flex justify-between items-center px-12 text-[10px] text-slate-400 font-bold">
            <span className="text-emerald-400">← Nominal Kinematics</span>
            <span className="text-red-400">Anomalous Drift →</span>
          </div>

          {/* Level 1: Left and Right Nodes */}
          <div className="w-full flex justify-around gap-4">
            {/* Left Branch */}
            <div
              onClick={() => setActiveNode('node_left')}
              className={`p-3 rounded-xl border text-center transition-all cursor-pointer w-64 shadow-md ${
                activeNode === 'node_left'
                  ? 'border-cyan-400 bg-cyan-950/60 shadow-glow-cyan'
                  : 'border-slate-800 bg-slate-900/70 hover:border-slate-600'
              }`}
            >
              <span className="text-[9px] text-slate-400 block uppercase font-bold">
                BRANCH SPLIT (RANK #2)
              </span>
              <div className="text-white font-bold text-xs mt-0.5">
                {top2} consistency
              </div>
              <div className="text-[10px] text-slate-400 mt-1">
                Trajectory Geometry Filter
              </div>
            </div>

            {/* Right Branch */}
            <div
              onClick={() => setActiveNode('node_right')}
              className={`p-3 rounded-xl border text-center transition-all cursor-pointer w-64 shadow-md ${
                activeNode === 'node_right'
                  ? 'border-red-400 bg-red-950/40 shadow-glow-danger'
                  : 'border-red-900/60 bg-slate-900/70 hover:border-red-700'
              }`}
            >
              <span className="text-[9px] text-red-400 block uppercase font-bold">
                BRANCH SPLIT (RANK #3)
              </span>
              <div className="text-red-300 font-bold text-xs mt-0.5">
                {top3} anomaly gate
              </div>
              <div className="text-[10px] text-slate-400 mt-1">
                Kinematic Plausibility Check
              </div>
            </div>
          </div>

          {/* Level 2: Terminal Leaf Nodes */}
          <div className="w-full grid grid-cols-4 gap-2 text-center text-[11px] pt-2">
            <div className="p-2.5 rounded-lg border border-emerald-500/40 bg-emerald-950/20 text-emerald-300">
              <span className="text-[9px] text-emerald-400 font-bold block">LEAF VECTOR</span>
              <span className="font-bold">C0: NORMAL BSM</span>
              <span className="block text-[10px] text-slate-400 mt-0.5">Valid SAE J2735</span>
            </div>

            <div className="p-2.5 rounded-lg border border-amber-500/40 bg-amber-950/20 text-amber-300">
              <span className="text-[9px] text-amber-400 font-bold block">LEAF VECTOR</span>
              <span className="font-bold">C5–C9: SPEED / STOP</span>
              <span className="block text-[10px] text-slate-400 mt-0.5">Velocity Forgery</span>
            </div>

            <div className="p-2.5 rounded-lg border border-red-500/40 bg-red-950/20 text-red-300">
              <span className="text-[9px] text-red-400 font-bold block">LEAF VECTOR</span>
              <span className="font-bold">C1–C4, C18: POS</span>
              <span className="block text-[10px] text-slate-400 mt-0.5">Coordinate Spoofing</span>
            </div>

            <div className="p-2.5 rounded-lg border border-purple-500/40 bg-purple-950/20 text-purple-300">
              <span className="text-[9px] text-purple-400 font-bold block">LEAF VECTOR</span>
              <span className="font-bold">C11–C16: REPLAY / SYBIL</span>
              <span className="block text-[10px] text-slate-400 mt-0.5">DoS & Grid Attacks</span>
            </div>
          </div>
        </div>
      </div>

      {/* Explanatory footer */}
      <div className="p-3 rounded-lg border border-slate-800 bg-slate-900/40 text-[11px] text-slate-400 flex items-start gap-2">
        <Info className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
        <p>
          <span className="text-white font-semibold">Representative Ensemble Mechanism ({algoLabel}, {totalTrees} Trees):</span> Each 79-feature BSM vector aggregates predictions across {totalTrees} decision trees trained on {totalTrainSamples.toLocaleString()} sender-grouped VeReMi packets. See the Feature Importance & Confusion Matrix tabs above for exact measured split gains and class counts.
        </p>
      </div>
    </div>
  );
};

export default RandomForestTreeDiagram;

