import React, { useState } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend
} from 'recharts';
import { useSentinel } from '../../context/SentinelContext';

const CustomTooltip = ({ active, payload, label }) => {
  if (active && payload && payload.length) {
    const pt = payload[0]?.payload;
    return (
      <div className="rounded-xl border border-cyan-500/30 bg-slate-900/95 p-3.5 shadow-2xl backdrop-blur-md font-mono text-xs space-y-1">
        <p className="text-slate-300 font-bold border-b border-slate-800 pb-1">
          {pt?.trees ? `${pt.trees} TREES` : `STEP ${label}`}
        </p>
        {payload.map((entry) => (
          <div key={entry.name} className="flex items-center justify-between gap-4" style={{ color: entry.color }}>
            <span className="capitalize">{entry.name}:</span>
            <span className="font-bold">
              {entry.name.includes('Acc') ? `${entry.value}%` : Number(entry.value).toFixed(4)}
            </span>
          </div>
        ))}
      </div>
    );
  }
  return null;
};

const TrainingLossChart = ({ currentEpoch = 30, height = 280, isUntrained = false }) => {
  const { modelMetrics, backendConnected } = useSentinel();
  const [chartMode, setChartMode] = useState('acc'); // 'loss' | 'acc'

  const baseCurve = (modelMetrics?.training_curve && modelMetrics.training_curve.length > 0)
    ? modelMetrics.training_curve
    : [];

  // Show actual evaluation convergence curve (or empty awaiting state during active initial run)
  const filteredData = isUntrained || baseCurve.length === 0
    ? []
    : (currentEpoch >= 28 ? baseCurve : baseCurve.filter((item) => item.epoch <= Math.max(currentEpoch, baseCurve[0]?.epoch || 4)));

  return (
    <div className="w-full relative" style={{ height: `${height}px` }}>
      {/* Chart mode switcher */}
      <div className="absolute top-1 right-2 z-10 flex items-center gap-1 bg-slate-900/90 p-0.5 rounded-lg border border-slate-800 text-[10px] font-mono">
        <button
          onClick={() => setChartMode('loss')}
          className={`px-2 py-0.5 rounded transition-colors ${
            chartMode === 'loss'
              ? 'bg-cyan-500 text-slate-950 font-bold'
              : 'text-slate-400 hover:text-white'
          }`}
        >
          Holdout Loss
        </button>
        <button
          onClick={() => setChartMode('acc')}
          className={`px-2 py-0.5 rounded transition-colors ${
            chartMode === 'acc'
              ? 'bg-cyan-500 text-slate-950 font-bold'
              : 'text-slate-400 hover:text-white'
          }`}
        >
          Accuracy (%)
        </button>
      </div>

      {filteredData.length === 0 ? (
        <div className="w-full h-full flex flex-col items-center justify-center border border-dashed border-slate-800/80 rounded-xl bg-slate-950/40 p-6 text-center font-mono">
          <p className="text-xs font-semibold text-slate-300">
            {backendConnected
              ? 'Run Train Model or view active LightGBM / Random Forest convergence'
              : 'Backend offline — convergence curve requires FastAPI evaluation metrics'}
          </p>
        </div>
      ) : (
        <ResponsiveContainer width="100%" height="100%">
          <LineChart
            data={filteredData}
            margin={{ top: 25, right: 15, left: -15, bottom: 0 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#1E2D4A" opacity={0.6} />
            <XAxis 
              dataKey="trees" 
              stroke="#64748B" 
              fontSize={11}
              tick={{ fill: '#94A3B8', fontFamily: 'monospace' }}
              label={{ value: 'Trees', position: 'insideBottomRight', offset: -5, fill: '#64748B', fontSize: 10 }}
            />
            {chartMode === 'loss' ? (
              <YAxis 
                stroke="#64748B" 
                fontSize={11}
                domain={[0, 'auto']}
                tickFormatter={(v) => Number(v).toFixed(3)}
                tick={{ fill: '#94A3B8', fontFamily: 'monospace' }}
              />
            ) : (
              <YAxis 
                stroke="#64748B" 
                fontSize={11}
                domain={['auto', 100]}
                tickFormatter={(v) => `${v}%`}
                tick={{ fill: '#94A3B8', fontFamily: 'monospace' }}
              />
            )}
            <Tooltip content={<CustomTooltip />} />
            <Legend 
              verticalAlign="top" 
              align="left"
              wrapperStyle={{ paddingBottom: '10px', fontSize: '11px', fontFamily: 'monospace' }}
            />
            {chartMode === 'loss' ? (
              <>
                <Line
                  type="monotone"
                  dataKey="trainLoss"
                  name="Train Loss"
                  stroke="#00F0FF"
                  strokeWidth={2.5}
                  dot={{ r: 3, fill: '#00F0FF' }}
                  activeDot={{ r: 6 }}
                />
                <Line
                  type="monotone"
                  dataKey="valLoss"
                  name="Val Loss"
                  stroke="#F59E0B"
                  strokeWidth={2}
                  strokeDasharray="4 4"
                  dot={{ r: 3, fill: '#F59E0B' }}
                />
                <Line
                  type="monotone"
                  dataKey="oobError"
                  name="OOB Error"
                  stroke="#EC4899"
                  strokeWidth={2}
                  strokeDasharray="2 2"
                  dot={{ r: 3, fill: '#EC4899' }}
                />
              </>
            ) : (
              <>
                <Line
                  type="monotone"
                  dataKey="trainAcc"
                  name="Train Acc"
                  stroke="#00F0FF"
                  strokeWidth={2.5}
                  dot={{ r: 3, fill: '#00F0FF' }}
                  activeDot={{ r: 6 }}
                />
                <Line
                  type="monotone"
                  dataKey="valAcc"
                  name="Val Acc"
                  stroke="#10B981"
                  strokeWidth={2}
                  dot={{ r: 3, fill: '#10B981' }}
                />
              </>
            )}
          </LineChart>
        </ResponsiveContainer>
      )}
    </div>
  );
};

export default TrainingLossChart;
