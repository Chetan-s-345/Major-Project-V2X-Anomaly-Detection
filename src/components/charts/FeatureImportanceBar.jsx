import React from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell
} from 'recharts';
import { useSentinel } from '../../context/SentinelContext';

const CustomTooltip = ({ active, payload }) => {
  if (active && payload && payload.length) {
    const data = payload[0].payload;
    return (
      <div className="rounded-xl border border-cyan-500/30 bg-slate-900/95 p-3 shadow-2xl backdrop-blur-md font-mono text-xs">
        <p className="font-bold text-white">{data.label || data.feature}</p>
        <p className="text-[11px] text-slate-400 mt-0.5">Feature: {data.feature}</p>
        <div className="mt-1 flex items-center justify-between gap-4 text-cyan-400">
          <span>Normalized Importance:</span>
          <span className="font-bold">{(data.importance * 100).toFixed(2)}%</span>
        </div>
        {data.rank && (
          <p className="text-[10px] text-slate-500 mt-0.5">Model Ranking: #{data.rank} of {data.totalFeatures || 79} Features</p>
        )}
      </div>
    );
  }
  return null;
};

const FeatureImportanceBar = ({ data, height = 300 }) => {
  const { modelMetrics, backendConnected } = useSentinel();

  let chartData = data;
  if (!chartData && modelMetrics?.feature_importance_ranking) {
    const totalFeats = modelMetrics.num_features || modelMetrics.feature_names?.length || 79;
    chartData = modelMetrics.feature_importance_ranking.slice(0, 10).map((f) => ({
      feature: f.feature,
      label: f.feature.toUpperCase().replace(/_/g, ' '),
      importance: f.importance,
      rank: f.rank,
      totalFeatures: totalFeats
    }));
  }

  if (!chartData || chartData.length === 0) {
    return (
      <div className="w-full flex items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-950/50 font-mono text-xs text-slate-400" style={{ height: `${height}px` }}>
        {backendConnected ? 'Loading actual feature importance rankings...' : 'Connect FastAPI backend to inspect trained feature importance.'}
      </div>
    );
  }

  // Palette generator based on ranking
  const getBarColor = (index) => {
    const palette = [
      '#00F0FF', // #1 speed_mag (Cyan)
      '#38BDF8', // #2 accel_mag (Sky)
      '#2563EB', // #3 spdx (Blue)
      '#3B82F6', // #4 spdy
      '#6366F1', // #5 posx (Indigo)
      '#8B5CF6', // #6 posy (Purple)
      '#A855F7', // #7 aclx
      '#C084FC', // #8 acly
      '#E879F9', // #9 hedx (Fuchsia)
      '#F472B6'  // #10 hedy (Pink)
    ];
    return palette[index % palette.length];
  };

  return (
    <div className="w-full" style={{ height: `${height}px` }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={chartData}
          layout="vertical"
          margin={{ top: 5, right: 30, left: 10, bottom: 5 }}
        >
          <XAxis 
            type="number" 
            domain={[0, 'dataMax']} 
            stroke="#64748B" 
            fontSize={11}
            tickFormatter={(val) => `${(val * 100).toFixed(1)}%`}
            tick={{ fill: '#94A3B8', fontFamily: 'monospace' }}
          />
          <YAxis 
            type="category" 
            dataKey="feature" 
            stroke="#64748B" 
            fontSize={10} 
            width={120}
            tick={{ fill: '#CBD5E1', fontFamily: 'monospace' }}
          />
          <Tooltip content={<CustomTooltip />} />
          <Bar dataKey="importance" radius={[0, 6, 6, 0]}>
            {chartData.map((entry, index) => (
              <Cell 
                key={`cell-${index}`} 
                fill={getBarColor(index)} 
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
};

export default FeatureImportanceBar;
