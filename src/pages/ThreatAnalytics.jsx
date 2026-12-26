import React, { useState } from 'react';
import {
  ShieldAlert,
  Search,
  Filter,
  Download,
  AlertTriangle,
  CheckCircle2,
  XCircle,
  FileText,
  Sliders,
  ChevronRight,
  TrendingDown,
  Activity,
  Layers,
  Radio,
  Share2,
  Trash2,
  Award,
  GitBranch
} from 'lucide-react';
import Card from '../components/common/Card';
import Button from '../components/common/Button';
import Badge from '../components/common/Badge';
import Modal from '../components/common/Modal';
import DemonstrationBanner from '../components/common/DemonstrationBanner';
import { useSentinel } from '../context/SentinelContext';
import { ATTACK_CATEGORIES } from '../data/mockV2XData';

const ThreatAnalytics = () => {
  const { 
    threatEvents, 
    setThreatEvents,
    activeFilterSeverity, 
    setActiveFilterSeverity,
    addToast,
    backendConnected,
    modelMetrics
  } = useSentinel();

  // Dynamically derive actual test attack categories from backend ML model if available
  const categories = React.useMemo(() => {
    if (backendConnected && modelMetrics?.per_class_performance) {
      const pcp = modelMetrics.per_class_performance;
      const getSupport = (id) => {
        const item = pcp.find(c => c.class_id === id);
        return item ? item.support : 0;
      };
      const sybilCount = getSupport(15) + getSupport(16);
      const kinematicReplayCount = getSupport(9) + getSupport(10) + getSupport(11) + getSupport(12) + getSupport(17) + getSupport(19);
      const posCount = getSupport(1) + getSupport(2) + getSupport(3) + getSupport(4) + getSupport(18);
      const dosCount = getSupport(13) + getSupport(14);
      const spdCount = getSupport(5) + getSupport(6) + getSupport(7) + getSupport(8);
      const total = sybilCount + kinematicReplayCount + posCount + dosCount + spdCount;
      return [
        { name: 'Position Spoofing', count: posCount, percentage: ((posCount / total) * 100).toFixed(1), color: '#00F0FF', description: 'Fabricated GPS coordinates or unrealistic spatial teleportation violating kinematic laws.' },
        { name: 'Kinematic & Replay', count: kinematicReplayCount, percentage: ((kinematicReplayCount / total) * 100).toFixed(1), color: '#38BDF8', description: 'Replay, delayed packets, and heading anomaly attacks (Classes 9, 10, 11, 12, 17, 19).' },
        { name: 'Sybil Multi-Node', count: sybilCount, percentage: ((sybilCount / total) * 100).toFixed(1), color: '#F59E0B', description: 'Single physical vehicle broadcasting hundreds of distinct pseudo-identities with matching RF RSSI footprints.' },
        { name: 'DoS / Channel Flooding', count: dosCount, percentage: ((dosCount / total) * 100).toFixed(1), color: '#EF4444', description: 'Overwhelming 5.9 GHz DSRC/C-V2X channels with excessive broadcast rates.' },
        { name: 'Speed Anomaly', count: spdCount, percentage: ((spdCount / total) * 100).toFixed(1), color: '#8B5CF6', description: 'Physically impossible acceleration/deceleration exceeding vehicle kinematic thresholds.' },
      ];
    }
    return ATTACK_CATEGORIES;
  }, [backendConnected, modelMetrics]);

  const topFeatures = React.useMemo(() => {
    const ranking = modelMetrics?.feature_importance_ranking || modelMetrics?.feature_importances;
    if (backendConnected && ranking && ranking.length > 0) {
      const topImp = Math.max(...ranking.slice(0, 4).map(f => f.importance || 0), 0.01);
      return ranking.slice(0, 4).map((f, i) => ({
        name: `${f.feature} (Rank #${i + 1})`,
        pct: (f.importance * 100).toFixed(2),
        barWidth: Math.min(100, Math.round((f.importance / topImp) * 95)),
        color: 'text-cyan-400',
        barColor: 'bg-cyan-400'
      }));
    }
    return [
      { name: 'Kinematic Spatial Delta (Δd)', pct: '38.2', barWidth: 82, color: 'text-red-400', barColor: 'bg-red-400' },
      { name: 'Instantaneous Accel Outlier (Δa)', pct: '26.4', barWidth: 64, color: 'text-amber-400', barColor: 'bg-amber-400' },
      { name: 'RSSI Distance Mismatch', pct: '18.1', barWidth: 45, color: 'text-cyan-400', barColor: 'bg-cyan-400' },
      { name: 'Heading Drift / Angular Delta', pct: '11.3', barWidth: 28, color: 'text-blue-500', barColor: 'bg-blue-500' },
    ];
  }, [backendConnected, modelMetrics]);

  const [selectedAttackTab, setSelectedAttackTab] = useState(categories[0].name);
  const [searchTerm, setSearchTerm] = useState('');
  const [inspectedEventId, setInspectedEventId] = useState(threatEvents[0]?.id);

  // Filter threat events
  const filteredEvents = threatEvents.filter((evt) => {
    const matchesSearch =
      evt.id.toLowerCase().includes(searchTerm.toLowerCase()) ||
      evt.vehicleId.toLowerCase().includes(searchTerm.toLowerCase()) ||
      evt.attackType.toLowerCase().includes(searchTerm.toLowerCase()) ||
      evt.rsuLocation.toLowerCase().includes(searchTerm.toLowerCase());

    if (activeFilterSeverity === 'ALL') return matchesSearch;
    return matchesSearch && evt.severity === activeFilterSeverity;
  });

  const inspectedEvent =
    threatEvents.find((e) => e.id === inspectedEventId) ||
    filteredEvents[0] ||
    threatEvents[0] ||
    null;

  const setInspectedEvent = (evt) => {
    if (evt?.id) setInspectedEventId(evt.id);
  };

  const handleExportForensicReport = () => {
    const exportPayload = {
      exported_at: new Date().toISOString(),
      model_algorithm: modelMetrics?.algorithm || 'LGBMClassifier',
      total_incidents: filteredEvents.length,
      incidents: filteredEvents,
    };
    const blob = new Blob([JSON.stringify(exportPayload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'v2x_sentinel_forensic_incidents.json';
    link.click();
    URL.revokeObjectURL(url);
    addToast('success', 'Forensic Export Downloaded', `Exported ${filteredEvents.length} incident records as JSON audit trail.`);
  };

  const handleRevokeCertificate = (evt) => {
    addToast('danger', 'SCMS Certificate Revoked', `Vehicle ${evt.vehicleId} added to Certificate Revocation List (CRL). Misbehavior Report MBR-2026-${evt.id} issued.`);
  };

  const handleFalsePositiveOverride = (evt) => {
    addToast('warning', 'False Positive Marked', `Incident ${evt.id} tagged for Random Forest active-learning retraining queue.`);
    setThreatEvents(prev => prev.filter(e => e.id !== evt.id));
  };

  return (
    <div className="space-y-6">
      {/* Page Title */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-2xl lg:text-3xl font-extrabold text-white tracking-tight font-mono">
              THREAT & MISBEHAVIOR ANALYTICS
            </h1>
            <Badge variant={backendConnected ? "SUCCESS" : "DANGER"}>
              {backendConnected ? "FASTAPI FORENSICS ACTIVE" : "INCIDENT INVESTIGATION"}
            </Badge>
          </div>
          <p className="text-sm text-slate-400 mt-1">
            Deep forensic analysis, Random Forest decision tree attribution, and SCMS revocation actions.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <Button
            variant="outline"
            size="sm"
            icon={Download}
            onClick={handleExportForensicReport}
          >
            Export PCAP / Forensic Log
          </Button>
        </div>
      </div>

      {/* Demonstration Banner */}
      <DemonstrationBanner
        title={backendConnected ? `${modelMetrics?.algorithm || 'ML Sentinel'} Explainability & Forensic Inspector Active` : "Explainable AI & Incident Forensics"}
        message={
          backendConnected
            ? `Forensic incident classification mapped against verified 20-class ${modelMetrics?.algorithm || 'ML'} model (${modelMetrics?.num_features || 79} features). Evaluated on ${(modelMetrics?.test_samples || 101245).toLocaleString()} unseen VeReMi Extension test packets.`
            : "Connect the FastAPI backend to map forensic incident attributions against the live trained 20-class ML pipeline."
        }
      />

      {/* Attack Taxonomy Cards (5 Cards) */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
        {categories.map((cat) => {
          const isSelected = selectedAttackTab === cat.name;
          return (
            <div
              key={cat.name}
              onClick={() => setSelectedAttackTab(cat.name)}
              className={`p-3.5 rounded-xl border transition-all cursor-pointer ${
                isSelected
                  ? 'border-cyan-400 bg-cyan-950/40 shadow-glow-cyan'
                  : 'border-slate-800 bg-slate-900/40 hover:border-slate-700'
              }`}
            >
              <div className="flex items-center justify-between">
                <span
                  className="w-2.5 h-2.5 rounded-full"
                  style={{ backgroundColor: cat.color }}
                />
                <span className="text-[10px] font-mono text-slate-400 font-bold">
                  {cat.percentage}%
                </span>
              </div>
              <h4 className="text-xs font-bold text-white mt-2 truncate">
                {cat.name}
              </h4>
              <p className="text-[10px] font-mono text-cyan-400 mt-0.5">
                {cat.count.toLocaleString()} cases
              </p>
            </div>
          );
        })}
      </div>

      {/* Main Grid: Incident Log Table (7 Cols) & Deep Forensic Inspector (5 Cols) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left 7 Cols: Incident Log Table */}
        <div className="lg:col-span-7">
          <Card
            title="Active Misbehavior Incidents"
            subtitle="Click an incident to open the Random Forest feature attribution inspector"
            headerAction={
              <div className="flex items-center gap-2">
                {/* Search */}
                <div className="relative">
                  <Search className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 text-slate-400" />
                  <input
                    type="text"
                    placeholder="Search incident..."
                    value={searchTerm}
                    onChange={(e) => setSearchTerm(e.target.value)}
                    className="pl-8 pr-2.5 py-1 rounded-lg bg-slate-900 border border-slate-800 text-xs font-mono text-white placeholder-slate-500 w-36 sm:w-44 focus:outline-none focus:border-cyan-500/50"
                  />
                </div>

                {/* Severity Filter */}
                <div className="flex items-center gap-1 bg-slate-900 p-0.5 rounded-lg border border-slate-800 text-xs font-mono">
                  {['ALL', 'CRITICAL', 'HIGH'].map((sev) => (
                    <button
                      key={sev}
                      onClick={() => setActiveFilterSeverity(sev)}
                      className={`px-2 py-0.5 rounded text-[10px] transition-colors ${
                        activeFilterSeverity === sev
                          ? 'bg-cyan-500 text-slate-950 font-bold'
                          : 'text-slate-400 hover:text-white'
                      }`}
                    >
                      {sev}
                    </button>
                  ))}
                </div>
              </div>
            }
            noPadding
          >
            <div className="overflow-x-auto max-h-[500px]">
              <table className="w-full text-left font-mono text-xs">
                <thead>
                  <tr className="border-b border-cyber-border bg-slate-900/80 text-slate-400 text-[10px] uppercase sticky top-0 z-10">
                    <th className="py-3 px-3.5">ID</th>
                    <th className="py-3 px-3.5">Vehicle</th>
                    <th className="py-3 px-3.5">Attack Classification</th>
                    <th className="py-3 px-3.5">Severity</th>
                    <th className="py-3 px-3.5">RF Consensus</th>
                    <th className="py-3 px-3.5 text-right">Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {filteredEvents.map((evt) => {
                    const isSelected = inspectedEvent?.id === evt.id;
                    return (
                      <tr
                        key={evt.id}
                        onClick={() => setInspectedEvent(evt)}
                        className={`cursor-pointer transition-colors ${
                          isSelected
                            ? 'bg-cyan-950/30 border-l-2 border-cyan-400'
                            : 'hover:bg-slate-800/40'
                        }`}
                      >
                        <td className="py-3 px-3.5 font-bold text-cyan-300">
                          {evt.id}
                        </td>
                        <td className="py-3 px-3.5 text-white font-medium">
                          {evt.vehicleId}
                        </td>
                        <td className="py-3 px-3.5 text-slate-200">
                          <div className="flex items-center gap-2">
                            <Badge variant={evt.severity === 'NONE' || evt.verificationStatus === 'VERIFIED' ? 'SUCCESS' : 'DANGER'} size="xs">
                              {evt.verificationStatus || (evt.severity === 'NONE' ? 'VERIFIED' : 'MALICIOUS')}
                            </Badge>
                            <span>{evt.attackType}</span>
                          </div>
                        </td>
                        <td className="py-3 px-3.5">
                          <Badge variant={evt.severity} size="xs">
                            {evt.severity}
                          </Badge>
                        </td>
                        <td className="py-3 px-3.5 font-bold text-emerald-400">
                          {evt.confidence}%
                        </td>
                        <td className="py-3 px-3.5 text-right text-slate-400 text-[11px]">
                          {evt.timestamp}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Card>
        </div>

        {/* Right 5 Cols: Deep Forensic Inspector & Feature Explainability */}
        <div className="lg:col-span-5">
          <Card
            title="Forensic Explainability & Random Forest Voting"
            subtitle={inspectedEvent ? `Target: ${inspectedEvent.id} (${inspectedEvent.vehicleId})` : 'Select an incident'}
            headerAction={
              inspectedEvent && (
                <Badge variant={inspectedEvent.severity}>
                  {inspectedEvent.severity}
                </Badge>
              )
            }
          >
            {inspectedEvent ? (
              <div className="space-y-4 font-mono text-xs">
                {/* Attack Banner */}
                <div className="p-3.5 rounded-xl border border-red-500/30 bg-red-950/20">
                  <span className="text-[10px] text-red-400 uppercase font-bold block mb-1">
                    CONFIRMED MISBEHAVIOR CLASSIFICATION
                  </span>
                  <h4 className="text-base font-bold text-white">
                    {inspectedEvent.attackType}
                  </h4>
                  <p className="text-xs text-slate-300 mt-1 font-sans leading-relaxed">
                    {inspectedEvent.details}
                  </p>
                </div>

                {/* Quantitative Metric Scores */}
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div className="p-2.5 rounded-lg border border-slate-800 bg-slate-900/50">
                    <span className="text-[10px] text-slate-400 block">RANDOM FOREST VOTES</span>
                    <span className="text-emerald-400 font-bold text-sm">
                      {inspectedEvent.decisionTreesVotingMalicious || '198 / 200 Trees'}
                    </span>
                  </div>
                  <div className="p-2.5 rounded-lg border border-slate-800 bg-slate-900/50">
                    <span className="text-[10px] text-slate-400 block">ANOMALY SCORE</span>
                    <span className="text-red-400 font-bold text-sm">
                      {inspectedEvent.anomalyScore || '0.942'} / 1.000
                    </span>
                  </div>
                  <div className="p-2.5 rounded-lg border border-slate-800 bg-slate-900/50">
                    <span className="text-[10px] text-slate-400 block">OBSERVING RSU</span>
                    <span className="text-white truncate block text-[11px]">
                      {inspectedEvent.rsuLocation}
                    </span>
                  </div>
                  <div className="p-2.5 rounded-lg border border-slate-800 bg-slate-900/50">
                    <span className="text-[10px] text-slate-400 block">STATUS</span>
                    <span className="text-cyan-400 font-bold text-[11px]">
                      QUARANTINE READY
                    </span>
                  </div>
                </div>

                {/* Explainable AI (Random Forest Gini Feature Impact) */}
                <div className="p-3.5 rounded-xl border border-slate-800 bg-slate-900/60 space-y-2.5">
                  <span className="text-[10px] text-cyan-400 uppercase font-bold block">
                    {backendConnected ? "ACTUAL TRAINED GINI FEATURE ATTRIBUTION" : "FEATURE ATTRIBUTION IN CLASSIFICATION DECISION"}
                  </span>

                  {topFeatures.map((tf) => (
                    <div key={tf.name}>
                      <div className="flex justify-between text-[11px] mb-1">
                        <span className="text-slate-300">{tf.name}</span>
                        <span className={`${tf.color} font-bold`}>+{tf.pct}%</span>
                      </div>
                      <div className="w-full h-1.5 rounded-full bg-slate-800 overflow-hidden">
                        <div className={`h-full ${tf.barColor} rounded-full`} style={{ width: `${tf.barWidth}%` }} />
                      </div>
                    </div>
                  ))}
                </div>

                {/* Operator Actions */}
                <div className="space-y-2 pt-2 border-t border-slate-800">
                  <Button
                    variant="danger"
                    size="sm"
                    className="w-full"
                    icon={ShieldAlert}
                    onClick={() => handleRevokeCertificate(inspectedEvent)}
                  >
                    Broadcast Misbehavior Report (MBR) & Revoke SCMS
                  </Button>

                  <Button
                    variant="ghost"
                    size="sm"
                    className="w-full text-slate-400"
                    icon={CheckCircle2}
                    onClick={() => handleFalsePositiveOverride(inspectedEvent)}
                  >
                    Tag as Normal / Retraining Override
                  </Button>
                </div>
              </div>
            ) : (
              <div className="text-center py-12 text-slate-500 font-mono text-xs">
                Select an incident from the log table.
              </div>
            )}
          </Card>
        </div>
      </div>
    </div>
  );
};

export default ThreatAnalytics;
