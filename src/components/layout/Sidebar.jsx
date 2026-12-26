import React from 'react';
import { NavLink } from 'react-router-dom';
import {
  LayoutDashboard,
  Database,
  BrainCircuit,
  Radio,
  ShieldAlert,
  Crosshair,
  FileCode2,
  Wifi,
  Cpu,
  Layers,
  ChevronRight,
  GitBranch
} from 'lucide-react';
import { useSentinel } from '../../context/SentinelContext';

const NAV_ITEMS = [
  {
    path: '/',
    label: 'Main Dashboard',
    icon: LayoutDashboard,
    badge: 'Overview',
    description: 'SOC overview & metrics'
  },
  {
    path: '/dataset',
    label: 'Dataset Management',
    icon: Database,
    badge: 'VeReMi Ext',
    description: 'VeReMi Extension CSV ingestion'
  },
  {
    path: '/training',
    label: 'Model Training',
    icon: BrainCircuit,
    badge: 'ML Studio',
    description: 'LightGBM & RF evaluation'
  },
  {
    path: '/monitor',
    label: 'Real-Time V2X Monitor',
    icon: Radio,
    badge: 'Live Radar',
    description: 'Kinematic radar & packets'
  },
  {
    path: '/threats',
    label: 'Threat & Attack Analytics',
    icon: ShieldAlert,
    badge: 'Deep Inspect',
    description: 'Misbehavior vectors & SHAP'
  },
  {
    path: '/simulation',
    label: 'Attack Simulation',
    icon: Crosshair,
    badge: 'Sandbox',
    description: 'Inject spoofing & Sybil attacks'
  },
  {
    path: '/architecture',
    label: 'System Architecture',
    icon: FileCode2,
    badge: 'Review Doc',
    description: 'SAE J2735 & Phase 2 roadmap'
  },
];

const Sidebar = ({ isOpen, onClose }) => {
  const { metrics, backendConnected, modelStatus } = useSentinel();
  const engineShort = backendConnected
    ? ((modelStatus?.production_model === 'random_forest' || modelStatus?.algorithm === 'RandomForestClassifier') ? 'RF ENSEMBLE' : 'LGBM ENGINE')
    : 'OFFLINE';

  return (
    <>
      {/* Mobile backdrop */}
      {isOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/70 backdrop-blur-sm lg:hidden"
          onClick={onClose}
        />
      )}

      <aside
        className={`fixed top-0 bottom-0 left-0 z-40 w-72 flex flex-col bg-[#070B14] border-r border-cyber-border transition-transform duration-300 lg:translate-x-0 ${
          isOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        {/* Brand Header */}
        <div className="p-5 border-b border-cyber-border/80 bg-gradient-to-b from-slate-900/60 to-transparent">
          <div className="flex items-center gap-3.5">
            <div
              className="relative flex items-center justify-center w-12 h-12 shrink-0 rounded-xl bg-gradient-to-br from-cyan-500/25 via-slate-900 to-blue-950/70 border border-cyan-400/60 shadow-[0_0_22px_rgba(0,240,255,0.38)]"
              title="V2X SENTINEL Autonomous Vehicle Telemetry"
            >
              <svg
                viewBox="0 0 48 44"
                className="w-10 h-10 overflow-visible"
                fill="none"
                xmlns="http://www.w3.org/2000/svg"
                aria-label="V2X SENTINEL futuristic vehicle logo"
              >
                <defs>
                  <linearGradient id="sidebarCarBody" x1="5" y1="20" x2="43" y2="36" gradientUnits="userSpaceOnUse">
                    <stop offset="0%" stopColor="#0f172a" />
                    <stop offset="55%" stopColor="#162844" />
                    <stop offset="100%" stopColor="#0891b2" stopOpacity="0.55" />
                  </linearGradient>
                  <filter id="sidebarNeonGlow" x="-35%" y="-35%" width="170%" height="170%">
                    <feGaussianBlur stdDeviation="1.3" result="blur" />
                    <feMerge>
                      <feMergeNode in="blur" />
                      <feMergeNode in="SourceGraphic" />
                    </feMerge>
                  </filter>
                </defs>

                {/* Neon-Cyan Wireless V2X Communication Waves */}
                <g filter="url(#sidebarNeonGlow)">
                  <path
                    d="M12.5 11.5C18.8 5.2 29.2 5.2 35.5 11.5"
                    stroke="#00F0FF"
                    strokeWidth="1.8"
                    strokeLinecap="round"
                    opacity="0.72"
                  />
                  <path
                    d="M16.2 14.8C20.5 10.6 27.5 10.6 31.8 14.8"
                    stroke="#22D3EE"
                    strokeWidth="2"
                    strokeLinecap="round"
                    opacity="0.92"
                  />
                  <path
                    d="M19.8 18C22.1 15.8 25.9 15.8 28.2 18"
                    stroke="#A5F3FC"
                    strokeWidth="2.1"
                    strokeLinecap="round"
                  />
                  <circle cx="24" cy="20.4" r="1.5" fill="#00F0FF" />
                </g>

                {/* Futuristic Autonomous Vehicle Silhouette */}
                <path
                  d="M6.2 32.8L5.3 29C5 27.8 5.8 26.6 7 26.4L12.5 25.2L17.8 20.6C19.2 19.5 21 19 22.8 19H29.4C31.5 19 33.4 19.9 34.8 21.4L38.4 25.2L42.2 26.1C43.4 26.4 44.2 27.4 44.2 28.7V31.6C44.2 32.4 43.5 33.1 42.7 33.1H39.6"
                  fill="url(#sidebarCarBody)"
                  stroke="#00F0FF"
                  strokeWidth="1.75"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />

                {/* Illuminated Cockpit Canopy */}
                <path
                  d="M17.2 25L20.1 21.5H29.7L33.4 25H17.2Z"
                  fill="#00F0FF"
                  fillOpacity="0.32"
                  stroke="#67E8F9"
                  strokeWidth="1"
                  strokeLinejoin="round"
                />

                {/* Cyan Chassis Underglow, Headlight & Taillight Streaks */}
                <path d="M17.8 33.1H32.2" stroke="#00F0FF" strokeWidth="1.5" strokeLinecap="round" />
                <path d="M40.5 28.2H43.6" stroke="#A5F3FC" strokeWidth="1.8" strokeLinecap="round" />
                <path d="M5.8 28.5H7.8" stroke="#38BDF8" strokeWidth="1.6" strokeLinecap="round" />

                {/* Futuristic Illuminated Wheels */}
                <circle cx="13.8" cy="33.1" r="3.6" fill="#070B14" stroke="#00F0FF" strokeWidth="1.7" />
                <circle cx="13.8" cy="33.1" r="1.25" fill="#A5F3FC" />
                <circle cx="35.6" cy="33.1" r="3.6" fill="#070B14" stroke="#00F0FF" strokeWidth="1.7" />
                <circle cx="35.6" cy="33.1" r="1.25" fill="#A5F3FC" />
              </svg>
              <div className="absolute -top-1 -right-1 w-2.5 h-2.5 rounded-full bg-cyan-400 animate-ping" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-lg font-extrabold tracking-wider text-white font-mono">
                  V2X <span className="text-cyan-400">SENTINEL</span>
                </h1>
              </div>
              <p className="text-[10px] font-mono tracking-widest text-slate-400 uppercase">
                ML Misbehavior Guard
              </p>
            </div>
          </div>

          <div className="mt-3 flex items-center justify-between px-2.5 py-1.5 rounded-lg bg-slate-900/80 border border-slate-800 text-[11px] font-mono">
            <span className={`flex items-center gap-1.5 ${backendConnected ? 'text-emerald-400' : 'text-amber-400'}`}>
              <span className={`w-2 h-2 rounded-full animate-pulse ${backendConnected ? 'bg-emerald-400' : 'bg-amber-400'}`} />
              {backendConnected ? 'SOC SYSTEM ONLINE' : 'BACKEND OFFLINE'}
            </span>
            <span className="text-cyan-300 font-bold">{engineShort}</span>
          </div>
        </div>

        {/* Navigation Menu */}
        <div className="flex-1 overflow-y-auto px-3 py-4 space-y-1">
          <p className="px-3 text-[10px] font-mono uppercase tracking-wider text-slate-400 mb-2">
            Navigation Modules
          </p>
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.path}
                to={item.path}
                onClick={onClose}
                className={({ isActive }) =>
                  `group flex items-center justify-between px-3 py-2.5 rounded-xl text-sm font-medium transition-all duration-200 ${
                    isActive
                      ? 'bg-gradient-to-r from-cyan-500/15 to-blue-600/10 text-cyan-300 border border-cyan-500/40 shadow-sm shadow-cyan-950'
                      : 'text-slate-300 hover:text-white hover:bg-slate-800/50 hover:border hover:border-slate-700/50 border border-transparent'
                  }`
                }
              >
                {({ isActive }) => (
                  <>
                    <div className="flex items-center gap-3 min-w-0">
                      <div
                        className={`p-1.5 rounded-lg transition-colors ${
                          isActive
                            ? 'bg-cyan-500/20 text-cyan-400'
                            : 'bg-slate-800/80 text-slate-400 group-hover:text-cyan-400 group-hover:bg-cyan-500/10'
                        }`}
                      >
                        <Icon className="w-4 h-4" />
                      </div>
                      <div className="truncate">
                        <span className="block truncate">{item.label}</span>
                        <span className="block text-[10px] text-slate-400 truncate font-mono">
                          {item.description}
                        </span>
                      </div>
                    </div>
                    {item.badge && (
                      <span
                        className={`text-[9px] font-mono px-1.5 py-0.5 rounded uppercase tracking-wider shrink-0 ${
                          isActive
                            ? 'bg-cyan-400/20 text-cyan-300 border border-cyan-400/40'
                            : 'bg-slate-800 text-slate-400'
                        }`}
                      >
                        {item.badge}
                      </span>
                    )}
                  </>
                )}
              </NavLink>
            );
          })}
        </div>

        {/* Bottom Hardware & RF Status Box */}
        <div className="p-3.5 border-t border-cyber-border/80 bg-slate-950/60">
          <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-3 text-xs space-y-2">
            <div className="flex items-center justify-between text-slate-300">
              <span className="flex items-center gap-1.5 font-mono text-[11px]">
                <GitBranch className="w-3.5 h-3.5 text-cyan-400" />
                Random Forest (200T)
              </span>
              <span className="text-[10px] font-mono px-1.5 py-0.2 rounded bg-cyan-950 text-cyan-400 border border-cyan-800">
                ACTIVE
              </span>
            </div>

            <div className="flex items-center justify-between text-[11px] text-slate-400 font-mono">
              <span>Target Benchmark</span>
              <span className="text-white font-semibold">
                VeReMi Extension
              </span>
            </div>

            <div className="flex items-center justify-between text-[11px] text-slate-400 font-mono">
              <span>Edge Inference</span>
              <span className="text-emerald-400 font-semibold">
                {metrics.averageLatencyMs} ms
              </span>
            </div>

            <div className="pt-2 border-t border-slate-800/80 flex items-center justify-between text-[10px] text-slate-400">
              <span>Review: Nov 14, 2026</span>
              <span className="text-cyan-400 font-mono">v1.1.0-rf</span>
            </div>
          </div>
        </div>
      </aside>
    </>
  );
};

export default Sidebar;
