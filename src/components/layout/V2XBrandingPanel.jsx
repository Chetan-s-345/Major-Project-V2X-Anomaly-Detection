import React from 'react';

const PARTICLES = [
  { left: '14%', bottom: '18%', delay: '0s', color: 'bg-cyan-400' },
  { left: '34%', bottom: '32%', delay: '1.3s', color: 'bg-blue-400' },
  { left: '68%', bottom: '24%', delay: '2.4s', color: 'bg-purple-400' },
  { left: '84%', bottom: '40%', delay: '0.8s', color: 'bg-cyan-300' },
  { left: '48%', bottom: '12%', delay: '3.1s', color: 'bg-sky-400' },
  { left: '22%', bottom: '56%', delay: '1.9s', color: 'bg-purple-400' },
];

const V2XBrandingPanel = () => {
  return (
    <aside
      aria-label="V2X Vehicle Detection Visual Showcase"
      className="hidden min-[1720px]:flex fixed left-72 top-16 bottom-12 z-10 pointer-events-none select-none px-2.5 py-4 animate-v2x-fade-in"
      style={{
        width: 'min(290px, calc((100vw - 288px - 1280px) / 2 + 14px))',
      }}
    >
      <div className="relative w-full h-full rounded-2xl border border-cyan-500/25 bg-gradient-to-b from-[#070D1B]/95 via-[#060B17]/95 to-[#09081A]/95 shadow-[0_0_32px_rgba(0,240,255,0.08)] overflow-hidden flex flex-col justify-between gap-2.5 p-3">
        {/* Subtle Ambient Glows (Cyan, Electric Blue, Subtle Purple) */}
        <div className="absolute -top-12 -left-10 w-36 h-36 rounded-full bg-cyan-500/15 blur-2xl" />
        <div className="absolute top-1/3 -right-10 w-32 h-32 rounded-full bg-blue-600/15 blur-2xl" />
        <div className="absolute -bottom-10 left-1/4 w-36 h-36 rounded-full bg-purple-600/15 blur-2xl" />

        {/* Subtle Circuit-Board Pattern & Digital Grid Overlay */}
        <svg
          className="absolute inset-0 w-full h-full opacity-25"
          viewBox="0 0 220 820"
          fill="none"
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          <defs>
            <pattern id="v2xPanelGrid" width="22" height="22" patternUnits="userSpaceOnUse">
              <path d="M22 0H0V22" stroke="#00F0FF" strokeOpacity="0.16" strokeWidth="0.6" />
            </pattern>
          </defs>
          <rect width="220" height="820" fill="url(#v2xPanelGrid)" />
          {/* Circuit traces */}
          <path d="M18 44H56L72 60H145" stroke="#00F0FF" strokeOpacity="0.45" strokeWidth="0.9" />
          <circle cx="18" cy="44" r="2" fill="#00F0FF" fillOpacity="0.7" />
          <circle cx="145" cy="60" r="2" fill="#38BDF8" fillOpacity="0.7" />

          <path d="M202 180H168L150 198H96" stroke="#8B5CF6" strokeOpacity="0.45" strokeWidth="0.9" />
          <circle cx="202" cy="180" r="2" fill="#8B5CF6" fillOpacity="0.7" />
          <circle cx="96" cy="198" r="2" fill="#00F0FF" fillOpacity="0.7" />

          <path d="M14 430H48L64 414H112" stroke="#2563EB" strokeOpacity="0.45" strokeWidth="0.9" />
          <circle cx="14" cy="430" r="2" fill="#38BDF8" fillOpacity="0.7" />

          <path d="M206 760H154L138 744H74" stroke="#00F0FF" strokeOpacity="0.38" strokeWidth="0.9" />
          <circle cx="206" cy="760" r="2" fill="#00F0FF" fillOpacity="0.65" />
        </svg>

        {/* Floating Digital Particles */}
        <div className="absolute inset-0 overflow-hidden">
          {PARTICLES.map((pt, idx) => (
            <span
              key={idx}
              className={`absolute w-1 h-1 rounded-full ${pt.color} animate-v2x-particle`}
              style={{
                left: pt.left,
                bottom: pt.bottom,
                animationDelay: pt.delay,
              }}
            />
          ))}
        </div>

        {/* TOP SECTION: Glowing V2X Logo & Heading Typography */}
        <div className="relative z-10 flex flex-col items-center text-center pt-2 space-y-2">
          <div className="relative flex items-center justify-center px-3 py-1.5 rounded-xl border border-cyan-400/45 bg-slate-950/80 shadow-[0_0_24px_rgba(0,240,255,0.28)] animate-v2x-neon">
            <span className="text-3xl font-black tracking-[0.18em] font-mono bg-gradient-to-r from-cyan-300 via-sky-400 to-purple-400 bg-clip-text text-transparent">
              V2X
            </span>
          </div>

          <div className="space-y-1">
            <p className="text-[11px] font-mono font-bold tracking-[0.18em] text-cyan-300 uppercase">
              VEHICLE DETECTION
            </p>
            <p className="text-[8.5px] font-mono tracking-normal text-slate-300/85 text-center leading-tight">
              Smarter Roads • Safer Tomorrow
            </p>
          </div>
        </div>

        {/* MIDDLE HERO: Futuristic Sports Car Silhouette + Pulsing V2X Signal Waves */}
        <div className="relative z-10 px-0.5 shrink-0">
          <div className="rounded-xl border border-cyan-500/20 bg-slate-950/65 p-2 backdrop-blur-sm">
            <svg
              viewBox="0 0 180 118"
              className="w-full h-auto overflow-visible"
              fill="none"
              xmlns="http://www.w3.org/2000/svg"
              aria-hidden="true"
            >
              <defs>
                <linearGradient id="heroSportsCar" x1="16" y1="54" x2="164" y2="96" gradientUnits="userSpaceOnUse">
                  <stop offset="0%" stopColor="#0f172a" />
                  <stop offset="55%" stopColor="#172554" />
                  <stop offset="100%" stopColor="#0891b2" stopOpacity="0.65" />
                </linearGradient>
                <linearGradient id="heroWaveGrad" x1="50" y1="10" x2="130" y2="48" gradientUnits="userSpaceOnUse">
                  <stop offset="0%" stopColor="#00F0FF" />
                  <stop offset="50%" stopColor="#38BDF8" />
                  <stop offset="100%" stopColor="#8B5CF6" />
                </linearGradient>
              </defs>

              {/* Pulsing Wireless V2X Signal Waves */}
              <g className="animate-v2x-wave">
                <path d="M52 34C72 14 108 14 128 34" stroke="url(#heroWaveGrad)" strokeWidth="2.2" strokeLinecap="round" opacity="0.7" />
                <path d="M64 43C78 29 102 29 116 43" stroke="#22D3EE" strokeWidth="2.2" strokeLinecap="round" opacity="0.9" />
                <path d="M76 52C84 44 96 44 104 52" stroke="#A5F3FC" strokeWidth="2.4" strokeLinecap="round" />
              </g>
              <circle cx="90" cy="57" r="2.6" fill="#00F0FF" />

              {/* Futuristic Sports Car Silhouette */}
              <path
                d="M18 89L15 79C14.5 75.5 17 72.5 20.5 71.8L44 68L65 56C69.5 53.5 74.5 52.5 79.5 52.5H106C112 52.5 117.5 54.5 122 58.2L135 68.5L156 71.5C161 72.2 164.5 76 164.5 81V87.5C164.5 89.8 162.7 91.5 160.5 91.5H146"
                fill="url(#heroSportsCar)"
                stroke="#00F0FF"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              {/* Aerodynamic Cockpit Canopy */}
              <path
                d="M58 68L70 57.5H108.5L124 68H58Z"
                fill="#00F0FF"
                fillOpacity="0.24"
                stroke="#67E8F9"
                strokeWidth="1.2"
                strokeLinejoin="round"
              />
              {/* Neon Underglow & Headlight/Taillight Blades */}
              <path d="M62 91.5H122" stroke="#00F0FF" strokeWidth="1.8" strokeLinecap="round" />
              <path d="M150 77.5L162 79" stroke="#A5F3FC" strokeWidth="2.2" strokeLinecap="round" />
              <path d="M17.5 78.5L24 78.5" stroke="#8B5CF6" strokeWidth="2.2" strokeLinecap="round" />

              {/* Glowing Alloy Wheels */}
              <circle cx="46" cy="91.5" r="9.5" fill="#070B14" stroke="#00F0FF" strokeWidth="2" />
              <circle cx="46" cy="91.5" r="3.4" fill="#38BDF8" />
              <circle cx="134" cy="91.5" r="9.5" fill="#070B14" stroke="#00F0FF" strokeWidth="2" />
              <circle cx="134" cy="91.5" r="3.4" fill="#38BDF8" />
            </svg>
          </div>
        </div>

        {/* BOTTOM SCENE: Smart City Skyline + Multi-Vehicle Cyber Highway + AI Bounding Boxes */}
        <div className="relative z-10 flex-1 min-h-[260px] rounded-xl border border-blue-500/25 bg-[#050914]/90 overflow-hidden flex flex-col justify-between p-2">
          <div className="flex items-center justify-between text-[8.5px] font-mono text-cyan-300/90 px-0.5 shrink-0">
            <span className="flex items-center gap-1">
              <span className="w-1.5 h-1.5 rounded-full bg-cyan-400 animate-pulse" />
              SMART CORRIDOR
            </span>
            <span className="text-purple-300/80">AI BBOX</span>
          </div>

          <div className="relative flex-1 w-full my-1 min-h-0">
            {/* Subtle Scanning Line Sweep Over Vehicles */}
            <div className="absolute inset-x-0 h-10 bg-gradient-to-b from-transparent via-cyan-400/20 to-transparent border-b border-cyan-400/50 animate-v2x-scan pointer-events-none z-20" />

            <svg
              viewBox="0 0 180 340"
              preserveAspectRatio="none"
              className="w-full h-full block"
              fill="none"
              xmlns="http://www.w3.org/2000/svg"
              aria-hidden="true"
            >
              <defs>
                <linearGradient id="citySky" x1="90" y1="0" x2="90" y2="115" gradientUnits="userSpaceOnUse">
                  <stop offset="0%" stopColor="#1e1b4b" stopOpacity="0.55" />
                  <stop offset="100%" stopColor="#050914" stopOpacity="0.1" />
                </linearGradient>
                <linearGradient id="roadSurface" x1="90" y1="112" x2="90" y2="340" gradientUnits="userSpaceOnUse">
                  <stop offset="0%" stopColor="#0f172a" />
                  <stop offset="100%" stopColor="#030712" />
                </linearGradient>
              </defs>

              <rect x="0" y="0" width="180" height="114" fill="url(#citySky)" />

              {/* Futuristic Smart City Silhouette */}
              <g fill="#0c152b" stroke="#2563EB" strokeOpacity="0.6" strokeWidth="0.9">
                <rect x="4" y="54" width="18" height="58" />
                <rect x="25" y="34" width="18" height="78" />
                <polygon points="46,112 46,44 55,24 64,44 64,112" />
                <rect x="68" y="48" width="16" height="64" />
                <rect x="87" y="20" width="19" height="92" />
                <rect x="109" y="40" width="17" height="72" />
                <polygon points="129,112 129,32 140,16 150,32 150,112" />
                <rect x="153" y="46" width="23" height="66" />
              </g>
              {/* City Neon Window Accents & RSU Tower */}
              <line x1="96" y1="20" x2="96" y2="6" stroke="#00F0FF" strokeWidth="1.2" />
              <circle cx="96" cy="6" r="2.2" fill="#00F0FF" />
              <path d="M90 11C93 8 99 8 102 11" stroke="#22D3EE" strokeWidth="1" strokeLinecap="round" opacity="0.8" />
              <line x1="34" y1="42" x2="34" y2="96" stroke="#00F0FF" strokeOpacity="0.48" strokeDasharray="3 4" />
              <line x1="140" y1="36" x2="140" y2="96" stroke="#8B5CF6" strokeOpacity="0.6" strokeDasharray="3 4" />

              {/* Horizon Neon Line */}
              <line x1="0" y1="112" x2="180" y2="112" stroke="#00F0FF" strokeOpacity="0.6" strokeWidth="1.1" />

              {/* Smart Highway Perspective Corridor */}
              <polygon points="58,112 122,112 178,338 2,338" fill="url(#roadSurface)" stroke="#1D4ED8" strokeWidth="1.2" />
              <line x1="90" y1="114" x2="90" y2="338" stroke="#38BDF8" strokeOpacity="0.6" strokeDasharray="8 7" strokeWidth="1.2" />
              <line x1="74" y1="114" x2="42" y2="338" stroke="#2563EB" strokeOpacity="0.42" strokeDasharray="6 8" strokeWidth="1" />
              <line x1="106" y1="114" x2="138" y2="338" stroke="#2563EB" strokeOpacity="0.42" strokeDasharray="6 8" strokeWidth="1" />

              {/* Detected Vehicle 1 (Far Lane - Electric Blue) + Bounding Box */}
              <g>
                <rect x="64" y="138" width="24" height="16" rx="2.5" fill="#0f172a" stroke="#38BDF8" strokeWidth="1.15" />
                <rect x="68" y="142" width="16" height="5" rx="1" fill="#38BDF8" fillOpacity="0.38" />
                <path d="M60 140V133H67M92 140V133H85M60 152V159H67M92 152V159H85" stroke="#00F0FF" strokeWidth="1.25" />
                <text x="61" y="129" fill="#38BDF8" fontSize="6.5" fontFamily="monospace">VEH-01</text>
              </g>

              {/* Detected Vehicle 2 (Right Lane - Subtle Purple Bounding Box) */}
              <g>
                <rect x="102" y="196" width="35" height="24" rx="3.2" fill="#17153B" stroke="#8B5CF6" strokeWidth="1.35" />
                <rect x="108" y="201" width="23" height="8" rx="1.2" fill="#A78BFA" fillOpacity="0.35" />
                <circle cx="109" cy="217" r="2.4" fill="#A78BFA" />
                <circle cx="130" cy="217" r="2.4" fill="#A78BFA" />
                <path d="M96 201V191H106M143 201V191H133M96 215V225H106M143 215V225H133" stroke="#A78BFA" strokeWidth="1.4" />
                <text x="97" y="187" fill="#C4B5FD" fontSize="7" fontFamily="monospace">ID:0x99C4</text>
              </g>

              {/* Detected Vehicle 3 (Foreground Ego Vehicle - Neon Cyan) + AI Bounding Box */}
              <g>
                <rect x="30" y="266" width="48" height="32" rx="4.5" fill="#0B1930" stroke="#00F0FF" strokeWidth="1.6" />
                <rect x="39" y="272" width="30" height="11" rx="1.6" fill="#00F0FF" fillOpacity="0.35" />
                <circle cx="40" cy="294" r="3.4" fill="#00F0FF" />
                <circle cx="68" cy="294" r="3.4" fill="#00F0FF" />
                <path d="M24 271V260H35M84 271V260H73M24 293V304H35M84 293V304H73" stroke="#00F0FF" strokeWidth="1.7" />
                <text x="25" y="255" fill="#67E8F9" fontSize="7.5" fontFamily="monospace">V2X DET 0.99</text>
              </g>
            </svg>
          </div>

          <div className="flex items-center justify-between text-[8px] font-mono text-slate-400 pt-1 border-t border-slate-800/80 px-0.5 shrink-0">
            <span className="text-cyan-400">IEEE 802.11p</span>
            <span>3 TARGETS</span>
          </div>
        </div>
      </div>
    </aside>
  );
};

export default V2XBrandingPanel;
