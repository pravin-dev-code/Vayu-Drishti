const TABS = [['dashboard','Dashboard'],['forecast','Forecast'],['replay','Replay'],['alerts','Alerts']]
export default function Navbar({ page, setPage, live, setLive, open }) {
  return (
    <header className="bg-sea text-white sticky top-0 z-[1000]">
      <div className="mx-auto max-w-7xl flex flex-wrap items-center gap-3 px-4 py-3 md:px-6">
        <div className="font-display text-lg font-bold mr-4">Vayu-Drishti</div>
        <nav className="flex gap-1 flex-1" aria-label="Main">
          {TABS.map(([id, label]) => (
            <button key={id} onClick={() => setPage(id)}
              className={`px-4 py-2 rounded-full text-sm transition ${page === id ? 'bg-saffron text-sea font-semibold' : 'hover:bg-white/10'}`}>
              {label}{id === 'alerts' && open > 0 && <span className="ml-2 rounded-full bg-storm px-2 text-xs text-white">{open}</span>}
            </button>))}
        </nav>
        <button onClick={() => setLive(!live)} aria-pressed={live}
          className="flex items-center gap-2 rounded-full border border-white/30 px-3 py-1.5 text-sm hover:bg-white/10">
          <span className={`h-2 w-2 rounded-full ${live ? 'bg-green-400' : 'bg-gray-400'}`} />{live ? 'Live feed on' : 'Live feed paused'}
        </button>
        <div className="text-sm text-white/70 hidden md:block">IMD Ops · Dr. R. Sharma</div>
      </div>
    </header>)
}
