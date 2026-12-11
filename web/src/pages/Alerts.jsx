import { useState } from 'react'
const TONE = { Red: 'bg-storm', Orange: 'bg-saffron text-sea', Yellow: 'bg-yellow-300 text-sea' }
export default function Alerts({ alerts, setAlerts }) {
  const [f, setF] = useState('all')
  const list = alerts.filter(a => f === 'all' || (f === 'open' ? !a.ack : a.ack))
  const ack = id => setAlerts(alerts.map(a => a.id === id ? { ...a, ack: true } : a))
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <h1 className="text-xl font-bold mr-auto">Alerts</h1>
        {[['all', 'All'], ['open', 'Open'], ['done', 'Acknowledged']].map(([k, l]) =>
          <button key={k} onClick={() => setF(k)} className={`rounded-full px-4 py-2 text-sm border ${f === k ? 'bg-sea text-white border-sea' : 'border-sea'}`}>{l}</button>)}
        <button onClick={() => setAlerts(alerts.map(a => ({ ...a, ack: true })))} className="rounded-full bg-teal text-white px-4 py-2 text-sm">Acknowledge all</button>
      </div>
      {list.length === 0 && <div className="rounded-xl bg-white border border-mist p-6 text-center">No alerts in this view. Switch the filter to see the rest.</div>}
      {list.map(a => (
        <article key={a.id} className={`flex flex-wrap items-center gap-3 rounded-xl bg-white border border-mist p-4 ${a.ack ? 'opacity-60' : ''}`}>
          <span className={`${TONE[a.level]} rounded-full px-3 py-1 text-xs font-semibold`}>{a.level}</span>
          <div className="flex-1 min-w-48"><div className="font-semibold">{a.title}</div><div className="text-sm opacity-70">{a.area} · {a.time}</div></div>
          {a.ack ? <span className="text-sm">Acknowledged</span> :
            <button onClick={() => ack(a.id)} className="rounded-full border border-sea px-4 py-2 text-sm hover:bg-foam">Acknowledge</button>}
        </article>))}
    </div>)
}
