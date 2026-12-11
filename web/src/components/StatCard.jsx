export default function StatCard({ label, value, unit, note, tone = 'bg-white' }) {
  return (
    <div className={`${tone} rounded-xl border border-mist p-4`}>
      <div className="text-sm opacity-70">{label}</div>
      <div className="font-display text-3xl font-bold mt-1">{value}<span className="text-base ml-1 font-medium">{unit}</span></div>
      <div className="text-xs opacity-70 mt-1">{note}</div>
    </div>)
}
