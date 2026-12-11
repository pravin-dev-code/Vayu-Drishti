import { useEffect, useState } from 'react'
import TrackMap from '../components/TrackMap.jsx'
import { STORMS } from '../data/mock.js'

export default function Replay({
  history = [],
  historyError = '',
  onDeletePrediction
}) {
  const [id, setId] = useState('fani')
  const [step, setStep] = useState(2)
  const [play, setPlay] = useState(false)

  const s = STORMS[id]
  const max = s.actual.length

  useEffect(() => {
    if (!play) return

    const t = setInterval(() => {
      setStep(v => {
        if (v >= max) {
          setPlay(false)
          return v
        }
        return v + 1
      })
    }, 900)

    return () => clearInterval(t)
  }, [play, max])

  const err = i =>
    Math.round(
      Math.hypot(
        s.actual[i][0] - s.predicted[i][0],
        s.actual[i][1] - s.predicted[i][1]
      ) * 111
    )

  const formatTime = date => new Date(date).toLocaleString()

  return (
    <div className="space-y-6">

      {/* Historical cyclone replay */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-xl font-bold mr-auto">
            Historical cyclone replay
          </h1>

          <select
            value={id}
            onChange={e => {
              setId(e.target.value)
              setStep(2)
              setPlay(false)
            }}
            className="rounded-full border border-sea bg-white px-4 py-2 text-sm"
          >
            {Object.entries(STORMS).map(([k, v]) => (
              <option key={k} value={k}>
                {v.name}
              </option>
            ))}
          </select>

          <button
            onClick={() => {
              setStep(2)
              setPlay(true)
            }}
            className="rounded-full bg-teal text-white px-4 py-2 text-sm"
          >
            Play replay
          </button>

          <button
            onClick={() => setPlay(false)}
            className="rounded-full border border-sea px-4 py-2 text-sm"
          >
            Pause
          </button>

          <button
            onClick={() => {
              setPlay(false)
              setStep(2)
            }}
            className="rounded-full border border-sea px-4 py-2 text-sm"
          >
            Reset
          </button>
        </div>

        <div className="grid gap-4 lg:grid-cols-3">
          <div className="lg:col-span-2 h-[460px] rounded-xl bg-white border border-mist p-3">
            <TrackMap
              actual={s.actual}
              predicted={s.predicted}
              upto={step}
            />
          </div>

          <section className="rounded-xl bg-white border border-mist p-4 text-sm">
            <h2 className="font-semibold mb-2">
              AI vs IMD best-track
            </h2>

            <p>
              Landfall: <b>{s.landfall}</b> · {s.category}
            </p>

            <p className="mb-3">
              Solid line is the best-track record. Dashed line is the
              demonstration prediction.
            </p>

            <table className="w-full">
              <thead>
                <tr className="text-left opacity-70">
                  <th>Lead</th>
                  <th>Error (km)</th>
                </tr>
              </thead>

              <tbody>
                {s.actual.slice(0, step).map((_, i) => (
                  <tr key={i} className="border-t border-mist">
                    <td>+{i * 6}h</td>
                    <td>{err(i)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </div>
      </section>

      {/* AI prediction history */}
      <section className="space-y-4">
        <div>
          <h1 className="text-xl font-bold">
            AI Prediction History
          </h1>

          <p className="text-sm opacity-70">
            Previously analysed satellite images and their saved AI results.
          </p>
        </div>

        {historyError && (
          <div className="rounded-lg bg-red-50 text-red-700 p-3 text-sm">
            Could not load prediction history: {historyError}
          </div>
        )}

        {!historyError && history.length === 0 && (
          <div className="rounded-xl bg-white border border-mist p-8 text-center">
            <h2 className="font-semibold">No predictions available</h2>

            <p className="text-sm opacity-70 mt-2">
              Go to Forecast, upload a satellite image and run AI analysis.
              Your results will appear here.
            </p>
          </div>
        )}

        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {history.map(record => (
            <article
              key={record.id}
              className="rounded-xl bg-white border border-mist overflow-hidden"
            >
              <img
                src={record.imageUrl}
                alt={record.originalFilename || 'Analysed satellite image'}
                className="w-full h-48 object-cover bg-foam"
              />

              <div className="p-4 space-y-2">
                <h2 className="font-bold text-lg">
                  {record.cyclone_category}
                </h2>

                <p className="text-sm">
                  Wind speed: <b>{record.wind_speed_knots} knots</b>
                </p>

                <p className="text-sm">
                  Confidence: <b>{record.category_confidence}%</b>
                </p>

                <p className="text-xs opacity-60 break-all">
                  Image: {record.originalFilename}
                </p>

                <p className="text-xs opacity-60">
                  Analysed: {formatTime(record.analyzedAt)}
                </p>

                <button
                  onClick={async () => {
                    if (window.confirm('Delete this prediction?')) {
                      try {
                        await onDeletePrediction?.(record.id)
                      } catch (err) {
                        alert(err.message)
                      }
                    }
                  }}
                  className="w-full rounded-full border border-red-300 text-red-600 py-2 text-sm hover:bg-red-50"
                >
                  Delete prediction
                </button>
              </div>
            </article>
          ))}
        </div>
      </section>
    </div>
  )
}