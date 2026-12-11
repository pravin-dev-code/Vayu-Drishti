import { useState } from 'react'
import TrackMap from '../components/TrackMap.jsx'
import { STORMS } from '../data/mock.js'
import { predictFromImage } from '../api.js'

export default function Forecast({ onPredictionSaved }) {
  const s = STORMS.fani

  const [lead, setLead] = useState(4)
  const [file, setFile] = useState(null)
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')

  const run = async () => {
    setBusy(true)
    setError('')
    setResult(null)

    try {
      const data = await predictFromImage(file)

      setResult(data)

      // Refresh Dashboard and Replay history.
      await onPredictionSaved?.()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="grid gap-4 lg:grid-cols-3">
      <section className="lg:col-span-2 rounded-xl bg-white border border-mist p-4">
        <h1 className="text-xl font-bold">Track forecast</h1>

        <div className="h-[420px] my-3">
          <TrackMap actual={s.actual} predicted={s.predicted} upto={lead} />
        </div>

        <label className="text-sm block">
          Lead time: <b>+{(lead - 1) * 6}h</b>

          <input
            type="range"
            min="2"
            max="6"
            value={lead}
            onChange={e => setLead(+e.target.value)}
            className="w-full accent-teal"
          />
        </label>

        <p className="text-xs opacity-70 mt-1">
          Historical demonstration track. The current image model does not
          generate future cyclone trajectories.
        </p>
      </section>

      <section className="rounded-xl bg-white border border-mist p-4 space-y-3">
        <h2 className="font-semibold">Analyse a satellite image</h2>

        <input
          type="file"
          accept="image/*"
          onChange={e => {
            setFile(e.target.files[0])
            setResult(null)
            setError('')
          }}
          className="block w-full text-sm file:mr-3 file:rounded-full file:border-0 file:bg-foam file:px-4 file:py-2"
        />

        <button
          disabled={!file || busy}
          onClick={run}
          className="w-full rounded-full bg-teal text-white py-2 text-sm disabled:opacity-40"
        >
          {busy ? 'Analysing...' : 'Run AI analysis'}
        </button>

        {!file && (
          <p className="text-sm opacity-70">
            Choose an INSAT satellite image to start.
          </p>
        )}

        {error && (
          <div className="rounded-lg bg-red-50 text-red-700 p-3 text-sm">
            Prediction error: {error}
          </div>
        )}

        {result && (
          <div className="rounded-lg bg-foam p-3 text-sm space-y-2">
            <div className="font-display text-xl font-bold">
              {result.cyclone_category}
            </div>

            <div>
              Confidence: {result.category_confidence}%
            </div>

            <div>
              Estimated wind speed: {result.wind_speed_knots} knots
            </div>

            <div>Model: {result.model}</div>

            <div className="text-xs opacity-70">
              {result.forecast_type}
            </div>

            <div className="text-xs text-storm">
              {result.warning}
            </div>

            <div className="text-xs text-green-700 font-medium">
              Prediction saved successfully.
            </div>
          </div>
        )}
      </section>
    </div>
  )
}