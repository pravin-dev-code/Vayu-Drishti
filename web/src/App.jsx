import { useEffect, useState } from 'react'
import Navbar from './components/Navbar.jsx'
import Dashboard from './pages/Dashboard.jsx'
import Forecast from './pages/Forecast.jsx'
import Replay from './pages/Replay.jsx'
import Alerts from './pages/Alerts.jsx'
import { ALERTS } from './data/mock.js'
import { getPredictionHistory, deletePrediction } from './api.js'

export default function App() {
  const [page, setPage] = useState('dashboard')
  const [live, setLive] = useState(true)
  const [alerts, setAlerts] = useState(ALERTS)
  const [history, setHistory] = useState([])
  const [historyError, setHistoryError] = useState('')

  const open = alerts.filter(a => !a.ack).length

  const refreshHistory = async () => {
    try {
      const data = await getPredictionHistory()
      setHistory(Array.isArray(data) ? data : [])
      setHistoryError('')
    } catch (err) {
      setHistoryError(err.message)
    }
  }

  useEffect(() => {
    refreshHistory()
  }, [])

  const handlePredictionSaved = async () => {
    await refreshHistory()
  }

  const handleDeletePrediction = async (id) => {
    await deletePrediction(id)
    await refreshHistory()
  }

  return (
    <div className="min-h-screen">
      <Navbar
        page={page}
        setPage={setPage}
        live={live}
        setLive={setLive}
        open={open}
      />

      <main className="mx-auto max-w-7xl p-4 md:p-6">
        {page === 'dashboard' && (
          <Dashboard
            live={live}
            setPage={setPage}
            latestPrediction={history[0] || null}
          />
        )}

        {page === 'forecast' && (
          <Forecast onPredictionSaved={handlePredictionSaved} />
        )}

        {page === 'replay' && (
          <Replay
            history={history}
            historyError={historyError}
            onDeletePrediction={handleDeletePrediction}
          />
        )}

        {page === 'alerts' && (
          <Alerts alerts={alerts} setAlerts={setAlerts} />
        )}
      </main>
    </div>
  )
}