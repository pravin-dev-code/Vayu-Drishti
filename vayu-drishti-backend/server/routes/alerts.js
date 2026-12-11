import { Router } from 'express'
const router = Router()

// In-memory demo store. Swap for a real table once PostgreSQL is wired up.
let alerts = [
  { id: 1, level: 'Red', title: 'Rapid intensification detected', area: 'Bay of Bengal 15°N 86°E', time: '10:40 IST', ack: false },
  { id: 2, level: 'Orange', title: 'Landfall window narrowed to 36 hrs', area: 'Odisha coast', time: '09:15 IST', ack: false },
  { id: 3, level: 'Yellow', title: 'New low-pressure area forming', area: 'Andaman Sea', time: '06:30 IST', ack: false },
]

router.get('/', (_req, res) => res.json(alerts))

router.post('/:id/ack', (req, res) => {
  const id = Number(req.params.id)
  alerts = alerts.map(a => a.id === id ? { ...a, ack: true } : a)
  const found = alerts.find(a => a.id === id)
  if (!found) return res.status(404).json({ error: 'Alert not found' })
  res.json(found)
})

export default router
