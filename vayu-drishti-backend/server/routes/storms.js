import { Router } from 'express'
const router = Router()

// Replace this with real queries against PostgreSQL/PostGIS.
// Kept as static demo data (IBTrACS-style) so the frontend's Replay page works out of the box.
const STORMS = {
  fani: { name: 'Cyclone Fani (2019)', category: 'Extremely Severe', windKt: 115, pressure: 932, landfall: 'Puri, Odisha',
    actual: [[10.2,86.5],[12.0,85.9],[14.5,85.6],[17.0,85.6],[19.3,85.9],[20.2,86.3]],
    predicted: [[10.2,86.5],[12.1,85.8],[14.7,85.4],[17.4,85.3],[19.9,85.6],[21.0,86.0]] },
  amphan: { name: 'Cyclone Amphan (2020)', category: 'Super Cyclonic', windKt: 130, pressure: 920, landfall: 'Sundarbans, West Bengal',
    actual: [[10.5,86.9],[12.6,86.7],[15.0,86.9],[17.8,87.5],[20.5,88.2],[22.0,88.6]],
    predicted: [[10.5,86.9],[12.8,86.6],[15.3,86.6],[18.2,87.0],[21.0,87.7],[22.6,88.3]] },
}

router.get('/', (_req, res) => res.json(STORMS))
router.get('/:id', (req, res) => {
  const s = STORMS[req.params.id]
  if (!s) return res.status(404).json({ error: 'Unknown storm id' })
  res.json(s)
})

export default router
