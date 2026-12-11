import 'dotenv/config'
import express from 'express'
import cors from 'cors'
import path from 'path'
import { fileURLToPath } from 'url'

import predictRouter from './routes/predict.js'
import stormsRouter from './routes/storms.js'
import alertsRouter from './routes/alerts.js'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const app = express()

app.use(cors())
app.use(express.json())

// Serve uploaded prediction images.
app.use('/uploads', express.static(path.join(__dirname, 'uploads')))

app.get('/api/health', (_req, res) => {
  res.json({
    ok: true,
    service: 'vayu-drishti-server'
  })
})

app.use('/api/predict', predictRouter)
app.use('/api/storms', stormsRouter)
app.use('/api/alerts', alertsRouter)

const PORT = process.env.PORT || 5000

app.listen(PORT, () => {
  console.log(`Vayu-Drishti API listening on http://localhost:${PORT}`)
})