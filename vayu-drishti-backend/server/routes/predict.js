import { Router } from 'express'
import multer from 'multer'
import fetch from 'node-fetch'
import FormData from 'form-data'
import fs from 'fs/promises'
import path from 'path'
import crypto from 'crypto'
import { fileURLToPath } from 'url'

const router = Router()

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const UPLOAD_DIR = path.join(__dirname, '..', 'uploads')
const DATA_DIR = path.join(__dirname, '..', 'data')
const HISTORY_FILE = path.join(DATA_DIR, 'predictions.json')

const ML_URL = process.env.ML_SERVICE_URL || 'http://localhost:8000'

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 15 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    if (!file.mimetype.startsWith('image/')) {
      return cb(new Error('Only image files are allowed.'))
    }
    cb(null, true)
  }
})

// Create storage folders and history file if they don't exist.
async function initializeStorage() {
  await fs.mkdir(UPLOAD_DIR, { recursive: true })
  await fs.mkdir(DATA_DIR, { recursive: true })

  try {
    await fs.access(HISTORY_FILE)
  } catch {
    await fs.writeFile(HISTORY_FILE, '[]', 'utf8')
  }
}

async function readHistory() {
  await initializeStorage()
  const content = await fs.readFile(HISTORY_FILE, 'utf8')
  return JSON.parse(content)
}

async function writeHistory(history) {
  await initializeStorage()

  const tempFile = `${HISTORY_FILE}.tmp`
  await fs.writeFile(tempFile, JSON.stringify(history, null, 2), 'utf8')
  await fs.rename(tempFile, HISTORY_FILE)
}

// POST /api/predict
// Upload image, get AI prediction and save the result.
router.post('/', upload.single('image'), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({
      error: 'No image uploaded. Attach it under field name "image".'
    })
  }

  let savedImagePath = null

  try {
    const form = new FormData()

    form.append('image', req.file.buffer, {
      filename: req.file.originalname,
      contentType: req.file.mimetype
    })

    const mlRes = await fetch(`${ML_URL}/predict`, {
      method: 'POST',
      body: form
    })

    if (!mlRes.ok) {
      throw new Error(`ML service returned ${mlRes.status}`)
    }

    const result = await mlRes.json()

    // Save image only after successful AI analysis.
    const id = crypto.randomUUID()
    const extension = ({
      'image/jpeg': '.jpg',
      'image/png': '.png',
      'image/webp': '.webp',
      'image/gif': '.gif',
      'image/bmp': '.bmp'
    })[req.file.mimetype] || '.img'

    const imageName = `${id}${extension}`
    savedImagePath = path.join(UPLOAD_DIR, imageName)

    await fs.writeFile(savedImagePath, req.file.buffer)

    const record = {
      id,
      originalFilename: req.file.originalname,
      imageUrl: `/uploads/${imageName}`,
      cyclone_category: result.cyclone_category,
      category_confidence: result.category_confidence,
      wind_speed_knots: result.wind_speed_knots,
      unit: result.unit || 'knots',
      model: result.model,
      forecast_type: result.forecast_type,
      warning: result.warning,
      analyzedAt: new Date().toISOString()
    }

    const history = await readHistory()
    history.unshift(record)
    await writeHistory(history)

    // Return prediction and saved record details to frontend.
    res.status(200).json(record)

  } catch (err) {
    if (savedImagePath) {
      await fs.unlink(savedImagePath).catch(() => {})
    }

    console.error('Prediction error:', err.message)

    res.status(502).json({
      error: 'AI prediction or history saving failed.',
      details: err.message
    })
  }
})

// GET /api/predict/history
// Retrieve all saved predictions.
router.get('/history', async (_req, res) => {
  try {
    const history = await readHistory()
    res.json(history)
  } catch (err) {
    console.error('History error:', err.message)
    res.status(500).json({ error: 'Could not retrieve prediction history.' })
  }
})

// DELETE /api/predict/history/:id
// Delete a prediction and its uploaded image.
router.delete('/history/:id', async (req, res) => {
  try {
    const history = await readHistory()
    const record = history.find(item => item.id === req.params.id)

    if (!record) {
      return res.status(404).json({ error: 'Prediction not found.' })
    }

    const updatedHistory = history.filter(
      item => item.id !== req.params.id
    )

    await writeHistory(updatedHistory)

    const imageName = path.basename(record.imageUrl || '')
    if (imageName) {
      await fs.unlink(path.join(UPLOAD_DIR, imageName)).catch(() => {})
    }

    res.json({ success: true, message: 'Prediction deleted.' })

  } catch (err) {
    console.error('Delete history error:', err.message)
    res.status(500).json({ error: 'Could not delete prediction.' })
  }
})

export default router