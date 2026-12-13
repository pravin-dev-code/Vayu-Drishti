const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api'

// Analyse an uploaded satellite image.
export async function predictFromImage(file) {
  if (!file) {
    throw new Error('Please select a satellite image.')
  }

  const formData = new FormData()
  formData.append('image', file)

  const response = await fetch(`${API_BASE}/predict`, {
    method: 'POST',
    body: formData,
  })

  const data = await response.json()

  if (!response.ok) {
    throw new Error(data.error || 'Prediction failed.')
  }

  return data
}

// Retrieve all saved AI predictions.
export async function getPredictionHistory() {
  const response = await fetch(`${API_BASE}/predict/history`)
  const data = await response.json()

  if (!response.ok) {
    throw new Error(data.error || 'Could not load prediction history.')
  }

  return data
}

// Delete a saved prediction.
export async function deletePrediction(id) {
  const response = await fetch(`${API_BASE}/predict/history/${id}`, {
    method: 'DELETE',
  })

  const data = await response.json()

  if (!response.ok) {
    throw new Error(data.error || 'Could not delete prediction.')
  }

  return data
}