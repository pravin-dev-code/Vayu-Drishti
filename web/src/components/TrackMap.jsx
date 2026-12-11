import { MapContainer, TileLayer, Polyline, Polygon, CircleMarker, Popup } from 'react-leaflet'
// Builds a widening uncertainty cone around the predicted track.
function cone(pts) {
  const left = [], right = []
  pts.forEach((p, i) => { const w = 0.05 + i * 0.12; left.push([p[0], p[1] - w]); right.unshift([p[0], p[1] + w]) })
  return [...left, ...right]
}
export default function TrackMap({ actual, predicted, upto }) {
  const pred = predicted.slice(0, upto), act = actual.slice(0, upto)
  return (
    <MapContainer center={[16, 86.5]} zoom={5} scrollWheelZoom>
      <TileLayer attribution="&copy; OpenStreetMap" url="https://tile.openstreetmap.org/{z}/{x}/{y}.png" />
      {pred.length > 1 && <Polygon positions={cone(pred)} pathOptions={{ color: '#f2a33a', fillOpacity: 0.2, weight: 1 }} />}
      {act.length > 1 && <Polyline positions={act} pathOptions={{ color: '#0b2233', weight: 3 }} />}
      {pred.length > 1 && <Polyline positions={pred} pathOptions={{ color: '#d64545', weight: 3, dashArray: '8 6' }} />}
      {pred.map((p, i) => <CircleMarker key={i} center={p} radius={5} pathOptions={{ color: '#d64545' }}>
        <Popup>+{i * 6}h · predicted</Popup></CircleMarker>)}
    </MapContainer>)
}
