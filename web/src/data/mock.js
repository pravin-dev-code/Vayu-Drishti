// Demo data (historical replay). Replace with API responses from your backend.
export const STORMS = {
  fani: { name: 'Cyclone Fani (2019)', category: 'Extremely Severe', windKt: 115, pressure: 932, landfall: 'Puri, Odisha',
    actual: [[10.2,86.5],[12.0,85.9],[14.5,85.6],[17.0,85.6],[19.3,85.9],[20.2,86.3]],
    predicted: [[10.2,86.5],[12.1,85.8],[14.7,85.4],[17.4,85.3],[19.9,85.6],[21.0,86.0]] },
  amphan: { name: 'Cyclone Amphan (2020)', category: 'Super Cyclonic', windKt: 130, pressure: 920, landfall: 'Sundarbans, West Bengal',
    actual: [[10.5,86.9],[12.6,86.7],[15.0,86.9],[17.8,87.5],[20.5,88.2],[22.0,88.6]],
    predicted: [[10.5,86.9],[12.8,86.6],[15.3,86.6],[18.2,87.0],[21.0,87.7],[22.6,88.3]] },
}
export const INTENSITY = [
  { t: '00h', wind: 62, forecast: 64 }, { t: '06h', wind: 75, forecast: 78 }, { t: '12h', wind: 92, forecast: 95 },
  { t: '18h', wind: 110, forecast: 112 }, { t: '24h', wind: 125, forecast: 128 }, { t: '30h', wind: 132, forecast: 138 },
  { t: '36h', wind: null, forecast: 142 }, { t: '42h', wind: null, forecast: 136 }, { t: '48h', wind: null, forecast: 120 } ]
export const ALERTS = [
  { id: 1, level: 'Red', title: 'Rapid intensification detected', area: 'Bay of Bengal 15°N 86°E', time: '10:40 IST', ack: false },
  { id: 2, level: 'Orange', title: 'Landfall window narrowed to 36 hrs', area: 'Odisha coast', time: '09:15 IST', ack: false },
  { id: 3, level: 'Yellow', title: 'New low-pressure area forming', area: 'Andaman Sea', time: '06:30 IST', ack: false },
  { id: 4, level: 'Yellow', title: 'Low-confidence frames excluded (cloud cover)', area: 'INSAT-3D IR', time: '05:05 IST', ack: true } ]
