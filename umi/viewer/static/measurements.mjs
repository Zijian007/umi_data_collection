import {nearestIndex} from './math.mjs';

export function formatTagDistance(measurement, frameIndex) {
  const distanceMm = measurement?.distance_mm[frameIndex];
  return measurement?.valid[frameIndex] && Number.isFinite(distanceMm) ? distanceMm.toFixed(2) : '—';
}

export function interpolatedTagDistance(measurement, times, frameIndex) {
  if (!measurement?.valid?.length || !measurement.distance_mm?.length || !times?.length) return null;
  if (measurement.valid[frameIndex] && Number.isFinite(measurement.distance_mm[frameIndex])) {
    return measurement.distance_mm[frameIndex];
  }
  let left = frameIndex - 1;
  while (left >= 0 && !(measurement.valid[left] && Number.isFinite(measurement.distance_mm[left]))) left -= 1;
  let right = frameIndex + 1;
  while (right < measurement.valid.length && !(measurement.valid[right] && Number.isFinite(measurement.distance_mm[right]))) right += 1;
  if (left < 0 || right >= measurement.valid.length) return null;
  const dt = times[right] - times[left];
  if (!(dt > 0)) return measurement.distance_mm[left];
  const alpha = (times[frameIndex] - times[left]) / dt;
  return measurement.distance_mm[left] + alpha * (measurement.distance_mm[right] - measurement.distance_mm[left]);
}

export function tagDistanceReadout(recording, frameIndex) {
  const hasMeasurement = Boolean(recording.tag_distance || recording.companion?.tag_distance);
  const primaryDistance = formatTagDistance(recording.tag_distance, frameIndex);
  if (!recording.companion) return {isVisible: hasMeasurement, text: primaryDistance};

  const companion = recording.companion;
  const companionIndex = nearestIndex(companion.times, recording.times[frameIndex]);
  const primaryLabel = recording.primary_arm === 'right' ? '右' : '左';
  const companionLabel = companion.arm === 'right' ? '右' : '左';
  const companionDistance = formatTagDistance(companion.tag_distance, companionIndex);
  return {isVisible: hasMeasurement, text: `${primaryLabel} ${primaryDistance} / ${companionLabel} ${companionDistance}`};
}
