/**
 * Multi-frame visual object tracker for confirmation & duplicate prevention.
 */

function computeIoU(boxA, boxB) {
  const x1 = Math.max(boxA[0], boxB[0]);
  const y1 = Math.max(boxA[1], boxB[1]);
  const x2 = Math.min(boxA[2], boxB[2]);
  const y2 = Math.min(boxA[3], boxB[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (inter <= 0) return 0;
  const areaA = Math.max(1, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]));
  const areaB = Math.max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]));
  return inter / (areaA + areaB - inter);
}

function normalizedCentroidDist(boxA, boxB, imgW, imgH) {
  const ax = (boxA[0] + boxA[2]) / 2 / Math.max(imgW, 1);
  const ay = (boxA[1] + boxA[3]) / 2 / Math.max(imgH, 1);
  const bx = (boxB[0] + boxB[2]) / 2 / Math.max(imgW, 1);
  const by = (boxB[1] + boxB[3]) / 2 / Math.max(imgH, 1);
  return Math.hypot(ax - bx, ay - by);
}

export class FrameObjectTracker {
  constructor({ maxMissingFrames = 6 } = {}) {
    this.maxMissingFrames = maxMissingFrames;
    this.reset();
  }

  reset() {
    this.sessionId = `s${Date.now().toString(36)}`;
    this.nextTrackId = 1;
    this.frameIndex = 0;
    this.tracks = [];
  }

  /**
   * Associate current frame detections with tracked objects across consecutive frames.
   * Returns enriched detections (including `trackId`, `trackKey`, `hits`, `registered`).
   */
  update(detections, imgWidth, imgHeight, confirmFrames = 3) {
    this.frameIndex += 1;
    const usedTrackIds = new Set();
    const enriched = [];

    detections.forEach((det) => {
      let bestTrack = null;
      let bestScore = -1;

      this.tracks.forEach((track) => {
        if (usedTrackIds.has(track.id)) return;
        if (track.className !== det.class_name) return;

        const iou = computeIoU(track.bbox, det.bbox);
        const dist = normalizedCentroidDist(track.bbox, det.bbox, imgWidth, imgHeight);
        if (iou >= 0.2 || dist <= 0.18) {
          const score = iou + (1 - dist);
          if (score > bestScore) {
            bestScore = score;
            bestTrack = track;
          }
        }
      });

      if (bestTrack) {
        bestTrack.bbox = det.bbox;
        bestTrack.confidence = det.confidence;
        bestTrack.hits += 1;
        bestTrack.lastSeenFrame = this.frameIndex;
        bestTrack.missed = 0;
      } else {
        const id = this.nextTrackId++;
        bestTrack = {
          id,
          trackKey: `${this.sessionId}:t${id}`,
          className: det.class_name,
          bbox: det.bbox,
          confidence: det.confidence,
          hits: 1,
          lastSeenFrame: this.frameIndex,
          missed: 0,
          registering: false,
          registered: false,
          lastRegisteredFrame: 0,
          reportId: null,
        };
        this.tracks.push(bestTrack);
      }

      usedTrackIds.add(bestTrack.id);
      enriched.push({
        ...det,
        trackId: bestTrack.id,
        trackKey: bestTrack.trackKey,
        hits: bestTrack.hits,
        confirmed: bestTrack.hits >= confirmFrames,
        registered: bestTrack.registered,
        trackRef: bestTrack,
      });
    });

    // Age and prune tracks absent from this frame
    this.tracks = this.tracks.filter((track) => {
      if (!usedTrackIds.has(track.id)) {
        track.missed += 1;
      }
      return track.missed <= this.maxMissingFrames;
    });

    return enriched;
  }
}
