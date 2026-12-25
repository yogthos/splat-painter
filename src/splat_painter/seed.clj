(ns splat-painter.seed
  "Turn a target image into a field of 2D gaussian splats, applying the style
  controls. The covariance/precision math is splat-painter.gaussian (a port of
  rendering2d.py); here we only choose each splat's mean, covariance, and color
  from the image + controls — the same parameterization the reference optimizer
  learns (means, scale→covariance, color), but set directly from image pixels
  instead of by gradient descent, so the field resembles the picture instantly.

  Each splat is an oriented brushstroke derived from the local image structure
  tensor (splat-painter.structure). Placement is COARSE-TO-FINE (splat-painter.seed
  layered-means): a base layer of large splats that fully COVERS the image (so the
  background can never show through — no gaps), then progressively finer layers added
  only where the wavelet detail map (splat-painter.wavelet) is high, so detail sits on top
  of an unbroken underpainting. There is no cell grid, so no grid facets; Perlin noise
  (splat-painter.noise) warps flat-region strokes and varies their flow so the field never
  reads as a lattice. How much of that noise is the image-INDEPENDENT Perlin field, as
  opposed to the image's own edge-seeded flow and per-seed hashes, is the :swirl dial.

  Controls:
    :count      density / overlap of the layers (Splats slider). Higher = tighter
                overlap = smoother; lower = looser. Floored so coverage holds. default 6000.
    :size       base (coarsest) splat stdev in px; each finer level halves it. default 3.0.
    :stroke     elongation strength, >=0. Larger = longer strokes. default 2.0.
    :detail     0..1 how many fine levels are added and how far they reach. 0 = base
                layer only (flat); 1 = up to 4 levels of accumulating detail. default 0.6.
    :variation  0..1 Perlin flat-region position warp + per-stroke size/tone jitter.
                0 = none. default 0.5.
    :swirl      0..1 how much of the placement noise is the image-INDEPENDENT Perlin
                field: 1 = the flat-region flow swirl + coherent position warp (the
                painterly default), 0 = orientation from the edge-seeded flow alone and
                a per-seed hashed warp, so the lattice is still broken but nothing drifts
                the photo's structure around. default 1.0.
    :opacity    per-splat alpha 0..1, passed through into the returned field.
                default 0.9.
    :contrast   0.5..2.0 per-channel contrast about 0.5. 1.0 = no change.
    :background additive base; a number (gray) or [r g b]; defaults to black

  An image is {:height :width :pixels (flat H*W*3 double-array 0..1) :channels 3}.
  If it carries precomputed :structure, :detail, and :blur they are reused so
  live slider drags stay fast."
  (:require [splat-painter.gaussian :as gauss]
            [splat-painter.structure :as structure]
            [splat-painter.wavelet :as wavelet]
            [splat-painter.noise :as noise]
            [splat-painter.par :as par]))

;; Baseline elongation floor: even a flat region (coherence 0) elongates a little so
;; the field reads as brushwork, but keep it modest — too much makes flat areas a
;; thin directional hatch instead of painterly dabs.
(def ^:private min-coh 0.28)

;; THIN-FEATURE admission gain. The placement maps are edge/detail-ENERGY,
;; normalized — they light a thin feature's BOUNDARY and miss its INTERIOR, so
;; the fine tier never fills the gap a fat base stroke leaves down a finger's
;; middle, nor the dark core of a letter stroke on white. |lum(bilateral) -
;; lum(dominant-blur)| is that interior signal in either polarity (the bilateral
;; stays on the feature's own side, the brush-sized dominant blur is pulled toward
;; the surrounding ground); this scales it into the dithered admission probability.
;; Scale-matched to liner strokes so it fills the feature at its own width.
;; Mirrored as the THIN_GAIN const in the generation shader (gen.clj); keep them
;; equal.
(def thin-gain 8.0)

;; deterministic per-stroke pseudo-random helpers

(defn- hash01
  "Cheap deterministic per-stroke random in [0,1) from integerish coords + salt."
  [a b salt]
  (let [h (mod (+ (* (long a) 73856093) (* (long b) 19349663) (* (long salt) 83492791))
                4294967296)]
    (/ (double h) 4294967296.0)))

(defn- wang32
  "Wang avalanche hash over 32-bit values (exact mod-2^32 arithmetic — the GPU
   mirrors it in uint32). hash01's LINEAR mix is fine for jitter but as a POSITION
   generator frac(i·A) is a rank-1 lattice: the points fall on straight lines
   (Marsaglia hyperplanes) — worse stripes than any grid."
  [v]
  (let [v (mod (bit-xor (bit-xor (long v) 61) (bit-shift-right (long v) 16)) 4294967296)
        v (mod (* v 9) 4294967296)
        v (bit-xor v (bit-shift-right v 4))
        v (mod (* v 668265261) 4294967296)
        v (bit-xor v (bit-shift-right v 15))]
    (mod v 4294967296)))

(defn- poshash
  "Avalanche-hashed position component in [0,1) from candidate index + level + salt.
   Only the TOP 23 hash bits are used so the value is exactly representable in both
   float32 (GPU) and double (CPU) — full 32-bit fractions rounded differently in the
   GPU's float conversion and broke exact CPU/GPU count parity."
  [n lvl salt]
  (/ (double (bit-shift-right
               (wang32 (bit-xor (wang32 (+ (* (long n) 2) (long lvl)))
                                (mod (* (long salt) 2654435769) 4294967296)))
               9))
     8388608.0))

(defn warp-noise
  "One axis of the flat-region position warp, in [0,1) — THE SPEC the GPU mirrors.
   At Swirl 1 it is the Perlin field at (fx,fy): neighbouring seeds share a drift
   direction, which is what makes the warp read as brushwork rather than as jitter. At
   Swirl 0 it is the seed's own avalanche hash — same envelope, but neighbours move
   independently, so the warp still breaks the level lattice (its actual job) without
   carrying a silhouette with it. The dial matters most at large strokes: the amplitude
   aw = warp·(1−D)·ssz grows with Size while the Perlin wavelength (~17px at the 0.06
   frequency below) does not, so the coherent displacement map folds and the painting
   melts around weak edges. hash01 would NOT do here — as a position generator its linear
   mix lays points on Marsaglia lines (see poshash)."
  [swirl i lvl salt fx fy]
  (let [s (double swirl)]
    (+ (* s (noise/noise2 fx fy))
       (* (- 1.0 s) (poshash i lvl salt)))))

(defn- blend-angle
  "Undirected-orientation blend between t1 and t2 weighted by w.
   0 = all t1, 1 = all t2. Works in the double-angle representation (2θ)
   so π-edge (0≡π) is handled smoothly."
  [t1 t2 w]
  (let [bx (+ (* (- 1.0 w) (Math/cos (* 2.0 t1))) (* w (Math/cos (* 2.0 t2))))
        by (+ (* (- 1.0 w) (Math/sin (* 2.0 t1))) (* w (Math/sin (* 2.0 t2))))]
    (* 0.5 (Math/atan2 by bx))))

;; coarse-to-fine layered placement

;; the fragment shader brute-force loops over every splat per pixel, so the field must
;; stay under its MAX_SPLATS (16384). When small strokes would exceed that, scale ALL
;; stroke sizes UP so the whole image stays covered — NEVER truncate (that would drop
;; whole rows / cut off the bottom of the image).
;; hard ceiling = the shader's MAX_SPLATS. The Splats control sets the working budget up to
;; this; more splats = smaller strokes = more preserved detail (a detailed oil painting) at a
;; higher render cost, fewer = larger strokes = looser/abstract and faster.
(def ^:private splat-budget 600000)

(defn- detail-fraction
  "Fraction of the map array under `key` (:detail aggregate or :sharp fine-band)
   at/above the normalized threshold t∈[0,1]. Used to estimate how many splats each
   fine level will place (so the budget can scale them)."
  [dmap key t]
  (let [^doubles d (or (get dmap key) (:detail dmap))
        dmax (double (max 1e-9 (:dmax dmap)))
        n    (alength d)
        thr  (* (double t) dmax)]
    (if (zero? n)
      0.0
      (loop [i 0 c 0]
        (if (>= i n)
          (/ (double c) (double n))
          (recur (inc i) (if (>= (aget d i) thr) (inc c) c)))))))

(defn- mean-inv-m2
  "E[1/m²] over the ABSOLUTE subject map, where m(x) = 1+(b−1)·(1−s(x)) is the
   bokeh-adaptive Broad multiplier (mirrors layered-means' mloc). The base
   level's budget term: candidates thin by (bmin/m)² as their strokes grow ×m,
   so the cost integrates the thinning."
  [dmap b]
  (let [^doubles d (or (:subject dmap) (:detail dmap))
        n    (alength d)]
    (if (zero? n)
      1.0
      (loop [i 0 acc 0.0]
        (if (>= i n)
          (/ acc (double n))
          (let [s (min 1.0 (aget d i))
                m (+ 1.0 (* (- (double b) 1.0) (- 1.0 s)))]
            (recur (inc i) (+ acc (/ 1.0 (* m m))))))))))

;; Fine-level seeds don't place one dab — they trace a BRUSH STROKE: a chain of
;; gaussian segments stepped along the orientation field. Stroke behaviour is
;; SCALE-RELATIVE (the coarse-to-fine pass adjusts its parameters to the scale it
;; is painting at): the broadest detail level lays long, freely-curving strokes;
;; each finer level makes shorter, straighter, more precise marks — and the two
;; finest levels read the SHARP fine-band detail map (wavelet/sharp-at), so they
;; land on (and preserve) text/eye-scale structure the smoothed aggregate blurs.
(defn- seg-count
  "segments per stroke at placement level — the FALLBACK table for NON-liner
   levels (broad/mid at large Size, where the chains are coverage strokes, not
   thin contour liners). LINER levels (nominal size < 3.5px, lvl≥2) override this
   via layer-params' segs-of with a span-targeted count (up to 32), so a small-σ
   level traces one long continuous line instead of the short stitched dashes this
   3-8 table lays down (the contour thatch). Budget-invariant: seed spacing scales
   with √segs, so the same segment count is arranged into fewer, longer strokes."
  [lvl]
  (let [l (long lvl)] (cond (zero? l) 1 (== l 1) 6 (== l 2) 4 (== l 3) 3 :else 8)))
(defn- step-frac
  "step length as a fraction of the level stdev. Fine liner strokes step ~0.9σ —
   close enough that the segment gaussians fuse into a smooth continuous rod, far
   enough that 8 segments span a real line along the edge."
  [lvl]
  (let [l (long lvl)] (cond (== l 1) 1.1 (== l 2) 0.9 (== l 3) 0.75 (== l 4) 0.9 (== l 5) 0.85 :else 0.8)))
(defn- bend-frac
  "How much of the Curvature Perlin bend this level keeps. The LINER tier (lvl≥4)
   keeps NONE: Perlin gives large/medium strokes their natural brush-vector
   variation, but fine strokes exist to follow the original detail exactly —
   any noise wobble at that scale reads as jaggedness, not character."
  [lvl]
  (let [l (long lvl)] (cond (== l 1) 1.0 (== l 2) 0.55 (== l 3) 0.3 :else 0.0)))
(defn- tier-mul
  "Per-tier size multiplier from [broad mid fine], keyed on the level's ROLE not its
   index. Coverage levels (0-1) take Broad (applied via bmul at emission, so smul
   returns 1.0 for them). Detail levels (lvl>=2) split by their RANK among the detail
   levels: the coarsest detail level (rank 0) carries BOTH Mid and Fine (Mid*Fine) so
   neither dial is a no-op at the default 3-level ladder (where it is the only detail
   level that admits); finer detail levels (rank>=1) take Fine. The OLD index key
   handed muls[2] to lvl>=4, which the monotone ladder never reaches — Fine was dead.
   `rank` is the 0-based position among detail levels (lvl 2 = rank 0)."
  [muls rank]
  (double (if (zero? (long rank))
            (* (nth muls 1) (nth muls 2))
            (nth muls 2))))

;; feature-following tracer tunables (mirror the GLSL literals in gen.clj)
;; Stroke length is guided by the FEATURE, not a count: a trace stops where the ridge
;; dies or the tangent bends (a corner). These are the geometric/colour thresholds.
(def ^:private max-segs 32)        ; the geometry-shader vertex cap; detail levels run to it and let geometry decide
(def ^:private expected-segs 4)
;; ^ the MEAN traced length of a feature-following stroke, and the single constant
;; that now sets BOTH the fine tier's seed spacing and its budget term — they have to
;; agree or the budget scale and the real splat count diverge. It is a measurement,
;; not a preference: once the tracer stops at the feature boundary, chains are short,
;; and spacing derived from the old nominal count (32, via the segs cap) left the fine
;; tier at ~9.9k seeds when it needs ~35k. Swept 10/6/4 against the render: 10 (sp
;; 8.70, nx 13866) stays soft, 6 (sp 6.74, nx 23110) is intermediate, 4 (sp 5.50, nx
;; 34664) is where the camera strap, the phone edge and the lips come back. Re-measure
;; this if the stop rules change — it is the mean stroke length they produce.
(def ^:private mid-yield 1.8)
;; ^ the MEAN splats emitted per MID-tier candidate (2 <= lvl < broad-end), for the budget's
;; det-demand term ONLY — expected-segs (4) above still drives seed spacing + the k-of term,
;; the way band-trace carries the band's measured length beside band-segs. expected-segs is
;; the NOMINAL traced length of a stroke; the tier paints far fewer per candidate, because
;; survival is partial (a candidate emits only if its wavelet detail clears the dithered
;; threshold) and surviving strokes die short at corners. Measured by counting emitted
;; segments out of layered-means against the full candidate pool (cand-thin 1, so the ratio
;; is yield itself): DSC_8428 ~1.3 (512px 1.12, 1024px 1.28), coyote ~1.9 (512 1.90, 1024
;; 1.66), crow 0.80 — budget-invariant across 36k-600k. The ~0.8-2.0 spread is image texture
;; (survival), which one constant cannot fold out. 1.8 is the LOWEST value that still holds
;; the count=1000 ≤1500 guard (survivor-count-tracks-budget): at 1.5 the detail cap stops
;; firing at the low end and Splats=1000 emits 1670, so the slider stops tracking the count.
;; So 1.8, not the 1.3 the photos average: it leans high to keep the Splats slider honest at
;; the low end, at the cost of a smoother image spending a little under budget. On DSC_8428
;; 512px that lifts budget spend 52%→68% (cand-thin saturates to 1 there, so 1.5/1.8 are
;; identical at that size) and fine-detail coverage 79.2%→98.6%. Charging the old
;; expected-segs (4) over-stated demand ~2-3x and cand-thin sat near 0.24.
(def ^:private fine-yield 1.0)
;; ^ the same term for the FINE tier (lvl >= broad-end), which sits on the min-phys floor and
;; yields consistently LESS per candidate than the mid rungs above it — it is where survival
;; is thinnest and chains die shortest. Measured per level by tagging every emitted segment
;; with the level that made it (`-M:yield`, exact — the old sigma-bucketing could not separate
;; the finest rung from the band, which lands within 0.1 of it), 1024px, Size 20.48, Detail 1.0:
;;               DSC_8428  coyote  crow  street  portrait
;;   fine σ1.40      0.83    0.85  0.53    1.43      1.07   → mean 0.94
;;   mid  σ2.56      1.05    1.43  0.83    2.20      1.66
;;   mid  σ5.12      0.67    2.00  0.45    1.68      0.83   → mid mean ~1.28
;; Budget-invariant (DSC_8428 fine reads 0.83/0.84/0.83 at 72k/200k/550k), and below the mid
;; tier on every image (~78% of it). Charging both tiers 1.8 therefore thinned the fine tier
;; to about half the density its own slice had already paid for: fine-thin = fine-slice /
;; fine-demand, so the over-charge comes straight back out of the pool the tier gets to place.
;; 1.0 rather than the 0.94 mean, on the same lean-high principle as mid-yield.
;;
;; The residual spread (0.53-1.43 across photos, and 0.06 on the low-contrast ladder fixture
;; vs 11 on the full-contrast dense one) is image texture, and no single constant folds it
;; out — that is the open-loop limit splat-painter-zig records, and what a measured per-image
;; calibration would fix. What one constant CAN carry is the systematic tier difference,
;; which is what this is.
(def ^:private edge-floor 0.10)    ; ridge-alive stop: the edge is dead below this, the feature has ended
(def ^:private bend-cos 0.90)      ; bend-break: |dot(field-dir, prev-step)| below this (~26°/step) is a corner
(def ^:private runaway 0.60)       ; chroma BACKSTOP only: the stroke has wandered into a foreign colour region

(defn- level-alpha
  "Paint translucency by PHYSICAL stroke size — progressive refinement: broad layers
   are opaque coverage, mid layers glaze so detail builds on the underpainting rather
   than scratching over it.

   There used to be a third, near-opaque arm below dab-max (1.2) for the DAB tier.
   min-phys floors every emitted stroke at 1.4, so it was unreachable by construction
   — and the GLSL twin had drifted to keying it at 2.5, which DID reach: every fine
   stroke between 1.4 and 2.5 painted at 0.95 on the GPU against 0.85 on the CPU
   (splat-painter-b1d). Two arms, one threshold, both paths agreeing."
  [lvl ssz]
  (if (<= (long lvl) 1)
    1.0                          ; coverage tiers always fully opaque, by role
    (if (>= (double ssz) 8.0) 1.0 0.85)))

(defn- level-map-kind
  "Which placement map a level reads, matched to the scale it paints — keyed on
   PHYSICAL size, not the level index. Index-keyed, a ladder that ends at level 2-3
   never reached the :else branch, so the :sharp fine-band map — the one built to find
   eye/text-scale structure — was NEVER CONSULTED and the finest tier placed off the
   dimmer :mid band. Measured: the fine tier then put ~0 strokes on the face, so all
   face detail came from the 4px broad tier and no amount of fine-tier tuning changed
   anything."
  [lvl ssz]
  (if (<= (long lvl) 1)
    :detail                     ; coverage tiers always place off the aggregate map
    (let [v (double ssz)] (if (>= v 3.5) :mid :sharp))))
(defn- raw-floor
  "Colour-rawness floor by PHYSICAL stroke size: a small stroke must paint faithful
   colour — a half-blur blend at feature scale just softens the feature it exists to
   keep. Keyed on size, NOT the level index: once the monotone ladder ends at level
   2-3 the index-keyed form handed the FINEST strokes mid-tier averaged colour
   (t capped at 0.7 — 30% blur at exactly the scale that wants fidelity), which is
   why small details read as unclear.

   Call this with the PER-STROKE size (cssz — after the szf jitter and the near-edge
   shrink), never the level's nominal ssz. The GS keys its mirror on ssz2, which is
   the per-stroke size, so passing the nominal one put the two paths in different
   buckets of the 1.5/3.5/8.0 ladder for the same stroke and they painted measurably
   different colour. That is why the value is no longer carried on the level map."
  [lvl ssz]
  (if (<= (long lvl) 1)
    0.0                          ; coverage tiers: faithful colour, by role
     (let [v (double ssz)]
       (cond (>= v 8.0) 0.0 (>= v 3.5) 0.45 (>= v 1.5) 0.7 :else 0.85))))
(defn- density-scaled-traw
  "Scale a detail stroke's raw-fidelity floor by the FINEST wavelet band (`sharp-at`,
   0..1). At feature scale (a ~1.4px stroke, traw 0.85) 85% of the colour is a single
   RAW sample; where features crowd (sharp-at high) that one sample lands on a shadow /
   lip line 3-5px from the next feature and paints a foreign dark mark (the band above
   the upper lip). Trust the bilateral (region) colour more there. An isolated crisp
   feature (sharp-at low) keeps full raw fidelity. Coverage tiers (lvl 0-1) are never
   scaled — they paint faithful colour by role. GLSL mirror: gen.clj emitSplat block
   (`if (lvl >= 2) traw *= 1.0 - 0.7 * sharpAt(cx, cy);`)."
  [lvl traw sharp-at]
  (if (<= (long lvl) 1)
    traw
    (let [dens (double sharp-at)]
      (* (double traw) (- 1.0 (* 0.7 dens))))))
(defn- coverage-att
  "Size attenuation for a COVERAGE-tier stroke's raw-specificity weight. A brush
   much larger than the detail it crosses must not stamp a single raw pixel across
   its whole footprint — a 20px base daub centred on a 3px letter stroke smeared a
   dark cloud over the paper. Full weight up to 6px nominal, zero by 12px, where the
   dominant (heavy) blur is the correct colour source by construction. Mirrors the
   GLSL smoothstep(6, 12, ssz * szf) in gen.clj."
  [nominal-size]
  (let [u (max 0.0 (min 1.0 (/ (- (double nominal-size) 6.0) 6.0)))
        s (* u u (- 3.0 (* 2.0 u)))]
    (- 1.0 s)))

(defn- spec-cap
  "Ceiling on colour SPECIFICITY (the blur→raw blend t) by PHYSICAL stroke size —
   progressive colour refinement: a fat brush cannot place a pixel-specific highlight,
   so broad layers stay AVERAGED and full specificity arrives only at feature scale.
   Size-keyed for the same reason as raw-floor: index-keyed, the finest surviving
   level was capped at 0.7 and painted 30% blur.

   The coverage constant is 0.60, not the 0.35 it was: emitSplat ALREADY damps
   specificity by stroke size (tcap2 = min(tcap, 0.3+0.7·min(1,3/csz))), which is
   what actually keeps a fat brush from stamping a pixel-specific mark — 0.43 at
   16px, 0.37 at 30px. A flat 0.35 on top of that over-restricted MID-SIZE coverage
   strokes, which is where thin features live: at 0.35 the base painted >=65%
   blurred colour, and the blur it samples (dominant-blur at heavy-radius, ~12px on
   a 1024 frame) is comparable to a finger's WIDTH, so near the boundary the
   dominant tone flips to background and eats holes in the feature. Measured on
   A7A01535 at Size 7.5: finger holes 413 -> 293, nose-shadow |d| 9.23 -> 8.85,
   whole-image |d| 6.44 -> 6.26. Text (collapse-watch) is a wash: inter-letter gap
   ink 5.21 -> 5.40, letter ink held 54.28 -> 53.69."
  [lvl ssz]
  (if (<= (long lvl) 1)
    0.60                         ; coverage tiers: averaged colour, by role
    (let [v (double ssz)]
      (cond (>= v 8.0) 0.35 (>= v 3.5) 0.7 :else 1.0))))
;; The PHYSICAL stroke stdev below which a level reads as a drawn LINE and earns liner
;; discipline (gentle ridge snap, direction momentum, line-hold, impasto body). A named
;; constant so the Clojure and the GLSL twin stay pinned to one value (the GS uses the
;; literal 3.5 in `bool liner`, `aw` and `body`).
(def ^:private liner-threshold 3.5)
(defn liner-scale?
  "lvl<2 (base/broad coverage) is never a liner; otherwise a level is liner-scale iff
   its PHYSICAL stdev is below `liner-threshold` (boundary exclusive). Keys on physical
   size, not the level index — which level paints fine detail depends on the sliders."
  [lvl ssz]
  (and (>= (long lvl) 2) (< (double ssz) liner-threshold)))

(defn- stroke-len-frac
  "The Stroke slider as stroke LENGTH: scales the chain step. 2.5 (default) = 1.0."
  [stroke]
  (+ 0.4 (* 0.24 (double stroke))))

;; the EDGE-BAND tier
;; A tier that OWNS the silhouette band, laid OVER the coverage tiers. It is NOT part
;; of the coarse→fine ladder: it is placed by the raw EDGE channel, born strongly
;; elongated ALONG the edge (thin ACROSS it), and pushed CLEAR of the ridge onto one
;; side, so it restates a boundary with that side's OWN colour instead of straddling it.
;;
;; Why a separate tier at all (spec-coat-edge-fuzz — twelve measured rejections):
;; a stroke straddling a soft silhouette carries ONE colour across a body that spans
;; the whole ramp, so it paints the ramp's MID value on the dark side. Level 1 alone
;; lifts the outward band +49.6 luma at coat-likeness 1.11. Shrinking those strokes,
;; suppressing them, clipping their reach and densifying the fine tier were all
;; measured WORSE — suppression just hands coverage to level 0, which reaches further.
;; This tier differs in KIND on four counts, each one answering a rejected attempt:
;;   • placed off :edge, not :sharp — the edge channel LOCALIZES the silhouette (it
;;     peaks on the ridge and dies in flat ground), so a threshold on it seeds strokes
;;     on the boundary itself rather than across whatever is textured nearby. NOT
;;     because the sharp band is weak there: it is not — sharp-at saturates on a soft
;;     ramp (pinned in edge-band-tier-places-off-the-raw-edge-channel), so absence is
;;     not what made a denser :sharp tier measure worse;
;;   • it always takes a SIDE, including on a soft ramp where the liner tier gives up;
;;   • the side push is ≥ its own 2σ across, so it cannot straddle what it restates;
;;   • born at a fixed elongation, not the coherence-derived one, so the thinness is
;;     a property of the tier rather than of the local tensor.
;;
;; MEASURED (1024×1024 portrait, Size 6 / tiers 0.4 / Detail 1 / 600k / Stroke 1.5 /
;; Contrast 1 / Hardness 2.5), band tier off vs on, everything else identical:
;;   outward band bleed   +7.35 -> +5.13 luma   (-30%)
;;   whole-image delta    -0.56 -> -0.31        (inside the ±0.3 tolerance)
;;   coat-likeness         0.13 ->  0.10
;;   emitted splats     418,997 -> 534,594      (cap 786,432; budget 600,000)
;; By ring, outward from the silhouette: 1px -3%, 2px 28%, 3px 52%, 4px 49%, 5px 35%,
;; 6px 24%, then ~0 past 7px. The tier cuts the bleed roughly in half exactly where it
;; reaches, and the residual is dominated by two things it does NOT address: the first
;; pixel out (its push starts at ~1.2px, clear of its own 2σ) and the far field past
;; 7px, which is the BASE tier's own reach (σ 7.2 ⇒ a 25px quad), not a band artifact.
;; This is the first of thirteen attempts on this artifact to move the metric the RIGHT
;; way; the twelve rejected ones are tabulated in .dirge/spec-coat-edge-fuzz.md.
(def ^:private band-th 0.15)          ; edge strength a band seed needs (raw :edge, unnormalized)
(def ^:private band-se 2.6)           ; forced elongation: sx = s0·se, sy = s0/se (NOT coherence-derived)
(def ^:private band-sideo 0.7)        ; side push in units of ssz, jittered ×0.6–3.15 per seed (see soff). Was 1.4;
                                      ; measured overshoot — above ~0.7 dark lines rise sharply with no sharpness gain
                                      ; (the band's dark-line stacking is coupled to this push; see band-dark-lines test)
(def ^:private band-ssz-max 1.6)      ; the band paints a LINE; above this it would read as a daub
;; finest-rung stdev at which the tier reaches FULL density (see band-level's fade).
;; band-ssz-max, because that is exactly where the band stops being squeezed by the
;; ladder: its own stdev is max(1, min(band-ssz-max, finest)), so below this the tier is
;; fully itself and has no reason to be held back, and above it the band is still wearing
;; the ladder's size. Not a tuned number — the range over which the geometry is partial
;; is the range over which the density should be. Nothing at or below it moves, which
;; covers every default-ish render (finest lands on the 1.4 min-phys floor).
(def ^:private band-fade-to band-ssz-max)
(def ^:private band-lvl 7)            ; outside the ladder's 0..6, so poshash streams can never collide
(def ^:private band-share 0.25)       ; hard ceiling on the band tier's slice of the working budget
;; The Cut-in dial scales this tier's density. Measured sweep on the test portrait
;; (outward band delta): 0.0 +7.28, 0.5 +5.56, 1.0 +5.39, 2.0 +5.39. It SATURATES at
;; about 1.0 — doubling to 2.0 spends another ~220k candidates for nothing, because the
;; residual sits where band strokes do not reach at all (the first pixel out, and the
;; far field past 7px, which is the base tier's own 25px reach) rather than where they
;; reach too thinly. Do not chase this artifact with more band density; the slider is
;; capped at 1.5 for the same reason.
(def ^:private band-ovl 0.45)
;; ^ seed spacing coefficient, sp = band-ovl·√band-segs·ssz. Deliberately far tighter
;; than the ladder's 0.7–1.25: a band seed only survives on the ridge, which is a
;; ~2px-wide sliver of the image, so image-wide spacing that looks dense is sparse
;; ALONG a contour. Measured at 1.1 (sp 5.33px): the tier covered 18.2% of the outward
;; band and 33% of its worst 1–3px zone, and cut the bleed there by only 16–19% —
;; the mechanism worked wherever it landed and mostly did not land. At 0.45 the
;; nx-cap below binds instead, so band-share is what actually sets the density.
(def ^:private band-segs 12)
;; ^ the band tier's NOMINAL traced length, governing its SEED SPACING and the nx CAP's
;; nominal model (band-share·budget is the density ceiling — see nx-cap below; the cap
;; keys on the realized :band-ppc instead whenever that is larger). NOT the charged demand:
;; that uses the measured paint per candidate (fallback band-trace), which is far shorter. It is NOT
;; expected-segs either: that 4 was measured for :sharp-placed strokes, which stop as soon
;; as the fine-band ridge dies. A band stroke follows a SILHOUETTE, nominally long and
;; smooth, so 12 sets a generous density; what it actually EMITS is much less (band-trace).
(def ^:private band-trace 6.0)
;; ^ the band tier's MEAN traced length per SURVIVING seed — the FALLBACK budget term,
;; used only when the dmap carries no measured :band-ppc (fields/prepare and splat-field
;; measure the tier's realized paint per candidate on the image itself — see
;; band-paint-per-candidate — so the charge and the density ceiling track real coverage;
;; the photo value below is what the fallback nx·frac·band-trace model then charges).
;; Measured directly by counting emitted segments with selong>0 (band strokes only),
;; ÷ survivors (survivors ≈ frac·nx, since candidates land uniformly so survival ≈ frac):
;;   DSC_8428  5.16 segs at 512px / 5.46 at 1024px   (8194 band splats of 40991 at 1024)
;;   coyote    8.94 at 512px / 8.26 at 1024px
;; Stable across resolution; varies ~5–9 by image (smoother silhouettes trace longer). 6.0
;; is a round central value, within 1.5× of all four measurements. This is the band's TRUE
;; paint count — NOT the Cut-in on/off field delta, which under-counts it: the old 12-based
;; charge (18000 at Splats 72000) starved the detail tier so badly that turning the band ON
;; shrank detail more than the band added, so the field delta (2213 at DSC 1024) read ~8×
;; below the 18000 charge when the real over-charge was 18000/8194 ≈ 2.2×. As a FLAT charge
;; it also breaks in the other direction on ridge-dense images: band strokes there run to
;; the segment cap (p50 = 32 on the budget fixture), and since the nx cap pins survivors
;; (nx·frac = band-share·budget/band-segs), the demand came out independent of what the
;; tier painted — 120 charged vs 549 emitted at Splats 1000, the uncharged paint landing
;; on top of the budget. That is why the charge is measured per image now.

;; the paint-per-candidate probe, shared by both measurement paths
;; band-paint-per-candidate runs these on the CPU with stroke-segments;
;; gen/probe-band-ppc! runs the SAME level through the geometry shader as a
;; band-only generation pass and divides the transform-feedback count by `probes`.
;; They agree because the GS places candidate i of a level at poshash(i, lvl, 29/31),
;; which is the stream the CPU probes draw from — see band-probe-spec.
(def ^:private band-probes 128)
;; mid-range for the tier (its ssz is min(band-ssz-max, finest), so 1.0–1.6 in
;; practice); ppc is per-candidate, so it does not scale with the budget
(def ^:private band-probe-ssz 1.5)

(defn band-probe-spec
  "The one description of what a paint-per-candidate probe IS, so the CPU
   measurement and the GPU pass cannot measure different things.

   `:levels` is a single band level in layer-params' own shape, with nx = the probe
   count and ny 1 so the geometry shader's candidate index IS the probe index.
   `:controls` are the reference settings the CPU measurement bakes in, expressed as
   the generation uniforms that reproduce them: detail 1.0 (so D = min(1, dv·2.2)),
   variation 0.5 (so szf = 1 + 0.5·(hash − 0.5)), broad 1.0 (so bgate = 1 and the
   gate is 0.25 + 0.75·sgate), swirl 1.0 (the CPU pre-blends with with-swirl 1.0).
   stroke only sets the coherence elongation and contrast only the colour, so
   neither can change the emitted COUNT; they carry the CPU's values anyway.
   Curvature is inert because the band's bendf is 0.

   nx does not have to be the tier's real candidate count: ppc is per-candidate, so
   the probe is self-consistent at any nx — which is what lets it bootstrap the
   number that sizes nx."
  []
  {:probes band-probes
   :controls {:detail 1.0 :variation 0.5 :stroke 2.0 :curvature 0.5 :contrast 1.0
              :size-broad 1.0 :size-mid 1.0 :size-fine 1.0 :edge-band 1.0 :swirl 1.0}
   :nlev 1
   :warp 0.0                            ; inert: no Perlin warp at liner scale
   :total band-probes
   :levels [{:lvl band-lvl :ssz band-probe-ssz
             :sp (* band-ovl (Math/sqrt (double band-segs)) band-probe-ssz)
             :th band-th :nx band-probes :ny 1 :offset 0
             :segs max-segs :stepf (step-frac band-lvl) :bendf 0.0
             :map-kind :edge :sideo band-sideo :selong band-se :band true}]})

(defn- band-level
  "The edge-band level map, or nil when the tier should not exist. `finest` is the
   finest admitted LADDER stdev — the band sits at or below it so it reads as a line
   drawn over the ladder's finest marks, never as a competing daub.

   `strength` is the Cut-in dial (tier-muls[3]): 0 turns the tier off entirely and
   otherwise it scales the tier's share of the budget, i.e. its DENSITY — which the
   ring measurements show is what governs how much of the band it actually covers,
   not its geometry. There is deliberately no Detail gate: Detail decides how many
   LADDER rungs get painted, and a control that silently did nothing below some other
   slider's threshold would be a worse dial than no dial. The one structural
   precondition stays — the ladder must itself be painting lines (finest below
   liner-threshold), because a band drawn at daub scale is not a band. It FADES IN
   across the rung below that threshold rather than switching on at full density:
   the precondition is a statement about scale, and scale is continuous, so a step
   there is an artifact of writing it as a boolean. Measured at default Size, the
   switch cost 31288 -> 109677 candidates across one Detail notch — the largest
   remaining discontinuity on that dial once its ladder was made continuous
   (splat-painter-a65). Full strength by band-fade-to, so every default-ish render
   (finest lands at the 1.4 min-phys floor) is unaffected.

   Budget: candidates are gated on the EDGE-map fraction, so a tier that only ever
   paints a thin band cannot charge the budget as though it covered the image; the
   estimate is then capped at `band-share` of the working budget outright, and
   `:demand` is charged against the detail tier's slice by the caller so the band
   comes OUT of the budget rather than on top of it."
  [dmap strength area budget finest]
  (when (and (pos? (double strength))
             (< (double finest) liner-threshold))
    (let [;; smoothstep on the tier's DENSITY (the Cut-in dial's own axis), 0 at the
          ;; precondition and 1 by band-fade-to. Rides `strength`, so all three places
          ;; the dial acts — the off switch, the seed spacing and the nx cap — fade
          ;; together and the tier grows in from zero seeds instead of appearing whole.
          u        (min 1.0 (max 0.0 (/ (- liner-threshold (double finest))
                                        (- liner-threshold band-fade-to))))
          strength (* (double strength) u u (- 3.0 (* 2.0 u)))
          frac (detail-fraction dmap :edge band-th)]
      (when (pos? frac)
        (let [ssz    (max 1.0 (min band-ssz-max (double finest)))
              ;; the dial scales DENSITY, so it divides the spacing by √strength
              ;; (candidates ∝ 1/sp²  ⇒  nx ∝ strength) and scales the budget cap by the
              ;; same factor. Scaling only the cap did nothing wherever the natural
              ;; spacing was the binding constraint, which at a roomy budget is always —
              ;; the dial measured identical at 0.5 and 1.0. At strength 1.0 both terms
              ;; are exactly the shipped values, so the default look is unchanged.
              sp     (/ (* band-ovl (Math/sqrt (double band-segs)) ssz)
                        (Math/sqrt (double strength)))
              nx-nat (Math/ceil (/ (double area) (* sp sp)))
              ;; PAINT PER CANDIDATE: the tier's REALIZED cost per candidate cell —
              ;; P(survive the edge gate) x E[traced segments | survive]. Measured on
              ;; the image itself by band-paint-per-candidate (probe seeds run through
              ;; the real gate and the real tracer) and carried in the dmap; the
              ;; fallback is the shipped nominal model frac·band-trace. A dmap-only
              ;; estimate is impossible in principle: the trace's chroma stop reads
              ;; the COLOUR field (not in any placement map), and on a high-contrast
              ;; edge-dense image it kills traces at ~2.4 segs while a low-contrast
              ;; image with the SAME ridge density runs them to the 32 cap — no
              ;; placement-map statistic separates the two (measured).
              ppc    (double (or (:band-ppc dmap) (* frac (double band-trace))))
              ;; the cap inverts the NOMINAL nx·frac·band-segs model so
              ;; band-share·budget is the density ceiling, but keys on the REALIZED
              ;; ppc wherever it exceeds the nominal model: where strokes really
              ;; trace 2-5x band-segs, admitting band-segs-worth of seeds lets the
              ;; tier paint 2-5x its band-share — exactly the blowout the ceiling
              ;; exists to prevent. On photos ppc < frac·band-segs, so the nominal
              ;; model binds and the shipped density is unchanged.
              nx-cap (/ (* band-share (double strength) (double budget))
                        (max (* frac (double band-segs)) ppc))
              nx     (long (max 0.0 (min nx-nat nx-cap)))]
          (when (pos? nx)
            {:lvl band-lvl :ssz ssz :sp sp :th band-th
             :nx nx :ny 1 :offset 0
             :segs max-segs :stepf (step-frac band-lvl) :bendf 0.0
             :map-kind :edge
             :sideo band-sideo :selong band-se :band true
             ;; charge the REALIZED paint (nx·ppc), not the nominal band-segs model —
             ;; the tier comes out of the detail slice for exactly what it emits.
             :demand (* (double nx) ppc)}))))))

(defn- band-prepend
  "Put the edge-band level at the FRONT of a finest-first level vector (index 0 =
   topmost, so it covers the coverage tiers' bleed), shifting every existing
   candidate offset past its own block. A standalone top-level fn rather than a
   let-wrap inside layer-params' level loop — demoting that loop out of tail
   position is what sends the jolt compiler pathological (see stub-glaze)."
  [levels band]
  (if (nil? band)
    levels
    (let [n (long (:nx band))]
      (into [band] (mapv (fn [l] (update l :offset + n)) levels)))))

;; detail-tier yield probe (splat-painter-zig)
(declare emit-levels)
;; The budget charges the mid/fine tiers a FITTED per-candidate constant (mid-yield
;; 1.8, fine-yield 1.0). The real per-candidate yield is image-dependent — measured
;; 0.53–2.20 across photos at one level — so budget spend varies ~2.5x per image and
;; the Splats slider does not mean the same thing from one photo to the next. These
;; fns replace the constants with a per-image MEASUREMENT at the tier's ADMITTED level
;; geometry — the fallback ladder's own levels: yield is per-candidate, so the probe
;; count is arbitrary but the level is the one the tier actually paints at — keeping
;; the constants as the fallback. It is a PROBE, not a feedback loop: the two-pass
;; lives inside layer-params (the ladder and scales are yield-free, so there is no
;; second solve), and the probe itself is INJECTED per path — the CPU closure reuses
;; emit-levels (the SAME emission reduce layered-means runs), the GPU closure reuses
;; the geometry shader via gen/run-gen! — so the two can only disagree by the float
;; precision parity.clj already bounds.
(def tier-probe-count
  "Probe candidates per tier pass. Matches band-paint-per-candidate's 128-probe sample:
   per-candidate trace lengths are heavy-tailed 0..32, and 128 probes landed the band's
   CPU/GPU pair EXACT on this hardware. The count does not change the MEASURED mean —
   the yield is per-candidate — only its Monte-Carlo error."
  128)

(defn tier-probe-passes
  "The probe's generation passes, in layer-params' own shape: the FALLBACK ladder's
   levels, with one tier's detail levels at probe-nx — allocated proportional to each
   level's real candidate pool (area/sp²), so the pass total is the nx-weighted tier
   mean the demand charges — and every other level at nx 0. The WHOLE ladder rides in
   the pass so the subdivision claims (lvl ≤ 2 hands cells to the finer rung) and the
   band admission gate run exactly as they do in the real generation pass. Offsets are
   cumulative over the probed levels, finest-first, as the GS decodes them. Returns
   {:mid {:levels [...] :total n} :fine {:levels [...] :total n}}."
  [geom broad-end probes]
  (let [tier? (fn [l] (cond (:band l) nil
                            (>= (:lvl l) broad-end) :fine
                            (>= (:lvl l) 2) :mid
                            :else nil))
        pass (fn [tier]
               (let [own (filter #(= tier (tier? %)) geom)
                     total-nx (reduce + (map :nx own))
                     nxs (when (pos? total-nx)
                           (into {} (map (fn [l]
                                           [l (long (Math/ceil (* (double probes)
                                                                  (/ (double (:nx l))
                                                                     (double total-nx)))))])
                                         own)))]
                 ;; :total is the PROBE's candidate count — the yield's divisor and the
                 ;; GPU draw count — so it has to come off the PROBED levels, not `geom`'s
                 ;; real pools. Bound once rather than recomputing the same loop verbatim:
                 ;; two copies of the allocation is two places for it to drift.
                 (let [probed (loop [rem geom off 0 out []]
                                (if (empty? rem)
                                  out
                                  (let [l (first rem)
                                        n (if nxs (or (nxs l) 0) 0)]
                                    (recur (rest rem) (+ off n)
                                           (conj out (assoc l :nx n :offset off))))))]
                   {:levels probed :total (reduce + 0 (map :nx probed))})))]
    {:mid (pass :mid) :fine (pass :fine)}))

(defn tier-probe-yields
  "CPU measurement of the detail tiers' realized paint-per-candidate at the fallback
   ladder's geometry: two emission passes through emit-levels — the SAME reduce
   layered-means runs, so the gate (subject/broad/thin-admit/claim), the warp, the
   jitter and the tracer cannot drift from the shipping pass — mid levels at probe-nx
   (band/coverage/fine at 0) and fine levels at probe-nx, each divided by its probe
   pool. `geom` is layer-params' probe-ready geometry (raw :nx), `warp` the fallback's
   warp gain. Returns {:mid-ppc m :fine-ppc f}; an absent tier reads 0."
  [dmap nf blur-px blurd-px blurh-px geom broad-end probes warp
   detail variation curvature stroke swirl tier-muls H W]
  (let [passes (tier-probe-passes geom broad-end probes)
        emit (fn [pass]
               (if (zero? (:total pass))
                 0.0
                 (/ (double (count (emit-levels dmap nf (:levels pass)
                                                detail variation curvature stroke
                                                swirl tier-muls warp H W
                                                blur-px blurd-px blurh-px)))
                    (double (:total pass)))))]
    {:mid-ppc (emit (:mid passes)) :fine-ppc (emit (:fine passes))}))

(defn layer-params
  "Pure per-level placement parameters — THE SHARED SPEC for the CPU loop
   (layered-means) and the GPU generation pass, so both enumerate the same cells.
   `tier-muls` is [broad mid fine cut-in]; the 4th (the edge-band tier's strength)
   defaults to 1.0 when absent, so three-element callers predating that tier still work.
   `levels` is ordered FINEST-FIRST (index 0 = finest); a consumer that walks
   levels[0]→levels[n-1] emitting each cell gets paint order for free (small strokes
   at the front, over the large base — no sort). Each level is
   {:lvl :ssz :sp :th :nx :ny :offset}: ssz = stdev, sp = spacing, th = detail
   threshold (−1 keeps all, base), nx·ny = candidate grid, offset = cumulative
   candidate-cell start (finest-first). :total = Σ nx·ny (candidate count the GPU
   draws as GL_POINTS). :warp = flat-region Perlin warp gain, :scale = the uniform
   size-up that keeps the field under budget.

   A variadic `probe` (fn [probe-ready broad-end H W] → {:mid-ppc :fine-ppc}) measures
   the detail tiers' realized per-candidate paint at the fallback ladder's own geometry
   before the budget is solved; the measured yields replace the fitted constants in
   `demand` (the constants remain the fallback). The probe is injected per path — the
   CPU closure reuses emit-levels, the GPU closure reuses the geometry shader — so
   layer-params stays pure and both paths charge the same numbers. No probe (all
   existing callers) keeps the constants."
  [dmap detail size variation curvature stroke tier-muls count H W & [probe]]
  (let [smax    (double size)
        slen    (stroke-len-frac stroke)
        budget  (min (double splat-budget) (max 500.0 (double count)))
        warp    (* 0.95 (double curvature))
        area    (double (* (long H) (long W)))
        ;; the ladder's hard ceiling. Detail no longer maps onto it directly — it maps
        ;; onto however much of it the min-phys floor actually leaves reachable (nmax
        ;; below), because the top of this range is unreachable at most Sizes and the
        ;; dial spent its last third asking for rungs that were dropped as redundant.
        nlev-max 7
        thresh  (fn [lvl] (if (zero? (long lvl)) -1.0 (min 0.9 (* 0.26 (double lvl)))))
        ;; level size ladder: halves per level down to level 4, then decays gently
        ;; (×0.7 per level) with a ~pixel floor — the finest detail lands at a
        ;; couple-of-pixels footprint, never sub-pixel dust the AA clamp fades away.
        lsize   (fn [lvl] (let [l (double (long lvl))]
                            (max 0.7
                                 (if (<= l 4.0)
                                   (/ smax (Math/pow 2.0 l))
                                   (* (/ smax 16.0) (Math/pow 0.7 (- l 4.0)))))))
        ;; the BROAD tier (lvl≤1) is BOKEH-ADAPTIVE: the Broad slider must never
        ;; touch the detailed subjects, only loosen the flat regions. Its :ssz stays
        ;; the SUBJECT-nominal size (no broad multiplier); at emission each seed
        ;; grows ×m(x) = 1+(b−1)·(1−subjectness) and flat regions THIN candidates by
        ;; (bmin/m)² to keep overlap constant — few LARGE smooth daubs in bokeh.
        ;; The grid uses bmin = min(1,b): the densest spacing any region needs.
        bmul    (double (nth tier-muls 0))
        bmin    (min 1.0 bmul)
        smul    (fn [lvl] (if (<= (long lvl) 1) 1.0 (tier-mul tier-muls (max 0 (- (long lvl) 2)))))
        ;; final nominal size floored at ~a pixel AFTER the tier multiplier: a tier
        ;; dial at 0.4 must make its layer finer, never reduce it to sub-pixel dust —
        ;; dusted mid/fine layers punch the gradation ladder out of the painting and
        ;; leave raw base-to-line transitions (Mid/Fine turned left looked worse).
        nsize   (fn [lvl] (max 0.7 (* (smul lvl) (lsize lvl))))
        ;; LINER-SCALE classification (mirrors the per-chain liner? in stroke-segments:
        ;; the same 3.5px NOMINAL-size test with the lvl≥2 floor — lvl 0 is the base
        ;; fill, lvl 1 the broad coverage tier, neither is ever a liner). At small
        ;; Stroke/Size the mid levels (2-3) drop below the threshold and join the fine
        ;; liners (4+). Nominal (pre-budget-scale) so it is deterministic and identical
        ;; CPU/GPU (both receive these maps as uniforms).
        liner?  (fn [lvl] (and (>= (long lvl) 2) (< (nsize lvl) liner-threshold)))
        ;; LINER chains trace one long continuous line instead of the short stitched
        ;; dashes a small-σ grid of 3-8-segment chains lays down (the contour thatch):
        ;; ~28px span target at the default Stroke, scaled BY Stroke so the slider
        ;; extends the LINE not the gaps; clamped 8..32 (32 = the GS vertex cap).
        ;; NOMINAL-keyed, so this (and liner?/stepf-of/overlap below) now serves
        ;; only the BUDGET ESTIMATE (k-of) — the EMITTED per-level segs/stepf/sp
        ;; are derived from the PHYSICAL (budget-scaled) stdev in the levels loop.
        segs-of (fn [lvl] (if (liner? lvl)
                            (let [span (* 28.0 slen)
                                  step (* (step-frac lvl) (nsize lvl))]
                              (long (max 8 (min 32 (Math/round (/ span step))))))
                            (seg-count lvl)))
        ;; stepf carries Stroke folded in: liner levels get no Stroke factor (the
        ;; slider acts through segs/span instead), broad/mid carry slen. Both trace
        ;; loops consume the emitted stepf as-is — no in-loop stroke-length
        ;; multiplication. (Budget-estimate variant; the emitted stepf uses the
        ;; physical liner test in the levels loop.)
        stepf-of (fn [lvl] (* (step-frac lvl) (if (liner? lvl) 1.0 slen)))
        ;; base layer overlaps heavily (~0.65×stdev ⇒ full coverage); finer layers are
        ;; sparser accents (the base fills behind them). Overlap is FIXED, so coverage
        ;; never depends on the budget. Fine seeds are √segs sparser than dabs — each
        ;; seed traces a segs-segment stroke that COVERS the along-edge span, so the
        ;; total segment count (and thus the budget scale — the stroke WIDTH) stays what
        ;; single dabs cost: the ×segs term and the √segs spacing cancel
        ;; (k = segs·f·area/sp², sp² ∝ segs ⇒ k ∝ f/size², segs-invariant).
        ;; LINER levels trace LONG continuous chains (segs-of, up to 32) instead of the
        ;; short stitched dashes that thatch small-σ contours; their spacing keeps the
        ;; level's OWN tier coefficient (1.25 mid / 0.7 fine) scaled by √segs with NO
        ;; slen factor (Stroke is folded into segs/span). Keeping the tier coefficient —
        ;; not forcing 0.7 onto reclassified mid levels — is what holds the invariant:
        ;; forcing 0.7 raised a mid level's k ≈(1.25/0.7)²≈3.2× and inflated the shared
        ;; scale, which damped the Broad slider's bokeh growth below its test ratio.
        ;; Non-liner (broad/mid coverage) stays √(seg-count·slen): short strokes (low
        ;; Stroke) pack denser or they pearl-string; at default Stroke (slen 1) = 1.
        ;; base overlap 0.65 (was 0.72): hash-random placement has gap variance a
        ;; lattice doesn't; slightly tighter spacing keeps coverage airtight.
         ;; liner spacing keys off the NOMINAL chain length (expected-segs) — the SAME
         ;; value k-of counts segments with — so the budget estimate and the real seed
         ;; density stay consistent (k = expected-segs·f·area/sp², sp² ∝ expected-segs).
         ;; Seeding for the full max-segs cap left the fine tier ~2.6σ apart and
         ;; under-populated; ~10-seg spacing packs survivors to ~2.2σ and the render
         ;; fills in. Chains that trace longer simply overlap more (the handoff
         ;; continuity we want); the extra k flows into scale-f like any other demand.
        overlap (fn [lvl] (let [l (long lvl)
                                 cnt (if (liner? lvl) (min expected-segs 14) (seg-count lvl))
                                 stf (if (liner? lvl) 1.0 slen)]
                            (cond (zero? l) 0.65
                                  (<= l 3)  (* 1.25 (Math/sqrt (* (double cnt) stf)))
                                  :else     (* 0.7  (Math/sqrt (* (double cnt) stf))))))
        ;; tier multipliers scale size AND spacing together (constant overlap), so
        ;; each tier's density rebalances through the budget automatically.
        sp-of   (fn [lvl scale] (* (overlap lvl) scale
                                   (if (<= (long lvl) 1) (* bmin (lsize lvl)) (nsize lvl))))
        ;; budget: total(scale)=K/scale² ⇒ smallest scale≥1 that fits under the working
        ;; budget. Fine-level seeds emit segs(lvl) SEGMENTS each (a traced brush stroke),
        ;; so their term is multiplied accordingly — the budget counts splats, not seeds.
        ;; Each fine level estimates its survivor fraction on ITS OWN map (aggregate vs
        ;; sharp fine-band — the same map it thresholds against when placing).
        ;; MEMOIZED: each frac is an O(H·W) scan of a placement map, and the budget is
        ;; now solved more than once per call (the achievable-depth probe below), so an
        ;; unmemoized one would multiply the cost of every slider drag by the probe.
        lvl-frac (memoize
                  (fn [lvl] (detail-fraction dmap (level-map-kind lvl (nsize lvl)) (thresh lvl))))  ; nominal size here — the whole budget pass is nominal-keyed
        ;; SUBDIVISION within the broad/mid tiers only: levels 1-2 hand cells off to
        ;; the next-finer level (exclusive fractions). From level 3 up the finer
        ;; levels OVERLAP instead of claiming — mid keeps painting under the fine
        ;; glazes, so the mid→fine transition is a mixed gradient, not a seam — and
        ;; each overlapping level pays its FULL fraction in the budget.
        ;; TWO-TIER budget: the levels that exist at moderate Detail (0-3) get the
        ;; scale THEY need; the added ultra-fine levels (4-5) fit their own scale into
        ;; the REMAINING budget. A single uniform scale let the finest levels' huge
        ;; demand fatten the base ×2.6+ as Detail rose — maxing Detail made everything
        ;; coarser. Now raising Detail leaves the broad/mid painting untouched and
        ;; adds fine accents on top: monotone by construction.
        ;; the broad-tier grid runs at bmin spacing, so its budget terms carry bmin²
        ;; (and the base integrates the bokeh thinning via E[1/m²]).
        einv (if (== bmul 1.0) 1.0 (mean-inv-m2 dmap bmul))
        k-of (fn [n lvl]
               (let [n (long n)
                     f (cond
                         (zero? (long lvl))        (* einv bmin bmin)
                         (== (long lvl) 1)         (* bmin bmin
                                                      (if (< 1 (dec n))
                                                        (max 0.0 (- (lvl-frac 1) (lvl-frac 2)))
                                                        (lvl-frac 1)))
                         (and (<= (long lvl) 2) (< (long lvl) (dec n)))
                                                   (max 0.0 (- (lvl-frac lvl) (lvl-frac (inc (long lvl)))))
                         :else                     (lvl-frac lvl))
                    sp (sp-of lvl 1.0)]
                ;; budget on the NOMINAL expected traced length (expected-segs), NOT the
                ;; max-segs cap — actual length is data-dependent (geometry decides), so
                ;; the estimate is approximate by construction. segs=32 here would blow it up.
                (/ (* (double expected-segs) f area) (* sp sp))))
        ;; the two-tier budget solve for a REQUESTED rung count. A function of n rather
        ;; than of the one nlev, so the achievable-depth probe below can ask what a
        ;; deeper request would cost without committing to it.
        solve (fn [n]
                (let [n  (long n)
                      Kc (reduce + 0.0 (map (fn [l] (k-of n l)) (range 0 (min n 4))))
                      Kf (if (> n 4) (reduce + 0.0 (map (fn [l] (k-of n l)) (range 4 n))) 0.0)
                      scale-c (max 1.0 (Math/sqrt (/ Kc budget)))
                      ;; fine-tier remaining budget (the slice left after the broad/mid tier
                      ;; 0–3 has taken its scale-c share). Reused by scale-f and the gate.
                      fine-rem (if (> n 4)
                                 (max (* 0.15 (double budget))
                                      (- (double budget) (/ Kc (* scale-c scale-c))))
                                 0.0)]
                  {:scale-c scale-c :fine-rem fine-rem
                   :scale-f (if (<= n 4)
                              scale-c
                              (max scale-c (Math/sqrt (/ Kf fine-rem))))}))
        ;; build FINEST level first (lvl nlev-1 → 0), assigning cumulative candidate offsets
        ;; in that same order, so GPU gl_VertexID order == CPU emission order == paint order.
        ;; Each level carries its SCALE-RELATIVE stroke behaviour: segment count, step
        ;; length, curvature share, and which detail map it reads.
        ;; HASH-RANDOM placement: candidates are hashed positions, not a grid. Any
        ;; lattice — axis-aligned OR rotated — keeps a spectral peak at its row
        ;; frequency that reads as parallel stripes across smooth regions (worst
        ;; with Variation at 0, when no size/tone diversity masks it). White-noise
        ;; positions have no periodicity to show. nx = candidate count, ny = 1.
        ;; FINAL per-level stroke values are PHYSICAL: liner-ness, chain span and
        ;; spacing are decided from the BUDGET-SCALED stdev (ssz = lsc·nsize) with
        ;; the exact per-chain discipline test the trace loops apply, so a level
        ;; can never get liner-length chains without liner discipline. Nominal-keyed
        ;; classification did exactly that at low budgets (scale>1): a level with
        ;; nominal 2.1 / actual 4.4 traced 13-segment chains with no momentum or
        ;; line-hold, and the ~28px span target — computed in nominal px but traced
        ;; at actual σ — doubled to 51px: the fat wavy S-worms along every soft
        ;; contour. The span is now ABSOLUTE pixels, ramped by thinness: only
        ;; genuinely thin strokes (σ≤1.4) read as drawn lines at the full ~28px
        ;; span; by σ2.6 the level is back on the short seg-count table (fat
        ;; accents are dabs, not liners). The budget pass above keeps the NOMINAL
        ;; helpers (segs-of/stepf-of/overlap/sp-of): k = segs·f·area/sp² ∝ f is
        ;; segs-invariant below the 14-seg spacing cap, so the estimate is robust
        ;; to the final segs differing — shorter final chains spend less than
        ;; estimated, which errs conservative.
        ;; ADMISSION coarse→fine: keep a level only if it is meaningfully finer than the
        ;; previous (keep-ratio) AND the budget affords its clamped survivor demand. The
        ;; physical ssz is clamped to step-ratio×prev so the ladder is strictly monotone,
        ;; floored at min-phys (never sub-pixel dust). Dropping a level drops every finer
        ;; one too — a monotone ladder the budget cannot reach simply ends earlier.
        ;; MIN PAINTABLE STROKE. A stroke below ~1.4px stdev does not read as a mark,
        ;; it reads as a scratch: the render shader already eases hardness back to a
        ;; pure gaussian below 2.5px because anything thinner aliases. At Size 6 with
        ;; the tier dials at 0.4 the nominal ladder asks for 0.6px and 0.3px strokes;
        ;; floored at 0.6 those became two hairline levels covering just 6% and 14% of
        ;; the image — sparse, aligned, alpha ~0.6 marks that scratch the underpainting
        ;; instead of building a surface (the contour thatch). Clamping UP to the
        ;; minimum paintable size instead keeps the detail and loses the thatch: sp is
        ;; derived from the clamped ssz (phys-spec below), so seed count falls as
        ;; (ssz/min-phys)² and the ink is preserved at a paintable scale. This is a
        ;; no-op wherever the ladder already lands above 1.4px (any default-ish Size).
        ;; Defect A: lowered 2.2 -> 1.4 so the Mid/Fine dials can MOVE the detail level
        ;; (at 2.2 it pinned at exactly 2.20 and both dials were dead). The redundancy
        ;; drop above still prevents two levels piling here (the original thatch), so a
        ;; single 1.4px detail level reads as a soft glaze, not a scratch-field.
        min-phys   1.4
        step-ratio 0.7
        keep-ratio 0.95
        ;; THE LADDER, for a requested rung count and a fade-in fraction for its finest
        ;; rung. `frac` < 1 puts that last rung PART WAY between its parent's size and
        ;; its own: at frac 0 it equals its parent (so the redundancy drop below removes
        ;; it) and at frac 1 it is the full rung. That is what makes Detail continuous —
        ;; a new stroke scale fades in by shrinking and densifying (sp is derived from
        ;; ssz, so its candidate count grows as it goes), instead of a whole rung
        ;; appearing at half the parent's size between two adjacent notches.
        ladder (fn [n frac scale-c scale-f]
                 (let [n (long n)
                       frac (double frac)
                       scale-of (fn [lvl] (if (<= (long lvl) 3) scale-c scale-f))
                       ssz0 (* (scale-of 0) (nsize 0))]
                   (loop [lvl 1 prev (double ssz0)
                          acc [[(long 0) ssz0]]]
                     (if (>= lvl n)
                       acc
                       (let [raw (* (scale-of lvl) (nsize lvl))
                             full (max min-phys (min raw (* step-ratio prev)))
                             ssz (if (and (== lvl (dec n)) (< frac 1.0))
                                   (max min-phys
                                        (* prev (Math/pow (/ full prev) frac)))
                                   full)]
                       ;; REDUNDANCY is now the ONLY drop: once min-phys clamps two levels
                       ;; to the same physical size (Size 6 + tiers 0.4 puts both 2 and 3 on
                       ;; the floor) the finer one is a duplicate pass, not extra detail.
                       ;; Dropping it cannot coarsen anything — it is the same size as its
                       ;; parent — and it is what terminates the ladder: the level after the
                       ;; one that lands on min-phys is always redundant, so the ladder ends
                       ;; a rung past the floor however high Detail goes.
                       ;;
                       ;; The fine tier used to be dropped outright when its cost exceeded
                       ;; the remaining budget, which is why Detail did nothing above 0.6:
                       ;; at Size 13.66 on a 1MP frame level 4 wants ~182k candidates and
                       ;; was 41x over its slice, so it was dropped whole and the slider had
                       ;; no levels left to add. It is now ADMITTED AND THINNED against that
                       ;; slice like levels 2-3 are against theirs (fine-thin below), so it
                       ;; contributes detail in proportion to what the budget affords instead
                       ;; of nothing at all.
                         (if (>= ssz (* keep-ratio prev))
                           acc                                ; drop this + every finer
                           (recur (inc lvl) ssz
                                  (conj acc [(long lvl) ssz]))))))))
        ;; ACHIEVABLE DEPTH — how many rungs the min-phys floor actually leaves. The
        ;; dial used to map onto nlev-max: nlev = 1+round(detail·6) asked for 6 and 7
        ;; rungs at Detail 0.75 and 1.0 while the ladder saturated at 4, so the top
        ;; third of the travel changed NOTHING (measured 11 of 20 notches dead on the
        ;; Lenin frame at Size 6, 55% of the dial) and the whole travel held 4 steps.
        ;;
        ;; A fixed point, not one probe: a deeper request raises Kf, hence scale-f,
        ;; hence the fine rungs' size, hence how many fit above the floor — so asking
        ;; for 7 can report more than asking for 5 delivers. The map is monotone in n
        ;; and each round can only shrink it, so iterating from the ceiling converges
        ;; downward; 4 rounds is far past what any real ladder needs (rungs 0-3 do not
        ;; move at all once n >= 4, because Kc sums range(0,4) and the subdivision
        ;; predicates saturate there — only a live fine tier can iterate at all).
        nmax (loop [n (long nlev-max) i 0]
               (let [{:keys [scale-c scale-f]} (solve n)
                     got (clojure.core/count (ladder n 1.0 scale-c scale-f))]
                 (if (or (>= got n) (>= i 3))
                   (long (max 1 (min n got)))
                   (recur (long got) (inc i)))))
        ;; Detail over the ACHIEVABLE range, continuously. depth is in rungs past the
        ;; base; its whole part is how many full rungs to admit and its fraction is how
        ;; far the next one has faded in. Detail 1.0 therefore lands exactly on the
        ;; deepest ladder this Size and these tier dials can reach, and every notch
        ;; below it moves something.
        depth  (* (double detail) (double (dec nmax)))
        dfull  (long (Math/floor depth))
        dfrac  (- depth (double dfull))
        ;; request the partial rung as a real level whenever there is one to fade in
        nlev   (long (max 1 (min nmax (+ 1 dfull (if (pos? dfrac) 1 0)))))
        frac   (if (pos? dfrac) dfrac 1.0)
        {:keys [scale-c scale-f fine-rem]} (solve nlev)
        scale-of (fn [lvl] (if (<= (long lvl) 3) scale-c scale-f))
        scale scale-c
        ssz0  (* (scale-of 0) (nsize 0))
        ;; PHYSICAL per-level stroke spec for a given FINAL (post-clamp) stdev. Factored
        ;; out so the coarse→fine admission pass and the finest-first output pass derive
        ;; identical segs/stepf/ovl/sp from the same ssz. ldisc? is the PHYSICAL liner
        ;; predicate (liner-scale?): chain length keys on stdev, not the level index.
        phys-spec (fn [lvl ssz]
                      (let [ldisc? (liner-scale? lvl ssz)
                          detail? (>= (long lvl) 2)
                          ;; FEATURE TRACER (supersedes Round 5a): detail tiers run to
                          ;; max-segs and let the GEOMETRY (ridge dies / tangent bends)
                          ;; decide where to stop — never a fixed span, never a count.
                          ;; Broad/coverage tiers (0-1) keep the short coverage-stroke
                          ;; table. Actual traced length is data-dependent; the budget
                          ;; estimate (k-of) uses expected-segs, not this cap. SEED
                          ;; SPACING keys off expected-segs too (not max-segs): seeding
                          ;; for the max-segs cap left the fine tier ~2.6sigma apart and
                          ;; under-populated; ~10-seg spacing packs survivors to ~2.2sigma.
                          segs (if detail? max-segs (seg-count lvl))
                          stepf (* (step-frac lvl) (if ldisc? 1.0 slen))
                          ovl (let [cnt (if ldisc? (min (if detail? expected-segs segs) 14)
                                              (seg-count lvl))
                                    stf (if ldisc? 1.0 slen)]
                                (cond (zero? (long lvl)) 0.65
                                      (<= (long lvl) 3) (* 1.25 (Math/sqrt (* (double cnt) stf)))
                                      :else             (* 0.7  (Math/sqrt (* (double cnt) stf)))))
                          sp (if (<= (long lvl) 1)
                               (* ovl (scale-of lvl) bmin (lsize lvl))
                               (* ovl ssz))]
                        {:segs segs :stepf stepf :sp sp}))
        ;; broad/mid tier 0..broad-end-1 is ALWAYS admitted — scale-c sized it to fit and
        ;; the two-tier budget guarantees raising Detail never coarsens those levels.
        broad-end (long (min nlev 4))
        ;; admitted: coarse→fine vector of [lvl ssz] (ssz already clamped to the monotone
        ;; ladder + min-phys floor during admission).
        admitted (ladder nlev frac scale-c scale-f)
        ;; the EDGE-BAND overlay, sized off the finished ladder's finest rung. Computed
        ;; HERE (not at the end) so its demand can be charged against the detail tier's
        ;; slice below — the band comes out of the budget, not on top of it.
        ;; tier-muls[3] is the Cut-in dial. Read with a default so the three-element
        ;; [broad mid fine] callers that predate the tier keep working unchanged.
        band (band-level dmap (nth tier-muls 3 1.0) area budget
                         (reduce min (map (fn [[_ ssz]] (double ssz)) admitted)))
        ;; the YIELD PROBE (splat-painter-zig): the ladder and scales are yield-free —
        ;; demand only sizes nx — so the detail tiers' per-candidate paint can be
        ;; measured HERE, before the budget is charged: option-2 bootstrap, no feedback
        ;; loop, no second solve. probe-ready mirrors the levels loop's per-level fields
        ;; (tier-ppc-test pins that) with RAW nx (area/sp²) so the probe counts allocate
        ;; proportional to the real candidate pools. The probe is INJECTED by the caller
        ;; (CPU: layered-means runs emit-levels; GPU: gen/generate! runs the geometry
        ;; shader) — layer-params stays pure and both paths share this geometry. The
        ;; measured yields replace the fitted constants in demand below; a bare dmap or
        ;; an absent probe keeps the constants.
        probe-ready (when probe
                      {:warp warp
                       ;; band-prepend's nil guard, not (into [band] …): the band tier is
                       ;; absent whenever Cut-in is 0 or the ladder is coarser than
                       ;; liner-threshold, and a nil in the levels vector NPEs the moment
                       ;; tier-probe-passes reads (:lvl l).
                       :levels (band-prepend
                                     (loop [rem (rseq admitted) out []]
                                       (if (empty? rem)
                                         out
                                         (let [[lvl ssz] (first rem)
                                               lvl (long lvl)
                                               {:keys [segs stepf sp]} (phys-spec lvl ssz)]
                                           (recur (rest rem)
                                                  (conj out {:lvl lvl :ssz ssz :sp sp
                                                             :th (thresh lvl)
                                                             :nx (long (Math/ceil (/ area (* sp sp))))
                                                             :ny 1 :offset 0
                                                             :segs segs :stepf stepf
                                                             :bendf (bend-frac lvl)
                                                             :map-kind (level-map-kind lvl ssz)
                                                             :sideo 0.55 :selong 0.0
                                                             :band false})))))
                                     band)})
        measured (when (and probe (not (or (contains? dmap :mid-ppc)
                                           (contains? dmap :fine-ppc))))
                   (probe probe-ready broad-end H W))
        dmap (if measured
               (assoc dmap :mid-ppc (:mid-ppc measured)
                            :fine-ppc (:fine-ppc measured))
               dmap)
        ;; build FINEST-FIRST with cumulative candidate offsets, so GPU gl_VertexID
        ;; order == CPU emission order == paint order. :lvl stays the ORIGINAL index so
        ;; both paths' tiering (liner?, map-kind, raw-floor, …) still keys on it; :nlev
        ;; becomes the ADMITTED count (the GS decodes exactly that many slots).
        ;; BUDGET CAP on candidate density: the min-phys floor pins the finest levels
        ;; at a FIXED px spacing that does NOT scale with the budget, so at low counts
        ;; their candidate pool (area/sp^2) swamps the target and the Splats slider
        ;; stops biting (count 1000 emitted ~6330). Cap the DETAIL tiers' (lvl>=2)
        ;; candidate count so their candidate pool fits the budget left after the
        ;; coverage tiers (0-1). Coverage levels keep full density so the base never gaps;
        ;; hashed positions mean a thinned nx is still white noise (a prefix of hashed
        ;; indices), so no lattice returns. expected-segs still drives BOTH spacing (ovl)
        ;; and the k-of budget term -- this cap is layered on top, it does not change either.
        ;;
        ;; DEMAND counts survivors x emitted-segments for COVERAGE but the FULL candidate
        ;; pool x emitted-segments for DETAIL. Two earlier attempts got this wrong:
        ;;   (1) charging the base for CANDIDATES over-stated it ~6x at Broad<1 (bmin<1
        ;;       densifies the grid but thins survivors by bmin^2), which starved the
        ;;       detail tier's share 22x at 600k and erased the strap/glasses detail; so
        ;;       coverage demand uses the bmin^2-thinned surv-frac.
        ;;   (2) charging detail for lvl-frac SURVIVORS under-stated it ~20x at low budgets
        ;;       (lvl-frac is a point estimate at the FULL threshold; the dithered
        ;;       threshold drops to 0.75x and bilinear sampling lets far more candidates
        ;;       through), so the cap never fired and count=1000 still emitted 6330; so
        ;;       detail demand uses the full candidate pool -- the honest upper bound on a
        ;;       textured region where survival is high. This over-predicts detail at low
        ;;       budgets (fires the cap, which is the point) and is accurate at high ones.
        surv-frac (fn [lvl]
                    (cond (zero? (long lvl)) (* einv bmin bmin)
                          (== (long lvl) 1)  (* bmin bmin
                                               (if (< 1 (dec nlev))
                                                 (max 0.0 (- (lvl-frac 1) (lvl-frac 2)))
                                                 (lvl-frac 1)))
                          (and (<= (long lvl) 2) (< (long lvl) (dec nlev)))
                                             (max 0.0 (- (lvl-frac lvl) (lvl-frac (inc (long lvl)))))
                          :else              (lvl-frac lvl)))
        demand    (fn [lvl ssz]
                    (let [{:keys [sp]} (phys-spec lvl ssz)
                          nx (Math/ceil (/ area (* sp sp)))
                          detail? (>= (long lvl) 2)
                          ;; COVERAGE: bokeh-thinned survivors (bmin^2). DETAIL: full
                          ;; candidate pool (lvl-frac under-predicts dithered survival).
                          surv (if detail? 1.0 (surv-frac lvl))
                          ;; COVERAGE survivors x their seg-count; DETAIL full pool x the
                          ;; MEASURED per-candidate yield — NOT expected-segs, which sets
                          ;; spacing but over-counts what the tier paints ~2-3x. The two
                          ;; detail tiers carry their own measured yields: the fine tier
                          ;; sits on the min-phys floor and paints ~78% of what a mid
                          ;; candidate does, and one shared constant charged it the mid
                          ;; rate and thinned its slice away again. A per-image probe
                          ;; (:mid-ppc/:fine-ppc on the dmap, measured at the fallback
                          ;; ladder's own geometry) replaces the fitted constants —
                          ;; they stay as the fallback for a bare dmap.
                          ;; POSITIVE measurements only. `or` is wrong here: 0.0 is truthy
                          ;; in Clojure, and tier-probe-yields returns 0.0 for a tier with
                          ;; no levels in the probe (and would for a failed probe), so `or`
                          ;; replaced the constant with a ZERO charge — demand collapses,
                          ;; cand-thin pins at 1.0, the low-count cap stops firing and the
                          ;; field blows its guard (2581 against a 1500 bound on the
                          ;; admitted-levels-fit-the-budget fixture). A tier that measures
                          ;; no paint must fall back, not charge nothing.
                          yield-of (fn [measured fitted]
                                     (let [m (double (or measured 0.0))]
                                       (if (pos? m) m (double fitted))))
                          segs-per-seed (cond (and detail? (>= (long lvl) broad-end))
                                              (yield-of (:fine-ppc dmap) fine-yield)
                                              detail? (yield-of (:mid-ppc dmap) mid-yield)
                                              :else   (double (seg-count lvl)))]
                      (* (double nx) (double surv) segs-per-seed)))
        cov-demand (reduce + 0.0 (map (fn [[lvl ssz]] (if (< (long lvl) 2) (demand lvl ssz) 0.0)) admitted))
        ;; the detail demand splits by tier, and each tier is thinned against its OWN
        ;; slice. That split is what keeps the two-tier budget's promise now that the fine
        ;; tier is admitted rather than dropped: if both tiers shared one cand-thin, adding
        ;; a level 4 would thin levels 2-3 by the same factor and raising Detail would
        ;; coarsen the mid painting — exactly what the two-tier budget exists to prevent.
        mid-demand  (reduce + 0.0 (map (fn [[lvl ssz]] (if (and (>= (long lvl) 2) (< (long lvl) broad-end))
                                                         (demand lvl ssz) 0.0)) admitted))
        fine-demand (reduce + 0.0 (map (fn [[lvl ssz]] (if (>= (long lvl) broad-end) (demand lvl ssz) 0.0)) admitted))
        det-demand (+ mid-demand fine-demand)
        ;; the band overlay is charged here alongside coverage, so admitting it thins
        ;; the detail tier instead of pushing the field past the budget.
        det-budget (max (* 0.1 (double budget))
                        (- (double budget) cov-demand (double (or (:demand band) 0.0))))
        ;; the two slices PARTITION det-budget — they must not both spend it. The fine tier
        ;; takes fine-rem (the slice scale-f already sized for it, floored at 15% of the
        ;; budget) and the mid tier keeps the rest. Letting each thin against the whole
        ;; detail budget independently overspends by the smaller slice: at Splats 1000 on
        ;; the guard fixture it put the field at 1662 against a 1500 bound, because dropping
        ;; the fine tier's demand out of the mid denominator handed levels 2-3 a 25x denser
        ;; candidate pool than the budget had paid for.
        fine-slice (min (double fine-rem) det-budget)
        mid-slice  (max (* 0.1 (double budget)) (- det-budget fine-slice))
        cand-thin  (if (> mid-demand mid-slice) (/ mid-slice mid-demand) 1.0)
        ;; the fine tier is thinned to ITS slice. Its levels sit at the min-phys floor, so
        ;; their candidate pool does not shrink with the budget the way the coarser rungs'
        ;; does — without this they would swamp the field at low Splats.
        fine-thin  (if (> fine-demand fine-slice) (/ fine-slice fine-demand) 1.0)
        levels (loop [rem (rseq admitted) off 0 out []]
                 (if (empty? rem)
                   out
                   (let [[lvl ssz] (first rem)
                         lvl (long lvl)
                         {:keys [segs stepf sp]} (phys-spec lvl ssz)
                         raw-nx (long (Math/ceil (/ area (* sp sp))))
                         nx (long (cond (>= lvl broad-end) (Math/ceil (* (double raw-nx) (double fine-thin)))
                                        (>= lvl 2)         (Math/ceil (* (double raw-nx) (double cand-thin)))
                                        :else              raw-nx))]
                     (recur (rest rem) (+ off nx)
                            (conj out {:lvl lvl :ssz ssz :sp sp :th (thresh lvl)
                                       :nx nx :ny 1 :offset off
                                       :segs segs :stepf stepf
                                       :bendf (bend-frac lvl) :map-kind (level-map-kind lvl ssz)
                                       ;; ladder levels keep the liner side push and take
                                       ;; their elongation from local coherence (selong 0)
                                       :sideo 0.55 :selong 0.0 :band false})))))
        ;; the EDGE-BAND tier rides at index 0 (topmost) over the finished ladder.
        levels (band-prepend levels band)]
    {:nlev (clojure.core/count levels) :warp warp :scale scale :levels levels
     :total (reduce + 0 (map (fn [{:keys [nx ny]}] (* nx ny)) levels))
     ;; budget diagnostics: each detail tier's charge and the factor it was thinned by.
     ;; Both halves are needed to check a charge against what the tier paints — the
     ;; demands are the UNTHINNED pools' charge, emission comes from the thinned ones.
     :det-demand det-demand :cand-thin cand-thin
     :cov-demand cov-demand :det-budget det-budget
     :mid-demand mid-demand :fine-demand fine-demand :fine-thin fine-thin
     ;; the mid/fine tier boundary (lvl < broad-end is mid, >= is fine). Returned so a
     ;; consumer splitting emission by tier reads the SAME split the charge used —
     ;; -M:yield kept its own copy of the old nlev formula and silently misattributed
     ;; every tier the moment Detail stopped mapping onto 1+round(detail*6).
     :broad-end broad-end}))

;; forward references: these are defined below but used by the placement pass above.
;; A cold AOT compile resolves a file top-down, so without the declare `jolt -M:check`
;; on a clean checkout fails to resolve them (a warm ~/.jolt/aot-cache hides it).
(declare sample-fields sample-arr emit-levels)

(defn- efull-at
  "Nearest sample of the FULL-RES edge map (structure/full-edge). Nearest, not
   bilinear: the whole point of this map is that it is not smoothed, and a
   bilinear tap would put a 2px blur back on top of it."
  [ef x y]
  (let [H (long (:h ef)) W (long (:w ef))
        ^doubles e (:edge ef)
        r (max 0 (min (dec H) (long (Math/round (double x)))))
        c (max 0 (min (dec W) (long (Math/round (double y)))))]
    (aget e (+ (* r W) c))))

(defn- edge-snap
  "Move a fine-stroke position onto the local EDGE RIDGE: sample edge strength at
   p and at ±h across the local tangent, fit a parabola, step to its peak (clamped
   to ±h). Seeds scatter across a thin line by the placement noise; without the
   snap each stroke traces PARALLEL to the line at its own offset and a crisp
   1px line renders as a wobbly multi-strand braid.

   The quadratic is only a valid peak fit where the profile is CONCAVE (den < 0).
   On the convex shoulder of an edge (or a flat/linear stretch) the parabola's
   vertex is a MINIMUM: stepping to it moved the seed AWAY from the ridge by up to
   h·gain, pushing small detail strokes off their feature and across boundaries.
   A non-concave fit climbs toward the larger neighbour instead (a symmetric valley,
   such as the centre of a thin dark line, stays put).

   `gain` damps the corrector: the edge map is texel-quantized, so the full
   parabola step jitters. The SEED snap uses 0.65 (one-shot converge onto the
   ridge); liner-chain STEPS use 0.85 — a strong per-step corrector keeps a
   traced contour glued to its ridge instead of drifting parallel into a braid.
   When `ef` (the full-resolution edge map) is supplied, liner-scale snaps read
   it instead of the smoothed placement-map `:edge` channel, so a 1-3px feature's
   ridge is where the feature is, not where a 768px/box-blurred map put it."
  ([dmap nf x y h hd wd gain] (edge-snap dmap nf x y h hd wd gain nil))
  ([dmap nf x y h hd wd gain ef]
   (let [[th _] (sample-fields nf x y)
         nx (- (Math/sin th)) ny (Math/cos th)
         edge (fn [px py] (if ef (efull-at ef px py) (wavelet/edge-at dmap px py)))
         e0 (edge x y)
         ep (edge (+ x (* nx h)) (+ y (* ny h)))
         em (edge (- x (* nx h)) (- y (* ny h)))]
     (if (< (max e0 ep em) 0.12)
       [x y]
       (let [den (- (+ em ep) (* 2.0 e0))
             num (- em ep)
             d   (cond
                   (< den -1e-9) (max -1.0 (min 1.0 (/ num (* 2.0 den))))
                   (< num -1e-9) 1.0      ; convex shoulder: climb toward the higher side
                   (> num 1e-9)  -1.0
                   :else         0.0)]
         [(max 0.0 (min hd (+ x (* nx h d gain))))
          (max 0.0 (min wd (+ y (* ny h d gain))))])))))

(defn- map-at
  "Sample the placement map matched to a level's scale."
  [dmap kind x y]
  (cond
    (= kind :sharp) (wavelet/sharp-at dmap x y)
    (= kind :mid)   (wavelet/mid-at dmap x y)
    ;; the EDGE-BAND tier places off raw edge strength — UNNORMALIZED, unlike the
    ;; three wavelet bands (edge-at does not divide by dmax), so the GLSL twin must
    ;; route sel 3 through edgeAt rather than through mapAt's /u_dmax tail.
    (= kind :edge)  (wavelet/edge-at dmap x y)
    :else           (wavelet/detail-at dmap x y)))

(def ^:private run-taps 8)         ; probe budget each way; beyond ~2σ nothing is cropped anyway

(defn- edge-run
  "Distance (px) the ridge stays alive from (x,y) along ±(dx,dy), capped at
   `maxd`. Returns the SHORTER of the two directions: a stroke centred on its
   seed is cropped by whichever end runs out first.

   Reads the FULL-RES edge map, never a placement map. Measured on a line of
   text, :mid is saturated at 1.0 across the whole title and :edge stays over 0.6
   in the gaps — the flanking letters' energy is smeared across them — so every
   probe against those maps answers 'still alive' and nothing ever crops. The
   full-res map reads ~0.01 in the same 4px gap."
  [ef x y dx dy maxd]
  (let [maxd (double maxd)
        step (/ maxd (double run-taps))
        walk (fn [sgn]
               (loop [i 1]
                 (if (> i run-taps)
                   maxd
                   (let [d (* step (double i))
                         px (+ (double x) (* sgn d (double dx)))
                         py (+ (double y) (* sgn d (double dy)))]
                     (if (< (efull-at ef px py) edge-floor)
                       (- d step)          ; last tap that was still on the ridge
                       (recur (inc i)))))))]
    (min (walk 1.0) (walk -1.0))))

(defn- edge-near
  "MAX edge strength over the centre + 4 diagonal taps at radius d. A stroke of
   size ~d must answer for edges anywhere under its BODY, not just at its centre:
   centre-sampled Ev let daubs and chains seeded just off a silhouette escape the
   edge-band shrink/suppression and ribbon their soft mixed-colour bodies along
   it — the ghost veil around heads and shoulders."
  [dmap x y d]
  (max (wavelet/edge-at dmap x y)
       (wavelet/edge-at dmap (+ x d) (+ y d))
       (wavelet/edge-at dmap (- x d) (- y d))
       (wavelet/edge-at dmap (+ x d) (- y d))
       (wavelet/edge-at dmap (- x d) (+ y d))))

(defn- subject-at
  "Wavelet SUBJECTNESS at (x,y): how much detail density surrounds this spot.
   The smoothed aggregate detail (centre + 4 diagonal taps at radius r) finds the
   detailed subjects of the image; the raw centre term keeps thin isolated
   features (a wire against bokeh) alive. 0 = flat bokeh, 1 = detailed subject.
   Drives the bokeh-adaptive broad tier AND the mid/fine placement gate: splat
   size follows the wavelet's detail density — low detail = few big smooth
   daubs, high detail = many small precise strokes."
  [dmap x y r]
  (let [p0 (wavelet/detail-at dmap x y)
        ps (* 0.2 (+ p0
                     (wavelet/detail-at dmap (+ x r) (+ y r))
                     (wavelet/detail-at dmap (- x r) (- y r))
                     (wavelet/detail-at dmap (+ x r) (- y r))
                     (wavelet/detail-at dmap (- x r) (+ y r))))
        s  (min 1.0 (max 0.0 (/ (- ps 0.05) 0.30)))]
    (max s (min 1.0 (max 0.0 (/ (- p0 0.10) 0.35))))))


(defn- stroke-segments*
  "Emit one seed's splat segments — THE SHARED BRUSH-STROKE SPEC the GPU generation
   shader mirrors. A base seed (lvl 0) is a single full-alpha fill splat. A fine seed
   TRACES A BRUSH STROKE: `segs` segments stepped along the orientation field
   (the edge tangent — structure/tensor-eigen's minor eigenvector), each step
   direction kept sign-continuous (the field is undirected) and bent by smooth Perlin
   noise scaled by `curvature`, with size AND alpha tapering toward the tail — a brush
   line that fades out at the end, layered over the underpainting. `dirsign` picks
   which way along the tangent the stroke pulls (per-seed hash, so strokes alternate).
   `hb` (1.0 for base + the broadest detail level) selects the HEAVY blur as the
   stroke's smooth colour source — broad strokes carry colour smoothed at their own
   scale, so smooth gradients (bokeh, sky) reproduce without stroke banding.
   Every segment carries the chain HEAD's position (hx,hy) as its colour-sample
   point: ONE STROKE = ONE BRUSH-LOAD OF PAINT (per-segment colour sampling made
   edge strokes alternate the two sides' colours as centres jittered across the
   contour — a bright/dark bead necklace along every silhouette).
   Returns [rows reason]; each row carries
   [x y size D sn tn alpha theta coherence hb hx hy traw tcap selong rcap
    endf clip-dx clip-dy thin-ink] for splat-field."
  [nf dmap lvl {:keys [x y ssz D sn tn dirsign curvature stroke hd wd segs stepf bendf hb
                      traw sgate blur-px iw ih lth melt mkind gainv blurd-px bph sideo selong
                      tsz thin]}]
  (if (zero? (long lvl))
    (let [[th coh] (sample-fields nf x y)
          tcap (if (<= (long lvl) 1)
                 (* 0.60 (coverage-att (or tsz ssz)))
                 (spec-cap lvl ssz))]
      ;; melted bokeh daubs ROUND OFF (coherence → 0 kills the elongation and pulls
      ;; the colour toward the smooth blur): an elongated needle on a soft gradient
      ;; always reads as a directional streak, however faithful its colour.
      ;; base tier returns the SAME [rows reason] shape as the traced branch — a bare
      ;; row vector here made the call site read one row as the whole row list.
      [[[x y ssz D sn tn 1.0 th (* coh (- 1.0 (double melt))) hb x y traw tcap 0.0 0.0 1.0 0.0 0.0 0.0]] :base])
    (let [          ;; the BAND tier is opaque by ROLE, like the coverage tiers: it exists
                    ;; to COVER the outward bleed, and a glaze alpha there just averages
                    ;; the bleed back in at the exact spot it is meant to replace.
                    efull (:efull dmap)
                    tcap-row (if (<= (long lvl) 1)
                               (* 0.60 (coverage-att (or tsz ssz)))
                               (spec-cap lvl ssz))
                    ;; THIN-FEATURE ink: a stroke admitted by the thin signal exists to
                    ;; fill the feature's interior (dark letter stroke / bright finger),
                    ;; not to dry out like a contour trace. Keep it full-strength and
                    ;; stout so short chains actually cover the interior instead of
                    ;; leaving a wispy line: near-opaque body, muted head/tail taper,
                    ;; stouter cross-section (endf scaled down).
                    thin-ink? (boolean thin)
                    ;; a ridge only earns a clip plane when it sits on a LIVE edge; a
                    ;; band seed that found no edge within the snap probe is offset from
                    ;; its own starting point, not a boundary, and clipping there would
                    ;; cut the stroke in half for no reason.
                    ridge-live? (fn [rx ry]
                                  (if efull
                                    (>= (efull-at efull rx ry) 0.12)
                                    (>= (wavelet/edge-at dmap rx ry) 0.12)))
                    lal  (if (pos? (double selong)) 1.0 (level-alpha lvl ssz))
          ;; fine strokes snap onto the edge ridge at the seed and after every step
          ;; (predictor: tangent step; corrector: ridge snap) — the stroke GLUES to
          ;; the line it is painting instead of braiding beside it. THIN-FEATURE ink
          ;; is the exception: it starts INSIDE a thin glyph/finger and must fill that
          ;; interior, so it stays put instead of snapping to one of the two flanks
          ;; and taking a side (which also leaves its ridge clip at zero).
          snap? (and (>= (long lvl) 2) (not thin-ink?))
          ;; LINER discipline keys on the PHYSICAL stroke size, not the level index:
          ;; which level paints "fine detail" depends on the sliders (Mid at 0.6
          ;; makes levels 2-3 smaller than the lvl-4 liners at Fine 1.0). Any small
          ;; accent chain must follow the original detail exactly — momentum,
          ;; gentle ridge snap, line-hold, no Perlin — or it reads as waviness.
          liner? (liner-scale? lvl ssz)
          ;; the EDGE-BAND tier (selong > 0: born elongated rather than taking its
          ;; elongation from the local tensor). It restates ONE side of a boundary,
          ;; so unlike an ordinary liner it must take a side even on a soft ramp.
          band? (pos? (double selong))
          ;; NO tensor-coherence gate on chain length. It was tried (ramp segs 20%→100%
          ;; over coherence 0.30→0.60, on the theory that a "line" only exists where the
          ;; tensor is coherent) and it does not work, because coherence does not
          ;; discriminate: a smooth gradient is rank-1, i.e. perfectly ORIENTED, so bokeh
          ;; scores nearly as coherent as a hard contour. Measured over this repo's test
          ;; portrait — strong edge (edge-at>0.50) median coherence 0.95, FLAT (<0.08)
          ;; median 0.72, only 13.5% of flat points below 0.30. The gate was a no-op
          ;; where it was meant to act: removing it moved the render by 0.05/255.
          ;; A chain-length gate needs a signal that separates the two populations;
          ;; LINE-HOLD (the level's own placement map) already does that job per step.
          kmax (dec (long segs))
          ;; liner chains correct AGGRESSIVELY mid-stroke: the in-trace ridge corrector
          ;; runs at 0.85 (was 0.35) to keep a traced contour glued to its ridge instead
          ;; of drifting parallel into a braid. The SEED snap stays 0.65 (one-shot).
          sgain (if liner? 0.85 0.65)
          ;; the GEOMETRY snaps to the ridge, but the COLOUR samples the pre-snap
          ;; position: on-ridge colour is the two sides' mix — darker than either —
          ;; and painted along a silhouette it reads as a drawn OUTLINE. Pre-snap
          ;; seeds land on one side or the other, so contour strokes interleave the
          ;; two sides' actual colours and the edge blends like meeting paint.
          cx0 x cy0 y
          ;; CRISPNESS = SHARPNESS, not contrast (mirror gen). Probe ALL THREE rungs of
          ;; the ridge (no early-out) and keep the fraction of the total transition that
          ;; completes within h1: crisp? = d1 >= 0.75*dmax. A hard step / 1px-AA edge
          ;; reads d1~=d3 (ratio ~1 -> CRISP, two opaque paints meet, impasto kept); a
          ;; wide ramp reads d1<<d3 (ratio ~0.35 -> SOFT RAMP, no meeting line -> paint
          ;; the LOCAL colour, damp the body). Contrast-invariant, so an 8px and a 24px
          ;; ramp both classify soft — the fixture stays at the spec's 8px. dmax<0.15 ->
          ;; a thin LINE feature / flat, keep the on-ridge colour. Hoisted ahead of
          ;; edge-snap + the geometric side offset: it keys both.
          [nx0 ny0] (let [[t0 _] (sample-fields nf cx0 cy0)]
                      [(- (Math/sin t0)) (Math/cos t0)])
          h1 (max 1.75 (* 0.8 ssz))
          h2 (max 3.0 (* 1.5 ssz))
          h3 (max 5.0 (* 2.5 ssz))
          rung (fn [hh]
                 (let [[rp gp bp] (sample-arr blur-px iw ih (+ cx0 (* nx0 hh)) (+ cy0 (* ny0 hh)))
                       [rm gm bm] (sample-arr blur-px iw ih (- cx0 (* nx0 hh)) (- cy0 (* ny0 hh)))
                       d (max (Math/abs (- rp rm)) (Math/abs (- gp gm)) (Math/abs (- bp bm)))]
                   {:hh hh :rp rp :gp gp :bp bp :rm rm :gm gm :bm bm :d d}))
          r1 (rung h1)
          r2 (rung h2)
          r3 (rung h3)
          d1 (:d r1) d2 (:d r2) d3 (:d r3)
          dmax (max d1 d2 d3)
          crisp? (>= d1 (* 0.75 dmax))
          soft-ramp? (and (not crisp?) (>= dmax 0.15))
          dsides dmax
          disp h1
          rp (:rp r1) gp (:gp r1) bp (:bp r1)
          rm (:rm r1) gm (:gm r1) bm (:bm r1)
          [x y] (if snap? (edge-snap dmap nf x y 1.75 hd wd 0.65 (when liner? efull)) [x y])
          ridge-x x ridge-y y
          ;; IMPASTO meeting line: bodied liner strokes keep to THEIR side of the ridge.
          ;; Suppressed on a SOFT RAMP (side=0, no geometric backoff) — a gradient has no
          ;; meeting line to draw; thin-line/crisp edges keep today's displacement sign.
          ;; the BAND tier always takes a side — a soft silhouette is exactly where it
          ;; exists to work, and a band stroke with no side sits on the ridge and paints
          ;; the two sides' mix outward, which is the artifact itself. A seed that lands
          ;; exactly on the ridge (d≈0) falls back to its own direction hash, so the two
          ;; sides get restated in roughly equal numbers with no side detection at all.
          side (if (and snap? liner? (or band? (not soft-ramp?)))
                 (let [[th0 _] (sample-fields nf x y)
                       snx (- (Math/sin th0)) sny (Math/cos th0)
                       d   (+ (* (- cx0 x) snx) (* (- cy0 y) sny))]
                   (cond (> d 1e-9) 1.0
                         (< d -1e-9) -1.0
                         :else (if band? (double dirsign) 0.0)))
                 0.0)
          ;; how far off the ridge the stroke sits, in units of its own stdev. A liner
          ;; nudges 0.55σ (enough to keep to its side of a meeting line); the BAND is
          ;; pushed clear — at selong 2.6 its across-body σ is ssz/2.6, so even the
          ;; smallest push here (0.6·0.7 = 0.42σ_ssz ≈ 1.1σ across) keeps the stroke off
          ;; the ridge it restates. The push is jittered by the seed's bend hash (bendf
          ;; is 0 for the band, so bph is otherwise unused) so band strokes TILE the band
          ;; instead of stacking into one hard line — SQUARED, so the distribution
          ;; crowds the near zone: the measured outward excess falls off steeply with
          ;; distance (+19.8 luma at 1px, +2.8 at 10px), so uniform spreading spends most
          ;; of the tier's paint where there is least to cover.
          soff (if band?
                 (* (double sideo) (+ 0.6 (* 2.55 (double bph) (double bph))))
                 (double sideo))
          offset (fn [ox oy]
                   (if (zero? (double side))
                     [ox oy]
                     (let [[th0 _] (sample-fields nf ox oy)
                           snx (- (Math/sin th0)) sny (Math/cos th0)]
                       [(max 0.0 (min hd (+ ox (* (double side) soff ssz snx))))
                        (max 0.0 (min wd (+ oy (* (double side) soff ssz sny))))])))
          [x y] (offset x y)
          ;; RIDGE CLIP VECTOR: centre -> ridge, in image (row,col) px. Carried
          ;; through to the render shader (texel 3i+2 .zw) so a one-sided stroke
          ;; stops at the ridge instead of feathering its colour across the boundary.
          rdx (if (ridge-live? ridge-x ridge-y) (- (double ridge-x) (double x)) 0.0)
          rdy (if (ridge-live? ridge-x ridge-y) (- (double ridge-y) (double y)) 0.0)
          ;; the side sign relative to the stroke's MOTION frame: at the head the
          ;; motion perpendicular is dirsign·(field normal), so side·dirsign along
          ;; (−dy,dx) reproduces the head offset — and stays consistent through
          ;; field sign flips that would wobble a per-step θ resample.
          sidem (* (double side) (double dirsign))
          ;; BOUNDARY-SIDE BRUSH-LOAD: a chain running PARALLEL to a colour boundary
          ;; carries one brush-load for its whole span. Keyed on the crispness ladder:
          ;;  • no rung clears (dsides<0.15) → thin LINE feature, keep the on-ridge colour;
          ;;  • SOFT RAMP (h2/h3 only) → paint the LOCAL colour (bax=bay=0); a gradient
          ;;    has no uniform side colour near the ridge, so any off-ridge brush-load
          ;;    samples a colour absent where the stroke is painted (the dark rim on
          ;;    out-of-focus fingers). The body is damped separately.
          ;;  • a crisp GEOMETRIC side wins — the body was already offset toward that
          ;;    side, so the brush-load samples the SAME side and the meeting line is
          ;;    drawn by stroke geometry, not per-seed colour luck.
          ;;  • a crisp edge with no geometric side → the colour test, only at a genuine
          ;;    STEP edge (min dp dm < 0.3·dsides); else the on-ridge colour.
          [bax bay] (cond
                      thin-ink? [0.0 0.0]
                      (< dsides 0.15) [0.0 0.0]
                      soft-ramp? [0.0 0.0]
                      (not (zero? (double side)))
                      [(* (double side) disp nx0) (* (double side) disp ny0)]
                      :else (let [[r0 g0 b0] (sample-arr blur-px iw ih cx0 cy0)
                                  dp (max (Math/abs (- rp r0)) (Math/abs (- gp g0)) (Math/abs (- bp b0)))
                                  dm (max (Math/abs (- rm r0)) (Math/abs (- gm g0)) (Math/abs (- bm b0)))]
                              (if (< (min dp dm) (* 0.3 dsides))
                                (let [sidec (if (< dp dm) 1.0 -1.0)]
                                  [(* sidec disp nx0) (* sidec disp ny0)])
                                [0.0 0.0])))
          ;; the drift reference + probes read the FORGIVING box field (blurd-px):
          ;; on the razor-sharp bilateral paint field any probe wobble across a
          ;; boundary trips the lift instantly and dashes contour chains into beads
          ;; the drift reference belongs where the stroke actually STARTS. For a band
          ;; stroke that is the pushed-off-ridge head (x,y): referencing the pre-snap
          ;; seed, which can sit on the FAR side of the boundary, makes the chroma
          ;; backstop fire on step 1 and the band never traces at all.
          [hr hg hb0] (sample-arr blurd-px iw ih
                                  (if band? x (+ cx0 bax))
                                  (if band? y (+ cy0 bay)))]
      ;; detail? is a pure function of lvl, and BOTH the tracer loop below and
      ;; the FINALIZE block after it need it (wsl). It used to be bound inside
      ;; the loop body only, so the finalize reference resolved to nothing.
      (let [detail? (>= (long lvl) 2)
            traced (loop [k 0 px (double x) py (double y) cdx rdx cdy rdy dxp 0.0 dyp 0.0 fade 1.0 acc []]
                     (if (> k kmax)
                       [acc :cap]
                       (let [[th coh] (sample-fields nf px py)
                             dx0 (Math/cos th) dy0 (Math/sin th)
                             ev  (wavelet/edge-at dmap px py)
                             ;; FEATURE-FOLLOWING TRACER: a stroke ends where the FEATURE
                             ;; ends or turns — the way a person paints (the top of an eye is
                             ;; one line, the bottom another; a finger contour one long wavy
                             ;; line). These GEOMETRIC stops are a CLEAN break: no segment is
                             ;; emitted at the break, so a contour chunks into the strokes a
                             ;; draughtsman draws. They replace the old fixed-span cap and the
                             ;; TURN-KILL fade — length now follows the feature — and apply to
                             ;; ALL detail tiers (lvl>=2), not just liners. (mirror gen.)
                             geo (cond
                                   ;; thin-feature ink fills an interior: it is not
                                   ;; tracing a ridge, so it stops on colour change,
                                   ;; not on a ridge/corner test that cuts it off in
                                   ;; the middle of a glyph stroke
                                   thin-ink? nil
                                   (and detail? (pos? k) (< ev edge-floor)) :ridge
                                   (and detail? (pos? k) (< (Math/abs (+ (* dx0 dxp) (* dy0 dyp))) bend-cos)) :corner
                                   :else nil)]
                         (if geo
                           [acc geo]
                           (let [;; COLOUR is a BACKSTOP, not a stop signal. Along a real
                                 ;; feature the colour SHOULD change, so the two-tier dry-out
                                 ;; and the path-roughness (racc) accumulator — which fired
                                 ;; after 2-4 segments in detailed areas — WERE the "short
                                 ;; disjointed lines" artifact. Detail tiers keep only a HARD
                                 ;; stop at `runaway` (the stroke wandered into a foreign
                                 ;; colour region); the broad/coverage tiers keep their
                                 ;; two-tier dry-out unchanged. (mirror gen.)
                                 dmx (if (pos? k)
                                       (let [[br bg bb] (sample-arr blurd-px iw ih (+ px bax) (+ py bay))]
                                         (max (Math/abs (- br hr)) (Math/abs (- bg hg)) (Math/abs (- bb hb0))))
                                       0.0)
                                 chroma? (and detail? (pos? k) (> dmx (if thin-ink? 0.35 runaway)))
                                 fade (cond (not (pos? k)) fade
                                            chroma? 0.0
                                            detail? fade
                                            (> dmx 0.22) 0.0
                                            (> dmx 0.18) (* fade 0.4)
                                            :else fade)
                                 ;; LINE-HOLD stays — the one non-geometric stop. A liner that
                                 ;; walked off ITS OWN placement map has left the feature, so
                                 ;; lift. It reads the level's map (the right signal), unlike
                                 ;; tensor coherence, which does NOT discriminate a line from a
                                 ;; gradient (a ramp is rank-1 = perfectly oriented), so the old
                                 ;; coherence-follow fade guard is removed.
                                 mv  (if (and liner? (not thin-ink?) (pos? k))
                                       (* (map-at dmap mkind px py) (double gainv))
                                       1.0)
                                 lh? (and liner? (not thin-ink?) (pos? k) (< mv (* 0.35 (double lth))))
                                 fade (cond lh? 0.0
                                            (and liner? (not thin-ink?) (pos? k) (< mv (* 0.7 (double lth)))) (* fade 0.5)
                                            :else fade)]
                             (if (< fade 0.15)
                               [acc (cond chroma? :chroma lh? :line-hold :else :drift)]
                               (let [body (* (if liner?
                                               (min 1.0 (max 0.0 (/ (- ev 0.25) 0.45)))
                                               (+ 0.4 (* 0.6 (double sgate))))
                                             (if soft-ramp? 0.35 1.0))
                                     lal2 (+ lal (* (max 0.0 (- 0.9 lal)) body))
                                     ;; store the tt-INDEPENDENT per-step state; the BOTH-ENDS
                                     ;; taper is finalized after the loop against the ACTUAL
                                     ;; traced length, so a corner-broken stroke still gets a
                                     ;; full head->tail profile instead of a truncated one.
                                     pre [k px py D sn tn th (* coh (- 1.0 (double melt))) hb body lal2 fade cdx cdy]
                                     bend (* (double curvature) 0.9 (double bendf)
                                             (min 1.0 (max 0.0 (/ (- (double ssz) 2.5) 2.5)))
                                             (- 1.0 (* 0.7 coh))
                                             (- 1.0 (min 1.0 (max 0.0 (/ (- ev 0.3) 0.3))))
                                             (- (noise/noise2 (+ (* 0.05 px) (* 89.0 (double bph)))
                                                              (+ (* 0.05 py) (* 57.0 (double bph)))) 0.5))
                                     cb (Math/cos bend) sb (Math/sin bend)
                                     sgn (if (zero? k) (double dirsign)
                                             (if (neg? (+ (* dx0 dxp) (* dy0 dyp))) -1.0 1.0))
                                     dx1 (* sgn dx0) dy1 (* sgn dy0)
                                     dx (- (* cb dx1) (* sb dy1)) dy (+ (* sb dx1) (* cb dy1))
                                     [dx dy] (if (and liner? (pos? k))
                                               (let [mx (+ (* 0.35 dx) (* 0.65 dxp))
                                                     my (+ (* 0.35 dy) (* 0.65 dyp))
                                                     ml (Math/sqrt (+ (* mx mx) (* my my)))]
                                                 (if (> ml 1e-6) [(/ mx ml) (/ my ml)] [dx dy]))
                                               [dx dy])
                                     L  (* ssz (double stepf))
                                     nx0 (max 0.0 (min hd (+ px (* L dx))))
                                     ny0 (max 0.0 (min wd (+ py (* L dy))))
                                     [nx1 ny1] (if snap? (edge-snap dmap nf nx0 ny0 1.75 hd wd sgain (when liner? efull)) [nx0 ny0])
                                     [nx2 ny2] (if (zero? (double side))
                                                 [nx1 ny1]
                                                 [(max 0.0 (min hd (+ nx1 (* sidem soff ssz (- dy)))))
                                                  (max 0.0 (min wd (+ ny1 (* sidem soff ssz dx))))])
                                     live? (ridge-live? nx1 ny1)
                                     nclip-x (if live? (- (double nx1) (double nx2)) 0.0)
                                     nclip-y (if live? (- (double ny1) (double ny2)) 0.0)]
                                 (recur (inc k) nx2 ny2 nclip-x nclip-y
                                        dx dy fade (conj acc pre)))))))))]
        ;; FINALIZE: taper follows the ACTUAL traced length. A stroke that stopped at a corner
        ;; still gets a full head->tail profile (tt = k/(finalLen-1)), not the truncated profile
        ;; the old tt=k/kmax gave when geometry ended the chain early. (mirror gen two-phase.)
        (let [[pre-records reason] traced
              n (count pre-records)
              denom (double (max 1 (dec n)))
              rows (mapv (fn [pr]
                           (let [[k px py D0 sn0 tn0 th chb hb body lal2 fadep cdx cdy] pr
                                 tt (/ (double k) denom)
                                 ;; END ROUNDING: ease the stroke's ellipse elongation
                                 ;; toward a circle at both ends of the chain, so the tips
                                 ;; read as rounded brush caps instead of pointed leaves.
                                 ;; Full elongation in the body; 0 at tt=0 and tt=1.
                                 ;; Thin-feature ink also scales the whole profile down to
                                 ;; a stouter cross-section so it fills the feature width.
                                 endf (* (let [u (min 1.0 (/ tt 0.25)) s (* u u (- 3.0 (* 2.0 u)))] s)
                                         (let [u (min 1.0 (/ (- 1.0 tt) 0.25)) s (* u u (- 3.0 (* 2.0 u)))] s)
                                         (if thin-ink? 0.35 1.0))
                                 hw (let [u (min 1.0 (/ tt 0.18)) s (* u u (- 3.0 (* 2.0 u)))]
                                      (cond thin-ink? (+ 0.92 (* 0.08 s))
                                            liner?     (+ 0.8 (* 0.2 s))
                                            :else      (+ 0.55 (* 0.45 s))))
                                 ha (let [u (min 1.0 (/ tt 0.15)) s (* u u (- 3.0 (* 2.0 u)))]
                                      (cond thin-ink? (+ 0.95 (* 0.05 s))
                                            liner?     (+ 0.75 (* 0.25 s))
                                            :else      (+ 0.5 (* 0.5 s))))
                                 ;; PRESSURE: each stroke gets its own pressure curve
                                 ;; (mean 0.45 width / 0.65 alpha tail shrink, modulated
                                 ;; by the seed phase so strokes stay varied). Thin ink
                                 ;; keeps a nearly full tail so short glyph chains stay dark.
                                 tailw (if thin-ink? 0.12 (+ 0.30 (* 0.30 (double bph))))
                                 taila (if thin-ink? 0.24 (+ 0.50 (* 0.30 (double bph))))
                                 sz (* ssz (- 1.0 (* tailw tt (Math/sqrt tt))) hw
                                        (if thin-ink? 1.15 1.0))
                                 al (* (if thin-ink? 1.0 lal2) fadep (- 1.0 (* taila tt tt)) ha)
                                 ;; DETAIL tiers RE-LOAD colour each segment (wsl=1): one
                                 ;; brush-load per stroke is right for a gestural mark, but
                                 ;; at detail scale (ssz~2.2, ~4 segs = 8px) it drags the
                                 ;; head's colour onto the next feature (nostril, philtrum
                                 ;; and lip line are 3-5px apart on a face).
                                 wsl (cond soft-ramp? 1.0 detail? 1.0
                                           (pos? (double melt)) (* 0.85 (double melt) tt) :else 0.0)
                                 ;; the perpendicular offset escapes the AA ramp for a stroke
                                 ;; CARRYING one brush-load across its length (wsl<1). A tier
                                 ;; that RE-LOADS colour every segment (wsl=1) samples its OWN
                                 ;; position; the fixed offset there reads the dark ground along
                                 ;; a lit edge (the dark line through a finger), so it drops for
                                 ;; carried loads only.
                                 obx (* (double bax) (double (if (< wsl 1.0) 1.0 0.0)))
                                 oby (* (double bay) (double (if (< wsl 1.0) 1.0 0.0)))
                                 cxs (+ cx0 obx (* wsl (- (double px) (double cx0))))
                                 cys (+ cy0 oby (* wsl (- (double py) (double cy0))))]
                             [px py sz D0 sn0 tn0 al th chb hb cxs cys traw tcap-row selong (if detail? 1.0 0.0) endf cdx cdy (if thin-ink? 1.0 0.0)]))
                         pre-records)]
          [rows reason])))))

;; Front door for stroke-segments*: the per-seed parameters arrive as ONE options
;; map (both production call sites in emit-levels and band-paint-per-candidate).
;; The pre-map POSITIONAL spelling — x y ssz D sn tn dirsign curvature stroke hd
;; wd segs stepf bendf hb traw sgate blur-px iw ih lth melt mkind gainv blurd-px
;; bph sideo selong, in that order after `lvl` — is still accepted (count-checked)
;; so the var-quote tests in seed_test keep working unchanged. Anything else is a
;; programming error, said plainly.
(defn- stroke-segments
  [nf dmap lvl & args]
  (stroke-segments* nf dmap lvl
                    (cond
                      (map? (first args)) (first args)
                      (= 28 (count args)) (zipmap (map keyword '[x y ssz D sn tn dirsign curvature
                                                                 stroke hd wd segs stepf bendf hb traw
                                                                 sgate blur-px iw ih lth melt mkind gainv
                                                                 blurd-px bph sideo selong])
                                                  args)
                      :else (throw (ex-info "stroke-segments: pass one options map, or exactly the 28 positional parameters"
                                            {:positional-count (count args)})))))

(defn- stub-glaze
  "Judge a traced chain by WHY it stopped, not how long it got. A feature-following
   stroke that ended at a corner or where its ridge died is a COMPLETE short stroke
   (the top of an eye is one line, the bottom another) and paints at full alpha. Only
   a chain that died to the chroma BACKSTOP — it wandered into a foreign colour
   region, i.e. it FAILED to follow a feature — is demoted to glaze (×0.5): the old
   length test halved exactly the short corner-strokes that are now the wanted effect.
   A standalone helper (NOT a let-wrap around the trace loop — demoting that loop out
   of tail position sent the jolt compiler pathological)."
  [lvl reason rows]
  (if (and (>= (long lvl) 2) (= reason :chroma))
    (mapv (fn [r] (assoc r 6 (* 0.5 (double (nth r 6))))) rows)
    rows))

(defn band-paint-per-candidate
  "Measure the edge-band tier's REALIZED paint per candidate cell on this image:
   probe seeds drawn from the same hashed stream the tier uses (poshash(i, band-lvl,
   29/31)) are run through the real edge gate (dithered band-th, subject-gated) and
   the real tracer (stroke-segments), and the result is the mean emitted segments
   PER PROBE — P(survive) x E[trace | survive] in one number. band-level charges
   nx x this and caps nx at band-share·budget / this, so the tier's budget slice is
   its measured paint, never the nominal model.

   Why a measurement and not a map statistic: the trace's chroma-runaway stop reads
   the COLOUR field, which no placement map carries, and it dominates exactly where
   the ridge-density statistic says traces should run long — on the 256x256 8px
   full-contrast checker the ridge is alive everywhere (q = 0.93 at edge-floor) yet
   traces die at ~2.4 segs, while the low-contrast budget fixture at q = 1.0 runs
   them to the 32 cap. Every placement map is normalized (per-image max or
   local-relative), so absolute contrast — the thing that fires the chroma stop —
   is invisible to them. Only running the tracer separates the two.

   Reference controls (ssz 1.5 mid-range, variation/detail/stroke/curvature neutral,
   broad 1 so bgate = 1): ppc is per-candidate, so it is independent of the budget
   and the strength dial; the remaining control dependence is second-order. Callers
   pass the orientation field pre-blended (with-swirl prep-noise 1.0) so every
   caller measures the same number. Deterministic: same image, same probes.

   The probe count, the probe stdev and those reference controls are band-probe-spec's
   — gen/probe-band-ppc! runs the same spec through the geometry shader for the GPU
   field path, and a second copy of any of them would silently measure something else."
  [dmap nf blur-px blurd-px H W]
  (let [probes band-probes
        ssz    band-probe-ssz
        rr     (/ (double H) 24.0)
        hd     (double (dec H))
        wd     (double (dec W))
        stepf  (step-frac band-lvl)
        total  (loop [i 0 acc 0]
                 (if (== i probes)
                   acc
                   (let [cx    (* (double H) (poshash i band-lvl 29))
                         cy    (* (double W) (poshash i band-lvl 31))
                         sgate (subject-at dmap cx cy rr)
                         gain  (+ 0.25 (* 0.75 sgate))
                         dv    (map-at dmap :edge cx cy)
                         thd   (* (double band-th)
                                  (+ 0.75 (* 0.5 (hash01 (+ (* i 43) band-lvl) 0 19))))]
                     (if (< (* dv gain) thd)
                       (recur (inc i) acc)
                       (let [Ev    (wavelet/edge-at dmap cx cy)
                             szf   (max 0.75 (+ 1.0 (* 0.5 (- (hash01 (+ (* i 31) band-lvl) 0 11) 0.5))))
                             cssz  (* ssz szf (- 1.0 (* (min 0.7 (* 0.1 (max 1.0 (/ (* ssz szf) 8.0)))) Ev)))
                             D     (min 1.0 (* dv 2.2))
                             tn    (* 0.15 (- (hash01 (+ (* i 37) band-lvl) 0 13) 0.5))
                             ds    (if (< (hash01 (+ (* i 41) band-lvl) 0 17) 0.5) 1.0 -1.0)
                             traw  (density-scaled-traw band-lvl (raw-floor band-lvl cssz)
                                                        (wavelet/sharp-at dmap cx cy))
                             [rows _] (stroke-segments
                                       nf dmap band-lvl
                                       {:x (max 0.0 (min hd cx)) :y (max 0.0 (min wd cy))
                                        :ssz cssz :D D
                                        :sn (- (hash01 (+ (* i 31) band-lvl) 0 11) 0.5)
                                        :tn tn :dirsign ds :curvature 0.5
                                        :stroke 2.0 :hd hd :wd wd :segs max-segs :stepf stepf
                                        :bendf 0.0 :hb 0.0 :traw traw :sgate sgate :blur-px blur-px
                                        :iw W :ih H :lth band-th :melt 0.0 :mkind :edge :gainv gain
                                        :blurd-px blurd-px
                                        :bph (hash01 (+ (* i 67) band-lvl) 0 53)
                                        :sideo (double band-sideo) :selong (double band-se)})]
                         (recur (inc i) (+ acc (count rows))))))))]
    (/ (double total) (double probes))))

(defn- emit-levels
  "COARSE-TO-FINE placement: a base layer of large splats that FULLY COVERS the image —
   spacing < stdev ⇒ heavy overlap, so the (black) background can never show through — then
   progressively finer layers, each placed only where the wavelet detail is high enough, so
   detail accumulates ON TOP of an unbroken underpainting. There is no cell grid, so no cell
   facets; each splat's orientation/colour come from the flow + detail fields.

   Takes an EXPLICIT levels vector — the emission reduce split out of layered-means so the
   yield probe (tier-probe-yields) can run the SAME gate + tracer over a small sample:
   the probe feeds it the fallback ladder with the detail tiers' nx reduced to probe
   counts and counts the emitted segments per tier. layered-means is layer-params followed
   by this, with the caller's levels."
  [dmap nf levels detail variation curvature stroke swirl tier-muls warp H W blur-px blurd-px blurh-px]
  (let [hd   (double (dec (long H))) wd (double (dec (long W)))
        iw   (long W) ih (long H)
        swirl (double swirl)
        deff (fn [D] (min 1.0 (* (double detail) (double D) 2.2)))
        rr   (/ (double H) 24.0)                    ; subjectness tap radius
        bmul (double (nth tier-muls 0))
        bmin (min 1.0 bmul)]
    (persistent!
      (reduce
        (fn [acc [idx {:keys [lvl ssz sp th nx ny segs stepf bendf map-kind sideo selong]}]]
          (loop [i 0 acc acc]
            (if (>= i nx)
              acc
              (recur (inc i)
                (loop [j 0 acc acc]
                  (if (>= j ny)
                    acc
                    (let [;; white-noise candidate position — AVALANCHE-hashed (a linear
                          ;; hash here lays the points on Marsaglia lines), in-bounds
                          cx (* (double H) (poshash i lvl 29))
                          cy (* (double W) (poshash i lvl 31))]
                    (let [;; wavelet subjectness (LOCAL-relative): gates mid/fine
                            ;; placement — splat size follows the wavelet's local
                            ;; detail density, so dark low-contrast texture still
                            ;; receives strokes.
                            sgate (subject-at dmap cx cy rr)
                            ;; ABSOLUTE subjectness: drives the bokeh-adaptive broad
                            ;; tier. The local-relative gate saturates to 1 on smooth
                            ;; bokeh (its normalization amplifies sensor noise), which
                            ;; made Broad growth/thinning/melt inert exactly where
                            ;; they exist to act.
                            sabs  (wavelet/subject-abs-at dmap cx cy)
                            ;; the Broad growth is gated by the whole GROWN FOOTPRINT,
                            ;; not just the centre: a daub centred 25px out in the bokeh
                            ;; reads flat there, grows ×2.5, and its body reaches back
                            ;; across the silhouette — a wash veil over the subject's rim
                            ;; that gets worse the higher Broad goes. The subject map is
                            ;; wide (box-blurred), so 8 sparse taps at the grown radius
                            ;; can't miss a nearby subject the way thin edge-band taps do.
                            sfoot (if (and (<= (long lvl) 1) (> bmul 1.0))
                                    (let [m0 (+ 1.0 (* (- bmul 1.0) (- 1.0 sabs)))
                                          d  (* 1.2 ssz m0)
                                          dd (* 0.7071 d)
                                          sa (fn [x y] (wavelet/subject-abs-at dmap x y))]
                                      (max sabs
                                           (sa (+ cx d) cy) (sa (- cx d) cy)
                                           (sa cx (+ cy d)) (sa cx (- cy d))
                                           (sa (+ cx dd) (+ cy dd)) (sa (- cx dd) (- cy dd))
                                           (sa (+ cx dd) (- cy dd)) (sa (- cx dd) (+ cy dd))))
                                    sabs)
                            mloc  (+ 1.0 (* (- bmul 1.0) (- 1.0 sfoot)))
                            ;; broad tier: flat regions thin candidates by (bmin/m)² as
                            ;; the kept seeds grow ×m — few LARGE daubs = smooth bokeh;
                            ;; at full subjectness m=1 and the Broad dial has no effect.
                            thin? (and (<= (long lvl) 1)
                                       (let [pr (/ bmin mloc)]
                                         (>= (hash01 (+ (* i 61) lvl) j 43) (* pr pr))))
                            ;; mid/fine strokes belong where the wavelets see detail:
                            ;; their map value is gated by subjectness so flat bokeh
                            ;; keeps only the big smooth daubs. The ABSOLUTE gate
                            ;; rides the Broad slider: past 1.0 it thins mid/fine
                            ;; marks out of truly flat regions (isolated dark flecks
                            ;; on a melted wash), leaving them at Broad ≤ 1 where
                            ;; visible strokes are the wanted effect.
                            ;; SQUARED: the linear form bottomed out around 0.55 — never
                            ;; enough to actually stop accents whose locally-normalized
                            ;; maps light up on bokeh noise. Squaring lets the gate reach
                            ;; blocking strength as Broad rises while staying exactly 1 at
                            ;; Broad ≤ 1. It also gates LEVEL 1 now: the level-1 chains
                            ;; were the fibrous filament texture covering empty regions.
                            bgate (let [g (- 1.0 (* (min 1.0 (max 0.0 (/ (- bmul 1.0) 1.5)))
                                                    (- 1.0 (min 1.0 (/ sabs 0.35)))))]
                                    (* g g))
                            gain  (cond (>= (long lvl) 2) (* (+ 0.25 (* 0.75 sgate)) bgate)
                                        (== (long lvl) 1) bgate
                                        :else 1.0)
                            ;; each level reads the map matched to ITS scale: the finest
                            ;; levels use the sharp fine-band map so they land on (and
                            ;; preserve) small structure the smoothed aggregate blurs away.
                            ;; The cutoff is DITHERED ±25% per seed — a hard threshold on
                            ;; a map oscillating around it dashes contours into beads.
                            dv (map-at dmap map-kind cx cy)
                            thd (* th (+ 0.75 (* 0.5 (hash01 (+ (* i 43) lvl) j 19))))
                            ;; THIN-FEATURE admission (mirror gen GS, see thin-gain): the
                            ;; fine tier's detail map is silent inside a thin shape — a
                            ;; bright finger on dark or the dark stroke of a letter on
                            ;; white — so admit it where bilateral and dominant blur
                            ;; disagree, in EITHER polarity (abs lum difference). The
                            ;; dither turns the knife edge into a density ramp. Scale-
                            ;; matched: only liner-scale strokes (ssz < 3.5) fill a thin
                            ;; feature; a fat stroke would blob across it.
                            tbrgb (sample-arr blur-px iw ih cx cy)
                            thrgb (sample-arr blurh-px iw ih cx cy)
                            tlum (+ (* 0.2126 (nth tbrgb 0)) (* 0.7152 (nth tbrgb 1)) (* 0.0722 (nth tbrgb 2)))
                            hlum (+ (* 0.2126 (nth thrgb 0)) (* 0.7152 (nth thrgb 1)) (* 0.0722 (nth thrgb 2)))
                            thp (* thin-gain (Math/abs (- tlum hlum)))
                            ;; The edge-band overlay owns silhouettes, not thin-feature
                            ;; interiors: exclude it (:selong > 0 marks the band slot).
                            thin-admit? (and (liner-scale? lvl ssz)
                                             (not (pos? (double (or selong 0.0))))
                                             (< (hash01 (+ (* i 59) lvl) j 59) thp))
                            ;; SUBDIVISION (broad/mid tiers only): skip if the next-finer
                            ;; level (previous entry — levels are finest-first) claims
                            ;; this cell, dithered like the threshold so the handoff
                            ;; interleaves. From level 3 up there is NO claim — the fine
                            ;; glazes overlap the mid strokes and mix instead of
                            ;; replacing them.
                            claimed? (and (pos? (long lvl)) (<= (long lvl) 2) (pos? (long idx))
                                          (let [fl (nth levels (dec (long idx)))]
                                            ;; the EDGE-BAND tier is NOT a rung of the
                                            ;; ladder — it overlays it — so it never
                                            ;; claims a cell away from the level below.
                                            (and (not (:band fl))
                                                 ;; the finer level is always ≥2, so its
                                                 ;; claim carries the same subject gate
                                                 (let [fdv (* (map-at dmap (:map-kind fl) cx cy)
                                                              (+ 0.25 (* 0.75 sgate)) bgate)]
                                                   (>= fdv (* (:th fl)
                                                              (+ 0.75 (* 0.5 (hash01 (+ (* i 47) lvl) j 23)))))))))]
                         (if (or thin?
                                 (and (pos? (long lvl)) (or claimed? (and (not thin-admit?) (< (* dv gain) thd)))))
                           (recur (inc j) acc)      ; thinned bokeh / not detailed enough
                          (let [;; bokeh-adaptive broad size: kept flat-region daubs grow ×m
                            ssz (if (<= (long lvl) 1) (* ssz mloc) ssz)
                            ;; hashed positions need no jitter — they ARE the noise
                            x  cx y cy
                            D  (deff dv)
                            ;; flat-region warp breaks any residual level lattice;
                            ;; detail strokes (D≈1) stay put → faithful edges. The liner
                            ;; tier gets NO warp at all — fine seeds must land exactly on
                            ;; the detail they trace (see bend-frac). Swirl picks the
                            ;; displacement's spatial coherence (warp-noise): Perlin at 1,
                            ;; the seed's own hash at 0 — same amplitude either way.
                            aw (if (liner-scale? lvl ssz) 0.0 (* warp (- 1.0 D) ssz))
                            x2 (if (< aw 0.2) x
                                 (+ x (* aw (warp-noise swirl i lvl 61
                                                        (* 0.06 x) (* 0.06 y)))))
                            y2 (if (< aw 0.2) y
                                 (+ y (* aw (warp-noise swirl i lvl 67
                                                        (+ 41.3 (* 0.06 x)) (+ 17.9 (* 0.06 y))))))
                            sn0 (- (hash01 (+ (* i 31) lvl) j 11) 0.5)
                            ;; MELT: how much a flat-region broad stroke should sink into
                            ;; the wash. Grows only past Broad 1.0 (below that, strokes
                            ;; are the wanted effect) and only where FOOTPRINT subjectness
                            ;; is low: strokes touching a subject keep their identity.
                            melt (if (<= (long lvl) 1)
                                   (* (min 1.0 (max 0.0 (/ (- bmul 1.0) 1.5)))
                                      (- 1.0 sfoot))
                                   0.0)
                            ;; size jitter applies at SEED level to the whole chain —
                            ;; segment size AND step together — so chains stay
                            ;; self-overlapping at any Variation (per-segment size
                            ;; jitter with a fixed step beaded strokes into dotted
                            ;; pearls). Broad levels keep 40% (base coverage), muted
                            ;; further by melt — a wash has no per-stroke identity.
                            ;; the shrink side is CLAMPED at 0.75: strokes jittered far
                            ;; below their level's size land at the bottom of the
                            ;; hardness ramp and render as isolated hard pearls along
                            ;; edges — variety comes from growing, not vanishing.
                            szf (max 0.75 (+ 1.0 (* variation sn0
                                                    (if (<= (long lvl) 1) (* 0.4 (- 1.0 melt)) 1.0))))
                            ;; near a strong edge the mid fill levels don't paint (their
                            ;; boundary-band chains ribbon mixed colour along silhouettes
                            ;; as a ghost veil) and base daubs SHRINK so their soft tails
                            ;; can't reach across the silhouette. Sensed over the stroke's
                            ;; FOOTPRINT (taps at 0.75·size), not just its centre.
                            Ev (if (<= (long lvl) 3)
                                 (edge-near dmap cx cy (* 0.75 ssz))
                                 (wavelet/edge-at dmap cx cy))
                            ;; the chain's FINAL stdev: seed jitter × the σ-aware
                            ;; near-edge shrink (small strokes keep the gentle old
                            ;; coefficients — base coverage still reaches the boundary —
                            ;; but past ~8px a daub centred on a thin bright feature
                            ;; shrinks toward the feature scale instead of ghosting
                            ;; its colour across the silhouette, capped 0.7).
                            cssz (* ssz szf (- 1.0 (* (min 0.7
                                                           (* (cond (zero? (long lvl)) 0.25
                                                                    (<= (long lvl) 3) 0.45
                                                                    :else 0.1)
                                                              (max 1.0 (/ (* ssz szf) 8.0))))
                                                      Ev)))
                            ;; tone jitter follows the PHYSICAL stroke scale, not the
                            ;; level index: broad fills keep 25% (melt-muted), and any
                            ;; small mark keeps 15% regardless of which level painted it
                            ;; — which level is "fine" depends on the sliders, and full
                            ;; jitter on small strokes beads contours into speckle.
                            tn (* (let [l (long lvl)]
                                    (cond (<= l 1) (* 0.25 (- 1.0 melt))
                                          (>= l 4) 0.15
                                          :else (+ 0.15 (* 0.85 (min 1.0 (max 0.0 (/ (- cssz 2.5) 2.5)))))))
                                  (- (hash01 (+ (* i 37) lvl) j 13) 0.5))
                            ds (if (< (hash01 (+ (* i 41) lvl) j 17) 0.5) 1.0 -1.0)
                            ;; keep centres in-bounds so no budget is wasted off-screen
                            ;; (edges stay covered by the splats' tails).
                            emitted (if (and (or (== (long lvl) 1) (== (long lvl) 2))
                                             (> Ev 0.45)
                                             ;; dithered — a few mid strokes still fill
                                             ;; the edge band so fine contour strokes sit
                                             ;; IN paint, but level 1's chains are OPAQUE
                                             ;; heavy-blur ribbons, so they suppress at
                                             ;; 90% vs level 2's 75%. Level 3 stays: it
                                             ;; carries text/eye-scale features; near
                                             ;; edges it shrinks hard (below) instead.
                                             (< (hash01 (+ (* i 53) lvl) j 37)
                                                (if (== (long lvl) 1) 0.9 0.75)))
                                      []
                                      (let [[rows reason] (stroke-segments nf dmap lvl
                                                                                              {:x (max 0.0 (min hd x2)) :y (max 0.0 (min wd y2))
                                                                                               :ssz cssz
                                                                                               :D D :sn sn0 :tn tn :dirsign ds
                                                                                               :tsz (* (double ssz) (double szf))
                                                                                               :thin thin-admit?
                                                                                               :curvature curvature :stroke stroke :hd hd :wd wd
                                                                                               :segs segs :stepf stepf :bendf bendf
                                                                                               :hb (if (<= (long lvl) 1) 1.0 0.0)
                                                                                                ;; fine colour rawness follows the LOCAL FINE-DETAIL
                                                                                                ;; DENSITY (:sharp) — in a crowded region a single
                                                                                                ;; raw sample is unreliable, so trust the region more.
                                                                                                ;; Keyed on cssz, the PER-STROKE size, because that is
                                                                                                ;; what the GS uses (ssz2); the level's nominal ssz put
                                                                                                ;; the two paths in different buckets of the 1.5/3.5/8.0
                                                                                                ;; ladder for the same stroke.
                                                                                                :traw (density-scaled-traw lvl (raw-floor lvl cssz)
                                                                                                                     (wavelet/sharp-at dmap cx cy))
                                                                                                :sgate sgate :blur-px blur-px :iw iw :ih ih
                                                                                                :lth th :melt melt :mkind map-kind :gainv gain
                                                                                                :blurd-px blurd-px :bph (hash01 (+ (* i 67) lvl) j 53)
                                                                                                :sideo (double sideo) :selong (double selong)})]
                                        (stub-glaze lvl reason rows)))]
                        (recur (inc j) (reduce conj! acc emitted))))))))))))
        (transient [])
        (map-indexed vector levels)))))

(defn- layered-means
  "Per-level geometry (ssz/sp/th/nx/ny, budget scale, finest-first order) comes from
   `layer-params` — the same spec the GPU generation pass consumes, so the two paths place
   identical cells — then emit-levels walks them on the CPU: threshold-test each cell,
   jitter + Perlin-warp the surviving seed, then hand it to `stroke-segments` (base fill vs
   traced brush stroke). Emits [x y size D sn tn alpha theta coherence] per SEGMENT.
   The variadic probe (see layer-params) measures the detail tiers' realized
   paint-per-candidate at the fallback ladder's own geometry before the budget is solved,
   so the demand charges the emission instead of the fitted constants."
  [dmap nf detail size variation curvature stroke swirl tier-muls count H W blur-px blurd-px blurh-px]
  (let [{:keys [warp levels]} (layer-params dmap detail size variation curvature stroke tier-muls count H W
                                            (fn [probe-ready broad-end H W]
                                              ;; (:levels …), not the whole map — geom is a
                                              ;; levels SEQUENCE (tier-probe-passes filters
                                              ;; it and reads :lvl per entry). The GPU
                                              ;; closure in gen/generate! already does this.
                                              (tier-probe-yields dmap nf blur-px blurd-px blurh-px
                                                                 (:levels probe-ready)
                                                                 broad-end tier-probe-count
                                                                 (:warp probe-ready)
                                                                 detail variation curvature stroke swirl
                                                                 tier-muls H W)))]
    (emit-levels dmap nf levels detail variation curvature stroke swirl tier-muls warp H W
                 blur-px blurd-px blurh-px)))

;; precomputed smooth Perlin fields (flow angle, size, tone)
;; noise2 is ~30 ops; calling it 4× per splat over ~14k splats dominated the render.
;; The fields are smooth (low frequency), so precomputing them at the tensor resolution
;; once and sampling (a cheap aget) per splat is visually identical and far faster.

(defn prep-noise
  "Precompute, at `sfield`'s tensor resolution, the per-POSITION stroke orientation
   field: the final blended orientation (edge-seeded flow + Perlin fill + sharp edge)
   stored as its DOUBLE-ANGLE components cos(2θ)/sin(2θ) — the representation that
   interpolates correctly for undirected orientations (0 ≡ π) — plus the coherence.
   Storing components instead of the raw angle lets sample-fields (and the GPU's
   texture fetch) blend BILINEARLY between texels: nearest-neighbour sampling of a
   coarse angle grid stair-steps stroke orientation along every contour, which reads
   as a regular sawtooth/zipper in the render. Per-stroke size/tone jitter is NOT a
   field any more — it's per-seed hash01 in layered-means (jitter should be
   independent per stroke, not spatially smooth).

   BOTH ends of the Swirl dial are baked: :c2/:s2 carry the orientation WITH the Perlin
   flow swirl (Swirl 1 — the shipped look) and :c2s/:s2s the same blend with the swirl
   removed, i.e. the edge-seeded diffused flow alone (Swirl 0). The dial then mixes two
   precomputed fields (see with-swirl) instead of re-baking one: the two noise2 calls per
   texel cost 2.3s on a 1MP photo, far past a live slider drag, while the swirl-free pair
   rides along for the price of one more blend. Returns
   {:h :w :src-h :src-w :c2 :s2 :c2s :s2s :coherence}."
  [sfield]
  (let [H (:h sfield) W (:w sfield)
        srch (double (or (:src-h sfield) H)) srcw (double (or (:src-w sfield) W))
        n (* H W) fs 0.004
        ^doubles s-theta (:theta sfield) ^doubles s-coh (:coherence sfield)
        ^doubles f-theta (:flow-theta sfield) ^doubles f-str (:flow-str sfield)
        c2 (double-array n) s2 (double-array n) cohr (double-array n)
        c2s (double-array n) s2s (double-array n)]
    ;; rows are independent (each writes only its own idx range), so the Perlin
    ;; bake — the two noise2 calls per texel the docstring costs at 2.3s — bands
    ;; across threads. Same values, same places (splat-painter.fields-test).
    (par/dobands! H (* H W)
     (fn [xlo xhi]
      (dotimes [xoff (- (long xhi) (long xlo))]
       (let [xi (+ (long xlo) xoff)]
        (dotimes [yi W]
          (let [idx (+ (* xi W) yi)
              x (* xi (/ srch H)) y (* yi (/ srcw W))
              fvx (- (noise/noise2 (* x fs) (* y fs)) 0.5)
              fvy (- (noise/noise2 (+ (* x fs) 137.0) (+ (* y fs) 91.0)) 0.5)
              flow-t (Math/atan2 fvy fvx)
              coherence (aget s-coh idx)
              flow-base (blend-angle flow-t (aget f-theta idx) (min 1.0 (* 2.5 (aget f-str idx))))
              theta (blend-angle flow-base (aget s-theta idx) coherence)
              ;; Swirl 0: the flow weight goes to 1, so the flat-region orientation is
              ;; the diffused tensor's own direction — the nearby edges' direction voted
              ;; into the flat area — with no image-independent field in the blend.
              theta-s (blend-angle (aget f-theta idx) (aget s-theta idx) coherence)]
            (aset c2 idx (Math/cos (* 2.0 theta)))
            (aset s2 idx (Math/sin (* 2.0 theta)))
            (aset c2s idx (Math/cos (* 2.0 theta-s)))
            (aset s2s idx (Math/sin (* 2.0 theta-s)))
            (aset cohr idx coherence)))))))
    {:h H :w W :src-h (:src-h sfield) :src-w (:src-w sfield)
     :c2 c2 :s2 s2 :c2s c2s :s2s s2s :coherence cohr}))

(defn with-swirl
  "Mix prep-noise's two baked orientation fields by the Swirl dial and return the nf map
   the samplers read. 1.0 = the Perlin flow swirl (the map verbatim — no work, no drift
   from the shipped field), 0.0 = the edge-seeded flow alone. The mix is linear in the
   double-angle components, the same representation sample-fields interpolates spatially,
   so mixing the fields here and mixing per texel fetch (what the geometry shader does,
   which is the only way it can stay live without a re-upload) produce the same field:
   bilinear and mix are both linear, so they commute."
  [nf swirl]
  (let [s (double swirl)
        ^doubles c2s (:c2s nf) ^doubles s2s (:s2s nf)]
    (if (or (>= s 1.0) (nil? c2s))
      nf
      (let [^doubles c2 (:c2 nf) ^doubles s2 (:s2 nf)
            n (alength c2)
            mc (double-array n) ms (double-array n)]
        (dotimes [i n]
          (aset mc i (+ (* s (aget c2 i)) (* (- 1.0 s) (aget c2s i))))
          (aset ms i (+ (* s (aget s2 i)) (* (- 1.0 s) (aget s2s i)))))
        (assoc nf :c2 mc :s2 ms)))))

(defn- sample-fields
  "[theta coherence] at full-image (x,y), BILINEARLY interpolated from the prep-noise
   grid. The orientation blends in double-angle space (c2/s2 components) so 0 ≡ π is
   seamless; θ = ½·atan2(s2,c2). The GPU generation shader implements this exact
   formula (same continuous coord fx = x·H/srch, same floor/clamp), so both paths
   compute identical fields."
  [nf x y]
  (let [H (long (:h nf)) W (long (:w nf))
        srch (double (or (:src-h nf) H)) srcw (double (or (:src-w nf) W))
        ^doubles c2 (:c2 nf) ^doubles s2 (:s2 nf) ^doubles coh (:coherence nf)
        fx (min (double (dec H)) (max 0.0 (* (double x) (/ (double H) srch))))
        fy (min (double (dec W)) (max 0.0 (* (double y) (/ (double W) srcw))))
        i0 (long fx) i1 (min (dec H) (inc i0)) wx (- fx (double i0))
        j0 (long fy) j1 (min (dec W) (inc j0)) wy (- fy (double j0))
        bl (fn [^doubles a]
             (let [v00 (aget a (+ (* i0 W) j0)) v01 (aget a (+ (* i0 W) j1))
                   v10 (aget a (+ (* i1 W) j0)) v11 (aget a (+ (* i1 W) j1))]
               (+ (* (- 1.0 wx) (+ (* (- 1.0 wy) v00) (* wy v01)))
                  (* wx         (+ (* (- 1.0 wy) v10) (* wy v11))))))]
    [(* 0.5 (Math/atan2 (bl s2) (bl c2)))
     (min 1.0 (max 0.0 (bl coh)))]))

;; helpers (unchanged)

(defn- sample-arr-near
  "Nearest-texel [r g b] from a flat H*W*3 double-array at grid (x,y) — the
   thin-feature colour sample. Bilinear sampling a 1-2px glyph/wire mixes in its
   white ground and paints a grey stroke; nearest keeps the feature's own colour
   and the ground-match clip then confines it to the feature mask."
  [^doubles arr width height x y]
  (let [W (long width) H (long height)
        r (max 0 (min (dec H) (long (Math/round (double x)))))
        c (max 0 (min (dec W) (long (Math/round (double y)))))
        b (* 3 (+ (* r W) c))]
    [(aget arr b) (aget arr (+ b 1)) (aget arr (+ b 2))]))

(defn- sample-arr
  "Bilinear [r g b] from a flat H*W*3 double-array at grid (x,y) (x=row, y=col),
   CLAMPED at the borders. At integer coords returns the stored texel; at a texel
   midpoint returns the neighbours' mean. Matches the GLSL sampleRGB exactly
   (CPU/GPU parity) and the test reference bilerp-src. width=cols, height=rows."
  [^doubles arr width height x y]
  (let [W (long width) H (long height)
        gx (double (max 0.0 (min (double (dec H)) (double x))))
        gy (double (max 0.0 (min (double (dec W)) (double y))))
        x0 (int gx) y0 (int gy)
        x1 (min (long (dec H)) (inc x0)) y1 (min (long (dec W)) (inc y0))
        fx (- gx (double x0)) fy (- gy (double y0))
        tex (fn [xi yi] (let [b (* 3 (+ (* xi W) yi))]
                          [(aget arr b) (aget arr (+ b 1)) (aget arr (+ b 2))]))
        [r00 g00 b00] (tex x0 y0) [r10 g10 b10] (tex x1 y0)
        [r01 g01 b01] (tex x0 y1) [r11 g11 b11] (tex x1 y1)
        lx (fn [a b t] (+ (double a) (* (double t) (- (double b) (double a)))))
        r0 (lx r00 r10 fx) g0 (lx g00 g10 fx) b0 (lx b00 b10 fx)
        r1 (lx r01 r11 fx) g1 (lx g01 g11 fx) b1 (lx b01 b11 fx)]
    [(lx r0 r1 fy) (lx g0 g1 fy) (lx b0 b1 fy)]))

(defn- apply-contrast
  "Per-channel linear contrast about 0.5, clamped to [0,1]."
  [contrast [r g b]]
  (let [f (fn [c] (max 0.0 (min 1.0 (+ (* (- c 0.5) contrast) 0.5))))]
    [(f r) (f g) (f b)]))

(defn- resolve-background [bg]
  (cond
    (nil? bg) [0.0 0.0 0.0]
    (number? bg) [(double bg) (double bg) (double bg)]
    (sequential? bg) [(double (nth bg 0)) (double (nth bg 1)) (double (nth bg 2))]
    :else [0.0 0.0 0.0]))

(defn splat-record
  "The pure per-splat math — THE SPEC the GPU generation shader mirrors. Given a stroke's mean
   (x,y), its size `csz` and detail level `dlev`, the sampled orientation fields (θ, coherence,
   size-noise, tone-noise) and the two sampled source colours (`blur-rgb` smooth base + `raw-rgb`
   crisp pixel), returns {:mean :cov :color}. All field/colour SAMPLING is done by the caller
   (CPU: array lookups; GPU: texture fetches) — this fn is only the arithmetic, so both paths
   compute identical splats.

     covariance: elongation e = 1 + min(stroke,1.5)·coh·(0.25+0.75·dlev) — capped: stroke
                 LENGTH comes from the segment chain (which follows the curve); unbounded
                 segment elongation made rigid needles that ink dark contours across edges;
                 `endf` (0..1) eases elongation toward a circle at both chain ends so
                 brush caps are rounded rather than pointed; size jitter is applied at
                 the seed/chain level (szf), so s0 = csz here;
                 Σ = R(θ)·diag((s0·√se)²,(s0/√se)²)·Rᵀ.
     colour:     t = 0.15 + 0.85·max(coherence,dlev) blends blur→raw — mostly the smooth
                 blur in flat regions (seamless gradients, no stroke banding), raw at
                 edges/detail;
                 contrast about 0.5; tone = 1 + variation·0.3·tnoise; snoise drives a
                 per-stroke warm/cool temperature lean."
  ([x y csz dlev theta coherence snoise tnoise blur-rgb raw-rgb stroke variation contrast traw tcap selong rcap]
   (splat-record x y csz dlev theta coherence snoise tnoise blur-rgb raw-rgb
                 stroke variation contrast traw tcap selong rcap 1.0))
  ([x y csz dlev theta coherence snoise tnoise blur-rgb raw-rgb stroke variation contrast traw tcap selong rcap endf]
  (let [coh (+ min-coh (* (- 1.0 min-coh) coherence))
        e   (+ 1.0 (* (min (double stroke) 1.5) coh (+ 0.25 (* 0.75 (double dlev)))))
        ;; `selong` > 0 forces the elongation instead of deriving it from the local
        ;; tensor — the EDGE-BAND tier is BORN long-and-thin so that its across-edge
        ;; sigma is a property of the tier (ssz/selong) and not of whatever coherence
        ;; happens to be at that spot. 0 keeps the coherence-derived elongation.
        ;; `endf` (0..1, 1 = full body) eases the elongation toward a circle at the
        ;; two ends of a brush chain — rounded caps instead of pointed leaves.
        se0 (if (pos? (double selong)) (double selong) (Math/sqrt e))
        se  (+ 1.0 (* (- se0 1.0) (double (or endf 1.0))))
        ;; SIZE jitter is applied at the seed/chain level (szf in emit-levels), so s0 is
        ;; csz directly; snoise now drives per-stroke TEMPERATURE only (it was also
        ;; multiplying size here, which double-jittered once szf landed — while sn was
        ;; passed as 0.0 everywhere, which left the temperature term dead).
        s0  (double csz)
        sy  (/ s0 se)                 ; short axis across the stroke
        sxf (* s0 se)
        sx  (if (pos? (double rcap)) (max sy (min sxf (* 0.5 (double rcap)))) sxf)
        ;; t is FLOORED by the level's rawness (traw) and CEILINGED by its
        ;; specificity cap (tcap) — the progressive colour ladder: broad layers
        ;; averaged, fine layers specific, whatever coherence says.
        ;; the cap also follows the BRUSH SIZE: a fat brush cannot place a
        ;; pixel-specific highlight — as the stroke stdev grows past ~4px the
        ;; ceiling eases to fully-averaged (0.35). At high budgets (small mid
        ;; strokes) this is a no-op; at low budgets it stops fat mid dabs from
        ;; stamping raw bright speckles over the surface they sit on.
        tcap2 (min (double tcap)
                   (+ 0.3 (* 0.7 (min 1.0 (/ 3.0 (max csz 1e-6))))))
        t   (min tcap2
                 (max (double traw)
                      (min 1.0 (max 0.0 (+ 0.15 (* 0.85 (max coherence (double dlev))))))))
        [br bg bb] blur-rgb [rr rg rb] raw-rgb
        color0 [(+ (* br (- 1.0 t)) (* rr t))
                (+ (* bg (- 1.0 t)) (* rg t))
                (+ (* bb (- 1.0 t)) (* rb t))]
        color-ac (if (== contrast 1.0) color0 (apply-contrast contrast color0))
        tone (+ 1.0 (* variation 0.15 (* 2.0 tnoise)))
        ;; per-stroke TEMPERATURE: each brush-load leans a touch warm (R up, B down)
        ;; or cool — reloaded paint is never mixed identically. snoise is the seed's
        ;; per-stroke noise (constant along the whole stroke), sampled identically on
        ;; the GPU, so this stays exact CPU/GPU parity without a new hash.
        temp (* variation 0.10 (* 2.0 snoise))
        [r g b] color-ac
        color [(max 0.0 (min 1.0 (* r tone (+ 1.0 temp))))
               (max 0.0 (min 1.0 (* g tone)))
               (max 0.0 (min 1.0 (* b tone (- 1.0 temp))))]]
    {:mean  [x y]
     :cov   (gauss/covariance sx sy theta)
     :color color})))

;; main

(defn splat-field
  "Build a splat field from `image` (see ns doc) and `controls` (see ns doc).
   Returns {:splats […] :background [r g b] :height :width :opacity}."
  [{:keys [height width pixels] :as image} controls]
  (let [{:keys [count size stroke detail variation curvature swirl opacity contrast background
                size-broad size-mid size-fine edge-band]
         :or   {count 6000 size 3.0 stroke 2.0 detail 0.6 variation 0.5 curvature 0.5
                swirl 1.0 opacity 0.9 contrast 1.0 background 0.0
                size-broad 1.0 size-mid 1.0 size-fine 1.0 edge-band 1.0}} controls
        n          (long (or count 6000))
        size       (double (or size 3.0))
        stroke     (double stroke)
        detail     (double detail)
        variation  (double variation)
        curvature  (double curvature)
        swirl      (double swirl)
        contrast   (double contrast)
        sfield     (or (:structure image) (structure/analyze image))
        efull      (or (:edge-full image) (structure/full-edge image))
        dmap       (let [d (or (:detail image) (wavelet/placement-map image sfield))]
                     (if (:efull d) d (assoc d :efull efull)))
        ^doubles raw-px  pixels
        ^doubles blur-px (or (:blur image) pixels)
        ^doubles blurh-px (or (:blur-heavy image) blur-px)
        ^doubles blurd-px (or (:blur-drift image) blur-px)
        ;; the orientation field is baked per image at BOTH ends of the Swirl dial;
        ;; mixing them is O(texels) arithmetic, cheap enough to redo per render, so the
        ;; dial stays live without the 2.3s re-bake (see prep-noise / with-swirl).
        nf0        (or (:noise-fields image) (prep-noise sfield))
        nf         (with-swirl nf0 swirl)
        ;; the band tier's realized paint per candidate — measured once per image
        ;; (fields/prepare carries it on a prepared image; otherwise measure here at
        ;; the reference swirl so both paths agree)
        dmap       (if (contains? dmap :band-ppc)
                     dmap
                     (assoc dmap :band-ppc
                            (band-paint-per-candidate dmap (with-swirl nf0 1.0)
                                                      blur-px blurd-px height width)))
         segments   (layered-means dmap nf detail size variation curvature stroke swirl
                                   [(double size-broad) (double size-mid) (double size-fine)
                                    (double edge-band)]
                                   n height width blur-px blurd-px blurh-px)
        ;; each segment carries its sampled fields + taper alpha (stroke-segments did the
        ;; tracing); hand off to the pure `splat-record` math shared with the GPU.
        splats     (vec
                     (for [[x y csz dlev sn tn alpha theta coherence hb hx hy traw tcap selong rcapf
                            endf cdx cdy thinf] segments
                           :let [near? (pos? (double (or thinf 0.0)))
                                 smp (if near? sample-arr-near sample-arr)
                                 bilat-rgb (smp blur-px width height hx hy)
                                 blur-rgb  (if (and hb (pos? (double hb)))
                                             (smp blurh-px width height hx hy)
                                             bilat-rgb)
                                 ;; REGION-CONSISTENCY clamp: the bilateral DEFINES the
                                 ;; region, and raw specificity is only trusted when it
                                 ;; agrees with it. In-region micro-contrast (raw within
                                 ;; 0.12 of the bilateral — highlights, freckles) keeps
                                 ;; full raw pop; a raw pixel that disagrees with its own
                                 ;; region's colour by more sits on the AA ramp or the
                                 ;; wrong side of the boundary and is pulled to the region
                                 ;; colour — a single edge-straddling raw sample can no
                                 ;; longer bleed a light region across into a dark one at
                                 ;; the high raw weight the per-level floor (0.45–0.85)
                                 ;; otherwise gives it.
                                 [bcr bcg bcb] bilat-rgb
                                 [rr rg rb]   (smp raw-px width height hx hy)
                                 d (max (Math/abs (- rr bcr)) (Math/abs (- rg bcg)) (Math/abs (- rb bcb)))
                                 ;; SIZE-AWARE region-consistency clamp (mirror gen/emitSplat):
                                 ;; off at <=1.5px, full by 4.5px — a 1-2px dab's raw sample
                                 ;; IS the detail it paints, not an outlier to blur away.
                                 sizew (max 0.0 (min 1.0 (/ (- (double csz) 1.5) 3.0)))
                                 w (* (max 0.0 (min 1.0 (/ (- d 0.12) 0.15))) sizew)
                                 raw-rgb [(+ (* (- 1.0 w) rr) (* w bcr))
                                          (+ (* (- 1.0 w) rg) (* w bcg))
                                          (+ (* (- 1.0 w) rb) (* w bcb))]]]
                       (assoc (splat-record x y csz dlev theta coherence sn tn
                                            blur-rgb raw-rgb stroke variation contrast
                                            (or traw 0.0) (or tcap 1.0) (or selong 0.0)
                                            (if (pos? (double (or rcapf 0.0)))
                                              (edge-run efull x y (Math/cos theta) (Math/sin theta)
                                                        (* 6.0 (double csz)))
                                              0.0)
                                            (or endf 1.0))
                              :alpha (double alpha)
                              ;; ridge clip vector (centre -> ridge, image row,col px);
                              ;; the render shaders attenuate the wrong side of the ridge.
                              :clip [(double (or cdx 0.0)) (double (or cdy 0.0))]
                              ;; ABSOLUTE subjectness at the stroke's own mean, carried to
                              ;; the render shader (texel 3i+2.y) so Hardness can spend
                              ;; itself on detailed foreground instead of smooth
                              ;; background — see shader/detail-hardness-scale. Sampled
                              ;; HERE rather than inside splat-record because that fn is
                              ;; pure arithmetic and every field sample is the caller's
                              ;; job; the GS mirror calls subjAbsAt(px, py) at the twin
                              ;; point. The per-stroke dlev is NOT usable for this: it is
                              ;; min(1, Detail*dv*2.2), which pins to 1.0 for 72.9% of
                              ;; splats on img/Lenin.jpg and makes the term inert.
                              :detail (wavelet/subject-abs-at dmap x y))))
        ;; PAINT ORDER needs NO sort: `layered-means` emits finest level first, so the field is
        ;; already small→large. The shader composites front-to-back (index 0 = topmost), so the
        ;; small crisp detail strokes sit at the front over the big soft underpainting. Dropping
        ;; the O(n log n) sort matters at high splat counts and mirrors the GPU path (which
        ;; likewise gets paint order for free from level order). One pass for the size range.
        sigs   (map (fn [{[c00 c01 _ c11] :cov}]
                      (Math/sqrt (Math/sqrt (max (- (* c00 c11) (* c01 c01)) 1e-8))))
                    splats)
        sig-min (if (seq sigs) (reduce min sigs) 1.0)
        sig-max (if (seq sigs) (reduce max sigs) 1.0)]
    {:splats     splats
     :background (resolve-background background)
     :height     height
     :width      width
     :opacity    (double opacity)
     :sig-min    (double sig-min)
     :sig-max    (double sig-max)}))
