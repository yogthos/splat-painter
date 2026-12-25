(ns splat-painter.fields-test
  "Characterization guard for the per-image field builders. These run once per image
   load and dominate it, so they get optimized — parallelized, restructured — and the
   whole point of such a change is that the OUTPUT must not move. Each test pins a
   checksum of one builder's arrays; any change that alters a field trips it here
   rather than silently repainting every picture."
  (:require [clojure.test :refer [deftest is testing]]
            [splat-painter.structure :as structure]
            [splat-painter.wavelet :as wavelet]
            [splat-painter.fields :as fields]
            [splat-painter.residual :as residual]
            [splat-painter.seed :as seed]))

(defn- fixture-img
  "A deterministic 64x64 RGB image built in memory. Decoding a JPEG fixture goes
   through gdk-pixbuf/libjpeg and its pixels drift between platforms and loader
   versions, which moved every pinned checksum on CI. Smooth ramps plus hard-edged
   blocks and stripes exercise gradients, boundaries and texture without depending
   on the decoder."
  []
  (let [H 64 W 64
        px (double-array (* H W 3))]
    (dotimes [x H]
      (dotimes [y W]
        (let [base (* 3 (+ (* x W) y))
              r (/ (double (+ (* 3 x) y)) 256.0)
              g (if (and (>= x 14) (< x 42) (>= y 18) (< y 48))
                  0.85
                  (+ 0.15 (* 0.55 (/ (double (+ x y)) 126.0))))
              b (cond
                  (and (>= x 44) (< x 58) (zero? (mod y 4))) 0.95
                  (< (mod (+ (* 2 x) y) 13) 3) (* 0.7 (/ (double y) 63.0))
                  :else (+ 0.1 (* 0.4 (/ (double x) 63.0))))
              r (if (zero? (mod x 9)) (- 1.0 r) r)]
          (aset px base (max 0.0 (min 1.0 r)))
          (aset px (inc base) (max 0.0 (min 1.0 g)))
          (aset px (+ 2 base) (max 0.0 (min 1.0 b))))))
    {:height H :width W :channels 3 :pixels px}))

(defn- img [] (fixture-img))

(defn- ck
  "Order-sensitive checksum of a ^doubles array: Σ vᵢ·(i mod 7 + 1). Position-weighted,
   so a permutation (a band handed to the wrong thread) shows up, not just a value drift."
  [^doubles a]
  (let [n (alength a)]
    (loop [i 0 s 0.0]
      (if (>= i n) s
          (recur (inc i) (+ s (* (aget a i) (double (inc (mod i 7))))))))))

(defn- approx= [tol a b] (< (Math/abs (- (double a) (double b))) tol))

(deftest bilateral-blur-is-stable
  (testing "the edge-aware light blur (the most expensive field)"
    (is (approx= 1e-6 22118.13299492022 (ck (structure/bilateral-blur (img) 3))))))

(deftest box-blur-is-stable
  (testing "the separable box blur every other field is built on"
    (is (approx= 1e-6 22137.03799900787 (ck (structure/blur-image (img) 2))))))

(deftest dominant-blur-is-stable
  (testing "the coverage tiers' colour source"
    ;; (14044.627→13928.521) dominant-blur now runs at FULL resolution. It used to
    ;; compute on a nearest-downsampled copy and expand bilinearly, which was the
    ;; larger half of the silhouette halo: a reduced-res cell straddling a boundary
    ;; holds both populations, so its mode is a mixture, and the expansion smeared
    ;; that several px out. Holding the window fixed and varying only the working
    ;; resolution, outward bleed Σ on img/portrait.jpg went 28.55 (third) → 25.18
    ;; (half) → 23.58 (full). Costs 0.48s→1.56s on a 1024px frame, which no longer
    ;; governs — the app builds fields on the GPU and this is the reference path.
    (is (approx= 1e-6 22012.45327573077 (ck (structure/dominant-blur (img) 6))))))

(deftest structure-tensor-is-stable
  (testing "orientation / coherence / flow"
    (let [sf (structure/analyze (img))]
      (is (approx= 1e-6 31836.212522863138 (ck (:theta sf))))
      (is (approx= 1e-6 12277.631261527416 (ck (:coherence sf))))
      (is (approx= 1e-6 30283.942270323976 (ck (:flow-theta sf)))))))

(deftest placement-map-is-stable
  (testing "the wavelet detail maps that drive placement"
    (let [dm (wavelet/placement-map (img) (structure/analyze (img)))]
      (is (approx= 1e-6 7033.0779453007235 (ck (:detail dm))))
      (is (approx= 1e-6 6549.577819680378 (ck (:sharp dm)))))))

(deftest prep-noise-is-stable
  (testing "the baked orientation field, both ends of the Swirl dial"
    (let [nf (seed/prep-noise (structure/analyze (img)))]
      (is (approx= 1e-6 -10908.888259095065 (ck (:c2 nf))))
      (is (approx= 1e-6 -7047.670931917127 (ck (:s2 nf))))
      (is (approx= 1e-6 -10701.353487402277 (ck (:c2s nf))))
      (is (approx= 1e-6 -6942.851426554333 (ck (:s2s nf)))))))

(deftest prepare-assembles-every-field
  (testing "fields/prepare wires each builder to the right key"
    (let [f (fields/prepare (img))]
      (is (approx= 1e-6 (ck (structure/bilateral-blur (img) 3))          (ck (:blur f))))
      (is (approx= 1e-6 (ck (structure/blur-image (img) 2))              (ck (:blur-drift f))))
      (is (approx= 1e-6 (ck (structure/dominant-blur (img) (fields/heavy-radius (img))))
                        (ck (:blur-heavy f))))
      (is (approx= 1e-6 (ck (:theta (structure/analyze (img))))          (ck (:theta (:structure f)))))
      (is (approx= 1e-6 (ck (:detail (wavelet/placement-map (img) (structure/analyze (img)))))
                        (ck (:detail (:detail f)))))
      (is (approx= 1e-6 (ck (:c2 (seed/prep-noise (structure/analyze (img)))))
                        (ck (:c2 (:noise-fields f))))))))

(defn- with-original
  "The fixture as a repaint layer's source: the same pixels, plus an :original that
   matches on the left half and is well off on the right. Placement should then be
   weighted toward the right half and left alone on the left."
  [im]
  (let [^doubles px (:pixels im)
        W  (long (:width im))
        or* (double-array (alength px))]
    (System/arraycopy px 0 or* 0 (alength px))
    (dotimes [i (quot (alength px) 3)]
      (when (>= (mod i W) (quot W 2))
        (let [b (* 3 i)]
          (dotimes [c 3] (aset or* (+ b c) (max 0.0 (- (aget px (+ b c)) 0.35)))))))
    (assoc im :original or*)))

(deftest prepare-weights-placement-by-the-residual
  (testing "a source carrying :original comes out with residually weighted density maps"
    (let [im   (img)
          base (:detail (fields/prepare im))
          got  (:detail (fields/prepare (with-original im)))
          w    (residual/weights-for (with-original im) (:h base) (:w base))
          want (residual/aimed-dmap base w)]
      (is (some? w) "an :original produces weights")
      (doseq [k [:detail :sharp :mid :edge]]
        (is (approx= 1e-9 (ck (get want k)) (ck (get got k)))
            (str (name k) " is the aimed map")))
      (is (not (approx= 1e-6 (ck (:detail base)) (ck (:detail got))))
          "and it actually differs from the unweighted one")
      (is (approx= 1e-9 (ck (:subject base)) (ck (:subject got)))
          "subjectness is a gate, not a density — it must not move"))))

(deftest prepare-without-an-original-is-untouched
  (testing "the single-pass case takes no residual code path at all"
    (let [im (img)
          a  (:detail (fields/prepare im))
          b  (:detail (fields/prepare im))]
      (is (approx= 1e-12 (ck (:detail a)) (ck (:detail b))))
      (is (approx= 1e-12 (ck (:detail (wavelet/placement-map im (structure/analyze im))))
                         (ck (:detail a)))
          "still exactly wavelet/placement-map's own output"))))
