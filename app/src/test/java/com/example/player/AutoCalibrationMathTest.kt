package com.example.player

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.exp
import kotlin.random.Random

class AutoCalibrationMathTest {

    @Test
    fun cameraPinholeGeometryComputesAccurateDistanceAndLateralOffsetFromEyes() {
        // Typical 4:3 front camera: focal = 2.6 mm, sensorWidth = 3.6 mm, activeWidth = 1280 px
        // focalPx = (2.6 / 3.6) * 1280 = 924.44 px
        val intrinsics = FrontCameraDistanceMeasurer.computeOpticalIntrinsics(
            focalLengthMm = 2.6f,
            sensorWidthMm = 3.6f,
            activeWidthPx = 1280,
            activeHeightPx = 960,
            sensorOrientationDeg = 0,
        )
        assertEquals(924.44, intrinsics.focalPx, 0.5)

        // Viewer at 0.60 m -> expected eye span = 0.063 * 924.44 / 0.60 = 97.07 px
        // Shifted right of sensor center by +60 px -> mirrored front camera offset = -(60/924.44)*0.60 = -0.039 m
        val cx = 640f + 60f
        val halfEye = 97.07f * 0.5f
        val est = FrontCameraDistanceMeasurer.computeGeometryFromFace(
            intrinsics = intrinsics,
            leftEyeX = cx - halfEye,
            leftEyeY = 480f,
            rightEyeX = cx + halfEye,
            rightEyeY = 480f,
            boundsLeft = cx - 110f,
            boundsTop = 360f,
            boundsRight = cx + 110f,
            boundsBottom = 600f,
            isLandscape = true,
        )
        assertNotNull("Expected valid eye-based geometry estimate", est)
        assertTrue("Expected eye landmarks to be used", est!!.usedEyeLandmarks)
        assertEquals(0.60, est.distMeters, 0.015)
        assertEquals(-0.039, est.headOffsetMeters, 0.006)
    }

    @Test
    fun cameraGeometryFallsBackToFaceBoundsAndMedianFiltersOutliers() {
        val intrinsics = FrontCameraDistanceMeasurer.computeOpticalIntrinsics(
            focalLengthMm = null, // fallback 72 deg FOV
            sensorWidthMm = null,
            activeWidthPx = 1000,
            activeHeightPx = 750,
            sensorOrientationDeg = 270,
        )
        assertTrue("Fallback focalPx must be positive", intrinsics.focalPx > 400.0)

        val faceWidthPx = (0.148 * intrinsics.focalPx / 0.50).toFloat()
        val est = FrontCameraDistanceMeasurer.computeGeometryFromFace(
            intrinsics = intrinsics,
            leftEyeX = null,
            leftEyeY = null,
            rightEyeX = null,
            rightEyeY = null,
            boundsLeft = 500f - faceWidthPx * 0.5f,
            boundsTop = 375f - faceWidthPx * 0.5f,
            boundsRight = 500f + faceWidthPx * 0.5f,
            boundsBottom = 375f + faceWidthPx * 0.5f,
            isLandscape = false,
        )
        assertNotNull("Expected valid bounding-box fallback estimate", est)
        assertFalse("Expected bounds fallback without eyes", est!!.usedEyeLandmarks)
        assertEquals(0.50, est.distMeters, 0.02)

        assertEquals(0.58, FrontCameraDistanceMeasurer.median(listOf(0.32, 0.58, 0.57, 0.99, 0.59)), 1e-6)
        assertEquals(0.55, FrontCameraDistanceMeasurer.median(listOf(0.40, 0.50, 0.60, 0.90)), 1e-6)
    }

    private fun synthesizeRoomRecording(
        chirp: FloatArray,
        sampleRate: Int = AcousticRoomCalibrator.SAMPLE_RATE,
        directDelayL: Int = 240,
        directDelayR: Int = 240,
        reverbGain: Double = 0.015,
        reverbDecayMs: Double = 45.0,
        noiseAmp: Double = 0.001,
        signalGain: Double = 0.45,
        seed: Int = 42,
    ): FloatArray {
        val total = AcousticRoomCalibrator.NOISE_WINDOW_SAMPLES + 5 * AcousticRoomCalibrator.SLOT_SAMPLES + 4096
        val rec = FloatArray(total)
        val rng = Random(seed)

        // Ambient noise across full recording
        for (i in rec.indices) {
            rec[i] = ((rng.nextDouble() * 2.0 - 1.0) * noiseAmp).toFloat()
        }

        // Build deterministic synthetic Room Impulse Responses for L and R
        val irLen = (sampleRate * 0.16).toInt()
        fun buildIr(directDelay: Int, chSeed: Int): FloatArray {
            val ir = FloatArray(irLen)
            ir[directDelay] = signalGain.toFloat()
            if (reverbGain > 0.0) {
                val rRng = Random(chSeed)
                val startTail = directDelay + (sampleRate * 0.010).toInt()
                val tauSamples = sampleRate * (reverbDecayMs / 1000.0)
                // Sparse dense cluster of late reflections every ~0.35 ms (realistic diffuse tail)
                var idx = startTail
                while (idx < irLen) {
                    val env = exp(-(idx - startTail) / tauSamples)
                    val sign = if (rRng.nextBoolean()) 1.0 else -1.0
                    ir[idx] += (sign * reverbGain * env).toFloat()
                    idx += 12 + rRng.nextInt(16)
                }
            }
            return ir
        }

        val irL = buildIr(directDelayL, seed + 101)
        val irR = buildIr(directDelayR, seed + 202)

        fun convolveInto(slotIdx: Int, irA: FloatArray, irB: FloatArray?) {
            val slotStart = AcousticRoomCalibrator.NOISE_WINDOW_SAMPLES + slotIdx * AcousticRoomCalibrator.SLOT_SAMPLES
            // Fast sparse convolution (non-zero taps only)
            val taps = ArrayList<Pair<Int, Float>>()
            for (k in irA.indices) {
                val v = irA[k] + (irB?.get(k) ?: 0f)
                if (abs(v) > 1e-6f) taps.add(k to v)
            }
            for ((delay, gain) in taps) {
                val base = slotStart + delay
                for (n in chirp.indices) {
                    val dst = base + n
                    if (dst < rec.size) {
                        rec[dst] += chirp[n] * gain
                    }
                }
            }
        }

        convolveInto(0, irL, null) // L1
        convolveInto(1, irR, null) // R1
        convolveInto(2, irL, null) // L2
        convolveInto(3, irR, null) // R2
        convolveInto(4, irL, irR)  // Stereo L+R
        return rec
    }

    @Test
    fun acousticAnalyzerDistinguishesDryVsReverberantRoomAndRejectsLowSnr() {
        val chirp = AcousticRoomCalibrator.generateLogChirp()

        // 1. Dry / damped room -> high DRR, higher recommendedRoom
        val dryRec = synthesizeRoomRecording(
            chirp = chirp,
            reverbGain = 0.008,
            reverbDecayMs = 28.0,
            noiseAmp = 0.0008,
        )
        val dryRes = AcousticRoomCalibrator.analyzeRecording(dryRec, chirp)
        assertTrue("Dry room must succeed (err=${dryRes.errorMessage})", dryRes.success)
        assertTrue("Dry room must measure high DRR (got ${dryRes.drrDb} dB)", dryRes.drrDb >= 13.0f)
        assertTrue("Dry room must recommend open room >= 0.56 (got ${dryRes.recommendedRoom})", dryRes.recommendedRoom >= 0.56f)
        assertTrue("Dry room confidence must be high (got ${dryRes.confidencePct}%)", dryRes.confidencePct >= 75)

        // 2. Reverberant / echoey room -> low DRR, lower recommendedRoom
        val wetRec = synthesizeRoomRecording(
            chirp = chirp,
            reverbGain = 0.14,
            reverbDecayMs = 110.0,
            noiseAmp = 0.0008,
        )
        val wetRes = AcousticRoomCalibrator.analyzeRecording(wetRec, chirp)
        assertTrue("Reverberant room must succeed (err=${wetRes.errorMessage})", wetRes.success)
        assertTrue("Reverberant room must have lower DRR than dry room (wet=${wetRes.drrDb}, dry=${dryRes.drrDb})", wetRes.drrDb < dryRes.drrDb - 6.0f)
        assertTrue(
            "Reverberant room must recommend significantly lower Aura room than dry room (wet=${wetRes.recommendedRoom}, dry=${dryRes.recommendedRoom})",
            wetRes.recommendedRoom < dryRes.recommendedRoom - 0.15f,
        )

        // 3. Muted / noise-only recording -> strictly rejected by SNR guard
        val noiseOnly = synthesizeRoomRecording(
            chirp = chirp,
            signalGain = 0.0,
            reverbGain = 0.0,
            noiseAmp = 0.04,
        )
        val noiseRes = AcousticRoomCalibrator.analyzeRecording(noiseOnly, chirp)
        assertFalse("Muted noise-only capture must be rejected by SNR guard", noiseRes.success)
        assertNotNull("Rejected capture must return a clear user-facing error message", noiseRes.errorMessage)
    }

    @Test
    fun acousticAnalyzerDetectsLrArrivalAsymmetryIntoXtcTrimAndSuggestsSmartHrtf() {
        val chirp = AcousticRoomCalibrator.generateLogChirp()

        val symRec = synthesizeRoomRecording(chirp = chirp, directDelayL = 240, directDelayR = 240, reverbGain = 0.01)
        val asymRec = synthesizeRoomRecording(chirp = chirp, directDelayL = 240, directDelayR = 243, reverbGain = 0.01)

        val symRes = AcousticRoomCalibrator.analyzeRecording(symRec, chirp)
        val asymRes = AcousticRoomCalibrator.analyzeRecording(asymRec, chirp)
        assertTrue("Symmetric measurement must succeed", symRes.success)
        assertTrue("Asymmetric measurement must succeed", asymRes.success)
        assertTrue(
            "3-sample R delay (~62.5 us) must be detected in lrAsymmetryUs (sym=${symRes.lrAsymmetryUs}, asym=${asymRes.lrAsymmetryUs})",
            asymRes.lrAsymmetryUs > 45f && abs(symRes.lrAsymmetryUs) < 5f,
        )
        assertTrue(
            "Positive L/R asymmetry must shift xtcCalOffsetUs upward (sym=${symRes.xtcCalOffsetUs}, asym=${asymRes.xtcCalOffsetUs})",
            asymRes.xtcCalOffsetUs > symRes.xtcCalOffsetUs + 8f,
        )

        // Smart HRTF auto-suggestion across hardware + viewing distance
        assertEquals(
            1,
            AcousticRoomCalibrator.suggestHrtfProfile(AcousticRoomCalibrator.OutputKind.WIRED_HEADPHONES, 0.55f, cinemaMode = true),
        )
        assertEquals(
            2,
            AcousticRoomCalibrator.suggestHrtfProfile(AcousticRoomCalibrator.OutputKind.BLUETOOTH_HEADPHONES, 0.55f, cinemaMode = false),
        )
        assertEquals(
            0,
            AcousticRoomCalibrator.suggestHrtfProfile(AcousticRoomCalibrator.OutputKind.WIRED_HEADPHONES, 0.42f, cinemaMode = false),
        )
    }

    @Test
    fun roomEqExtractorReturns9BandNearFlatCutsResonanceAndCapsTreble() {
        assertEquals(52_800, AcousticRoomCalibrator.CHIRP_SAMPLES)
        assertEquals(72_000, AcousticRoomCalibrator.SLOT_SAMPLES)
        assertEquals(9, AcousticRoomCalibrator.ROOM_EQ_CENTERS_HZ_9.size)
        val chirp = AcousticRoomCalibrator.generateLogChirp()

        // 1. Flat dry room -> extracted 9-band EQ stays near 0 dB (|db| <= 0.45 dB)
        val flatRec = synthesizeRoomRecording(chirp = chirp, reverbGain = 0.0, noiseAmp = 0.0005)
        val flatRes = AcousticRoomCalibrator.analyzeRecording(flatRec, chirp)
        assertTrue("Flat room capture must succeed", flatRes.success)
        assertEquals(9, flatRes.roomEqBandsDb.size)
        for ((idx, db) in flatRes.roomEqBandsDb.withIndex()) {
            assertTrue("Flat room 9-band[$idx] should stay near 0 dB (got $db)", abs(db) <= 0.45f)
        }

        // 2. Synthetic +6 dB 400 Hz desk resonance -> band 2 (400 Hz) must receive a clean cut in [-4.0, -1.2] dB
        val bqPeak = com.example.player.dsp.MonoBiquad().apply {
            setPeaking(AcousticRoomCalibrator.SAMPLE_RATE.toDouble(), 400.0, 1.45, 6.0)
        }
        val resonantRec = flatRec.copyOf()
        for (i in resonantRec.indices) {
            resonantRec[i] = bqPeak.process(resonantRec[i].toDouble()).toFloat()
        }
        val resPeak = AcousticRoomCalibrator.analyzeRecording(resonantRec, chirp)
        assertTrue("Resonant room capture must succeed", resPeak.success)
        assertTrue(
            "400 Hz desk resonance must produce a cut at band 2 (got ${resPeak.roomEqBandsDb})",
            resPeak.roomEqBandsDb[2] in -4.0f..-1.2f,
        )
        for ((idx, db) in resPeak.roomEqBandsDb.withIndex()) {
            val fc = AcousticRoomCalibrator.ROOM_EQ_CENTERS_HZ_9[idx]
            val maxAllowed = when {
                fc >= 10_000.0 -> 1.5f
                fc >= 4_000.0 -> 2.0f
                else -> 4.0f
            }
            assertTrue("9-band[$idx] (${fc} Hz) must respect [-4.0, $maxAllowed] (got $db)", db in -4.0f..maxAllowed)
        }

        // 3. Severe -9 dB dips at 4.0 kHz (idx 6), 6.8 kHz (idx 7), and 10.5 kHz (idx 8)
        // Must strictly honor anti-fatigue caps: <= +2.0 dB @ 4/6.8 kHz, <= +1.5 dB @ 10.5 kHz
        val dip4k = com.example.player.dsp.MonoBiquad().apply {
            setPeaking(AcousticRoomCalibrator.SAMPLE_RATE.toDouble(), 4000.0, 1.45, -9.0)
        }
        val dip6k8 = com.example.player.dsp.MonoBiquad().apply {
            setPeaking(AcousticRoomCalibrator.SAMPLE_RATE.toDouble(), 6800.0, 1.45, -9.0)
        }
        val dip10k5 = com.example.player.dsp.MonoBiquad().apply {
            setPeaking(AcousticRoomCalibrator.SAMPLE_RATE.toDouble(), 10_500.0, 1.45, -9.0)
        }
        val dullRec = flatRec.copyOf()
        for (i in dullRec.indices) {
            var s = dullRec[i].toDouble()
            s = dip4k.process(s)
            s = dip6k8.process(s)
            s = dip10k5.process(s)
            dullRec[i] = s.toFloat()
        }
        val resDip = AcousticRoomCalibrator.analyzeRecording(dullRec, chirp)
        assertTrue("High-band dip capture must succeed", resDip.success)
        assertTrue(
            "4.0 kHz band must strictly honor +2.0 dB anti-fatigue cap (got ${resDip.roomEqBandsDb[6]})",
            resDip.roomEqBandsDb[6] in 0.4f..2.001f,
        )
        assertTrue(
            "6.8 kHz band must strictly honor +2.0 dB anti-fatigue cap (got ${resDip.roomEqBandsDb[7]})",
            resDip.roomEqBandsDb[7] in 0.4f..2.001f,
        )
        assertTrue(
            "10.5 kHz band must strictly honor +1.5 dB anti-fatigue cap (got ${resDip.roomEqBandsDb[8]})",
            resDip.roomEqBandsDb[8] in 0.3f..1.501f,
        )
    }

    @Test
    fun oneThirdOctaveSmoothingResistsNarrowCombNotchesAndPreserves5BandLegacy() {
        val sr = AcousticRoomCalibrator.SAMPLE_RATE
        val chirp = AcousticRoomCalibrator.generateLogChirp()
        val pad = 512
        val tail = 1024

        fun peakOf(ir: FloatArray): Int {
            var idx = pad
            var best = 0.0
            for (i in ir.indices) {
                val a = abs(ir[i].toDouble())
                if (a > best) {
                    best = a
                    idx = i
                }
            }
            return idx
        }

        val flatChirp = FloatArray(pad + chirp.size + tail)
        for (i in chirp.indices) flatChirp[pad + i] = chirp[i] * 0.80f

        // Strong narrow comb-filter reflection (delay = 240 samples = 5 ms -> 200 Hz comb spacing)
        val combChirp = flatChirp.copyOf()
        for (i in chirp.indices) {
            combChirp[pad + 240 + i] += chirp[i] * -0.55f
        }
        val irComb = AcousticRoomCalibrator.crossCorrelateFft(combChirp, chirp)
        val peakComb = peakOf(irComb)

        val bands9 = AcousticRoomCalibrator.extractRoomEqBands9SingleChannel(irComb, peakComb, chirp, sr)
        assertEquals(9, bands9.size)
        // Above 1 kHz, 1/3-octave band spans >= 1.5 full comb cycles -> smoothed EQ must stay calm (<= 1.6 dB swing)
        for (idx in 4..8) {
            assertTrue(
                "1/3-octave smoothing must prevent wild comb-notch swings at band $idx (got ${bands9[idx]} dB, all=$bands9)",
                abs(bands9[idx]) <= 1.6f,
            )
        }

        // Legacy 5-band backward compatibility on ROOM_EQ_CENTERS_HZ ([140, 320, 750, 1800, 4200])
        val irFlat = AcousticRoomCalibrator.crossCorrelateFft(flatChirp, chirp)
        val peakFlat = peakOf(irFlat)
        val legacyFlat = AcousticRoomCalibrator.extractRoomEqBandsSingleChannel(irFlat, peakFlat, chirp, sr)
        assertEquals(5, legacyFlat.size)
        for ((idx, db) in legacyFlat.withIndex()) {
            assertTrue("Legacy 5-band flat[$idx] should stay near 0 dB (got $db)", abs(db) <= 0.45f)
        }
        val bqDip4k2 = com.example.player.dsp.MonoBiquad().apply {
            setPeaking(sr.toDouble(), 4200.0, 1.15, -9.0)
        }
        val dip4k2Chirp = FloatArray(flatChirp.size)
        for (i in flatChirp.indices) {
            dip4k2Chirp[i] = bqDip4k2.process(flatChirp[i].toDouble()).toFloat()
        }
        val irDip4k2 = AcousticRoomCalibrator.crossCorrelateFft(dip4k2Chirp, chirp)
        val peakDip = peakOf(irDip4k2)
        val legacyDip = AcousticRoomCalibrator.extractRoomEqBandsSingleChannel(irDip4k2, peakDip, chirp, sr)
        assertEquals(5, legacyDip.size)
        assertTrue(
            "Legacy 5-band 4.2 kHz must strictly honor +1.5 dB anti-fatigue cap (got ${legacyDip[4]})",
            legacyDip[4] in 0.4f..1.501f,
        )
    }

    @Test
    fun internalMonoMicEnforcesSymmetricLowMidEqAndZeroHaasTrim() {
        val chirp = AcousticRoomCalibrator.generateLogChirp()
        val asymRec = synthesizeRoomRecording(chirp = chirp, directDelayL = 240, directDelayR = 244, reverbGain = 0.01)
        val bqDip = com.example.player.dsp.MonoBiquad().apply {
            setPeaking(AcousticRoomCalibrator.SAMPLE_RATE.toDouble(), 10_500.0, 1.45, -9.0)
        }
        val filtered = asymRec.copyOf()
        for (i in filtered.indices) {
            filtered[i] = bqDip.process(filtered[i].toDouble()).toFloat()
        }

        val monoRes = AcousticRoomCalibrator.analyzeRecording(filtered, chirp, internalMonoMic = true)
        val refRes = AcousticRoomCalibrator.analyzeRecording(filtered, chirp, internalMonoMic = false)

        assertTrue("Internal mono mic calibration must succeed", monoRes.success)
        assertEquals(9, monoRes.roomEqBandsDb.size)
        assertEquals("Internal mono mic must never apply L/R gain trim", 0f, monoRes.lrGainTrimDb, 1e-4f)
        assertEquals("Internal mono mic must never apply L/R Haas delay", 0f, monoRes.lrDelayMicros, 1e-4f)
        assertEquals("Internal mono mic must enforce symmetric L/R EQ", monoRes.roomEqBandsDb, monoRes.roomEqBandsLeftDb)
        assertEquals("Internal mono mic must enforce symmetric L/R EQ", monoRes.roomEqBandsDb, monoRes.roomEqBandsRightDb)
        assertTrue(
            "Internal mono mic must keep XTC trim strictly within [-18, +18] us (got ${monoRes.xtcCalOffsetUs})",
            monoRes.xtcCalOffsetUs in -18f..18f,
        )
        assertTrue(
            "Internal mono mic must attenuate 10.5 kHz boost vs full-band mode (mono=${monoRes.roomEqBandsDb[8]}, ref=${refRes.roomEqBandsDb[8]})",
            abs(monoRes.roomEqBandsDb[8]) < abs(refRes.roomEqBandsDb[8]) * 0.5f,
        )
        assertTrue(
            "Internal mono mic must bypass 64-tap excess-phase FIR to avoid chassis comb-filter smear",
            monoRes.roomPhaseFirLeft.isEmpty() && monoRes.roomPhaseFirRight.isEmpty(),
        )
        assertTrue(
            "Internal mono mic must compensate near-field DRR bias and keep room <= 0.46 (got ${monoRes.recommendedRoom})",
            monoRes.recommendedRoom in 0.22f..0.46f,
        )
        for (b in 4..6) {
            assertTrue(
                "Internal mono mic must never scoop vocal presence band $b (got ${monoRes.roomEqBandsDb[b]} dB)",
                monoRes.roomEqBandsDb[b] >= -0.401f,
            )
        }
    }

    @Test
    fun liveHeadPoseSmootherEnforcesDeadzoneEmaAndDarkSceneHold() {
        val smoother = LiveHeadTracker.HeadPoseSmoother(fallbackDistMeters = 0.55f)

        // Seed initial centered face pose
        val pInit = smoother.onFaceDetected(rawXMeters = 0.0f, rawDistMeters = 0.55f, nowMs = 500L)
        assertTrue(pInit.active)
        assertTrue(pInit.faceDetected)
        assertEquals(0.0f, pInit.xMeters, 1e-4f)
        assertEquals(0.55f, pInit.distMeters, 1e-4f)

        // 1. Sub-deadzone micro-jitter (<= 1.5 cm lateral, <= 2.5 cm distance) must NOT move smoothed pose
        val pJitter = smoother.onFaceDetected(rawXMeters = 0.011f, rawDistMeters = 0.568f, nowMs = 1_000L)
        assertTrue(pJitter.active)
        assertTrue(pJitter.faceDetected)
        assertEquals(0.0f, pJitter.xMeters, 1e-4f)
        assertEquals(0.55f, pJitter.distMeters, 1e-4f)

        // 2. Real lateral lean (+12 cm) and closer distance (0.44 m) converges smoothly over several ticks
        var pMove = pJitter
        for (k in 1..14) {
            pMove = smoother.onFaceDetected(rawXMeters = 0.12f, rawDistMeters = 0.44f, nowMs = 1_000L + k * 160L)
        }
        assertTrue("Expected lateral pose to converge near +0.12 m (got ${pMove.xMeters})", pMove.xMeters > 0.10f)
        assertTrue("Expected distance pose to converge near 0.44 m (got ${pMove.distMeters})", pMove.distMeters < 0.47f)

        // 3. Dark-scene loss of face: holds last pose for up to 60 s without snapping
        val lastDetMs = 1_000L + 14 * 160L
        val pHold = smoother.onFaceLost(nowMs = lastDetMs + 30_000L)
        assertTrue("Must remain active during 60 s hold", pHold.active)
        assertFalse("Must flag faceDetected=false during dark-scene hold", pHold.faceDetected)
        assertEquals("Held lateral offset must not jump during 60 s hold", pMove.xMeters, pHold.xMeters, 1e-4f)

        // 4. After 60 s hold + 20 s return ramp (85 s total), gently returns to center
        val pReturned = smoother.onFaceLost(nowMs = lastDetMs + 85_000L)
        assertEquals(0.0f, pReturned.xMeters, 0.01f)
        assertEquals(0.55f, pReturned.distMeters, 0.01f)
    }

    @Test
    fun farinaThdExtractorDetectsHarmonicDistortionOverLinearBaseline() {
        val chirp = AcousticRoomCalibrator.generateLogChirp()
        val pad = 512
        val tail = 4096
        val linRec = FloatArray(pad + chirp.size + tail)
        val distRec = FloatArray(pad + chirp.size + tail)
        for (i in chirp.indices) {
            val x = chirp[i] * 0.75f
            linRec[pad + i] = x
            // At peak A=0.42*0.75=0.315: H2/H1 = 0.5*0.26*0.315 = 4.10%, H3/H1 = 0.25*0.18*0.315^2 = 0.45% -> true THD ~ 4.12%
            distRec[pad + i] = x + 0.26f * x * x + 0.18f * x * x * x
        }

        val fullLin = AcousticRoomCalibrator.crossCorrelateFftFull(linRec, chirp)
        val fullDist = AcousticRoomCalibrator.crossCorrelateFftFull(distRec, chirp)
        var peakLin = pad
        var bestLin = 0.0
        for (i in 0 until linRec.size) {
            val a = abs(fullLin[i].toDouble())
            if (a > bestLin) {
                bestLin = a
                peakLin = i
            }
        }
        var peakDist = pad
        var bestDist = 0.0
        for (i in 0 until distRec.size) {
            val a = abs(fullDist[i].toDouble())
            if (a > bestDist) {
                bestDist = a
                peakDist = i
            }
        }

        val thdLin = AcousticRoomCalibrator.extractFarinaThdPct(
            fullCorr = fullLin,
            peakIdx = peakLin,
            chirpSamples = chirp.size,
            sampleRate = AcousticRoomCalibrator.SAMPLE_RATE,
        )
        val thdDist = AcousticRoomCalibrator.extractFarinaThdPct(
            fullCorr = fullDist,
            peakIdx = peakDist,
            chirpSamples = chirp.size,
            sampleRate = AcousticRoomCalibrator.SAMPLE_RATE,
        )

        assertTrue("Linear chirp recording must yield near-zero Farina THD (got $thdLin%)", thdLin < 0.3f)
        assertTrue(
            "Nonlinear chirp (~4.12% true H2+H3 THD) must measure accurately within [3.2%, 5.2%] (got dist=$thdDist% vs lin=$thdLin%)",
            thdDist in 3.2f..5.2f,
        )
    }

    @Test
    fun mixedPhaseFirExtractorBypassesFlatDiracAndLinearizesAllPassPhase() {
        val sr = AcousticRoomCalibrator.SAMPLE_RATE

        // 1. Flat Dirac impulse -> must return emptyList() for exact 0-cost bypass
        val diracIr = FloatArray(1024)
        diracIr[256] = 1.0f
        val flatTaps = AcousticRoomCalibrator.extractRoomPhaseFir64(
            ir = diracIr,
            peakIdx = 256,
            sampleRate = sr,
            maxBandHz = 6200.0,
        )
        assertTrue("Flat Dirac IR must bypass mixed-phase FIR (got ${flatTaps.size} taps)", flatTaps.isEmpty())

        // 2. Pure all-pass dispersed IR (2 cascaded 1st-order all-pass stages -> strong excess phase, unity magnitude)
        val dispIr = FloatArray(1024)
        var ap1x = 0.0
        var ap1y = 0.0
        var ap2x = 0.0
        var ap2y = 0.0
        val a1 = 0.78
        val a2 = 0.68
        for (n in dispIr.indices) {
            val x0 = if (n == 256) 1.0 else 0.0
            val y1 = -a1 * x0 + ap1x + a1 * ap1y
            ap1x = x0; ap1y = y1
            val y2 = -a2 * y1 + ap2x + a2 * ap2y
            ap2x = y1; ap2y = y2
            dispIr[n] = y2.toFloat()
        }
        var peakIdx = 256
        var best = 0.0
        for (i in dispIr.indices) {
            val a = abs(dispIr[i].toDouble())
            if (a > best) {
                best = a
                peakIdx = i
            }
        }
        val taps = AcousticRoomCalibrator.extractRoomPhaseFir64(
            ir = dispIr,
            peakIdx = peakIdx,
            sampleRate = sr,
            maxBandHz = 6200.0,
        )
        assertEquals("Dispersed IR must produce 64-tap mixed-phase FIR", AcousticRoomCalibrator.ROOM_PHASE_FIR_TAPS, taps.size)
        assertTrue("All FIR taps must be finite", taps.all { it.isFinite() })

        // Verify unit L2 energy normalization
        var eSum = 0.0
        for (t in taps) eSum += t.toDouble() * t.toDouble()
        assertEquals("64-tap phase FIR must be L2-normalized to unity", 1.0, kotlin.math.sqrt(eSum), 0.02)

        // Convolve dispersed IR with the extracted 64-tap phase FIR -> impulse peak must sharpen
        val conv = DoubleArray(dispIr.size + taps.size)
        for (n in dispIr.indices) {
            val x = dispIr[n].toDouble()
            if (abs(x) < 1e-9) continue
            for (k in taps.indices) conv[n + k] += x * taps[k]
        }
        val origPeak = dispIr.maxOf { abs(it.toDouble()) }
        val convPeak = conv.maxOf { abs(it) }
        assertTrue(
            "Mixed-phase FIR must sharpen dispersed impulse peak (convPeak=$convPeak vs origPeak=$origPeak)",
            convPeak > origPeak * 1.10,
        )

        // Check pure all-pass magnitude flatness in passband (600 Hz, 1.45 kHz, 2.65 kHz)
        for (fHz in listOf(600.0, 1450.0, 2650.0)) {
            var re = 0.0
            var im = 0.0
            for (k in taps.indices) {
                val ang = -2.0 * kotlin.math.PI * fHz * k / sr
                re += taps[k] * kotlin.math.cos(ang)
                im += taps[k] * kotlin.math.sin(ang)
            }
            val magDb = 20.0 * kotlin.math.log10(kotlin.math.hypot(re, im) + 1e-12)
            assertTrue(
                "Phase FIR magnitude at ${fHz} Hz must stay near 0 dB (got $magDb dB)",
                abs(magDb) <= 1.2,
            )
        }
    }

    @Test
    fun surfacePlacementClassifierDetectsTableBedHandheldAndEnforcesHysteresis() {
        val clf = SurfacePlacementDetector.Classifier(holdMs = 2500L)
        var t = 0L

        // 1. Flat & stationary on table for 3 s -> commits TABLE
        var mode = com.example.data.AuraSurfaceMode.NEUTRAL
        repeat(60) {
            t += 50L
            mode = clf.classifySample(0.08f, -0.05f, 9.80f, t)
        }
        assertEquals("Flat stationary tablet must classify as TABLE", com.example.data.AuraSurfaceMode.TABLE, mode)

        // 2. Brief 1.2 s tilt glitch (< 2.5 s hysteresis) must NOT switch away from TABLE
        repeat(24) {
            t += 50L
            mode = clf.classifySample(0.0f, 5.8f, 7.9f, t)
        }
        assertEquals("Brief <2.5 s tilt must NOT leave TABLE due to hysteresis", com.example.data.AuraSurfaceMode.TABLE, mode)

        // 3. Sustained 3.5 s tilted stationary posture (~36 deg) -> commits BED_SOFA
        repeat(70) {
            t += 50L
            mode = clf.classifySample(0.0f, 5.75f, 7.94f, t)
        }
        assertEquals("Sustained tilted stationary posture must classify as BED_SOFA", com.example.data.AuraSurfaceMode.BED_SOFA, mode)

        // 4. Sustained 3.5 s tilted posture with natural hand micro-tremor -> commits HANDHELD
        repeat(70) { idx ->
            t += 50L
            val jitter = if (idx % 2 == 0) 0.28f else -0.28f
            mode = clf.classifySample(0.15f + jitter, 6.20f, 7.55f + jitter * 0.6f, t)
        }
        assertEquals("Sustained tilted posture with micro-tremor must classify as HANDHELD", com.example.data.AuraSurfaceMode.HANDHELD, mode)
    }

    @Test
    fun headPoseSmootherTracksFastMotionWithOneEuroAndGyroFeedForward() {
        val smoother = LiveHeadTracker.HeadPoseSmoother(fallbackDistMeters = 0.55f)
        smoother.onFaceDetected(rawXMeters = 0.0f, rawDistMeters = 0.55f, nowMs = 1_000L)

        // 1. Stationary MEMS gyro noise (< 0.04 rad/s) must be strictly ignored
        val noiseRes = smoother.onGyroYawRate(yawRadPerSec = 0.025f, dtSec = 0.020f, nowMs = 1_020L)
        assertEquals("Sub-threshold MEMS gyro noise must return null", null, noiseRes)

        // 2. Real handheld yaw rotation (-1.4 rad/s -> listener shifts right +x) responds immediately without waiting for camera
        val gyroRes = smoother.onGyroYawRate(yawRadPerSec = -1.4f, dtSec = 0.020f, nowMs = 1_040L)
        assertTrue("Active handheld yaw must publish immediate feed-forward pose", gyroRes != null)
        assertTrue(
            "Negative yaw rate (tablet rotated right) must shift listener x positive (got ${gyroRes!!.xMeters})",
            gyroRes.xMeters > 0.008f && gyroRes.xMeters <= 0.03f,
        )

        // 3. Fast lateral step (+12 cm) at 15 Hz (65 ms frames) locks rapidly via 1-Euro velocity filter + 45 ms lead
        val fastSmoother = LiveHeadTracker.HeadPoseSmoother(fallbackDistMeters = 0.55f)
        fastSmoother.onFaceDetected(rawXMeters = 0.0f, rawDistMeters = 0.55f, nowMs = 2_000L)
        var pose = fastSmoother.onFaceDetected(rawXMeters = 0.12f, rawDistMeters = 0.55f, nowMs = 2_065L)
        for (k in 2..4) {
            pose = fastSmoother.onFaceDetected(rawXMeters = 0.12f, rawDistMeters = 0.55f, nowMs = 2_000L + k * 65L)
        }
        assertTrue(
            "1-Euro + predictive lead must lock >= 8 cm within 4 frames (260 ms) of a 12 cm step (got ${pose.xMeters})",
            pose.xMeters in 0.08f..0.145f,
        )
    }

    @Test
    fun headPoseSmootherScalesPredictionWithAudioLatencyAndPreventsOvershootOnStop() {
        val lowLat = LiveHeadTracker.HeadPoseSmoother(fallbackDistMeters = 0.55f).apply {
            updateAudioLatencyMs(50f)
        }
        val highLat = LiveHeadTracker.HeadPoseSmoother(fallbackDistMeters = 0.55f).apply {
            updateAudioLatencyMs(120f)
        }
        // NaN/Inf latency inputs must be ignored safely
        highLat.updateAudioLatencyMs(Float.NaN)
        highLat.updateAudioLatencyMs(Float.POSITIVE_INFINITY)

        var pLow = lowLat.onFaceDetected(0.0f, 0.55f, 1_000L)
        var pHigh = highLat.onFaceDetected(0.0f, 0.55f, 1_000L)

        // Smooth lateral sweep 0.00 -> 0.12 m at ~0.30 m/s (15 Hz camera, 66 ms/frame)
        for (k in 1..6) {
            val rawX = k * 0.02f
            val ts = 1_000L + k * 66L
            pLow = lowLat.onFaceDetected(rawX, 0.55f, ts)
            pHigh = highLat.onFaceDetected(rawX, 0.55f, ts)
        }
        assertTrue(
            "Higher audio latency (120 ms) must produce larger predictive lead during steady motion than 50 ms (high=${pHigh.xMeters} vs low=${pLow.xMeters})",
            pHigh.xMeters > pLow.xMeters + 0.005f,
        )

        // Abrupt stop at 0.12 m: anti-overshoot guard must prevent overshooting past 0.125 m
        var maxStopX = 0f
        for (s in 1..4) {
            val stopPose = highLat.onFaceDetected(0.12f, 0.55f, 1_000L + (6 + s) * 66L)
            assertTrue("Predicted pose must remain finite on stop", stopPose.xMeters.isFinite())
            if (stopPose.xMeters > maxStopX) maxStopX = stopPose.xMeters
        }
        assertTrue(
            "Abrupt stop at 0.12 m with 120 ms audio latency must not overshoot > 5 mm (maxStopX=$maxStopX)",
            maxStopX <= 0.125f,
        )
    }
}

