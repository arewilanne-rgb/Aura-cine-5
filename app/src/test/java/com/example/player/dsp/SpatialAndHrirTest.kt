package com.example.player.dsp

import com.example.data.AuraCalMode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.log10
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

class SpatialAndHrirTest {

    private val sampleRate = 48000.0

    @Test
    fun hrirBankThreeProfilesHaveUnityMonoCenterSumAndDistinctBinauralResponses() {
        val bank = HrirBank().apply { prepare(sampleRate) }

        val peakIpsiIdx = IntArray(3)
        val peakContraIdx = IntArray(3)
        for (p in 0..2) {
            val ipsi = bank.ipsiTaps(p)
            val contra = bank.contraTaps(p)
            assertEquals("HRIR profile $p must have 64 taps", HrirBank.TAPS, ipsi.size)
            assertEquals("HRIR profile $p contra must have 64 taps", HrirBank.TAPS, contra.size)

            var sumIpsi = 0.0
            var sumContra = 0.0
            var maxI = -1.0
            var maxC = -1.0
            for (k in 0 until HrirBank.TAPS) {
                sumIpsi += ipsi[k]
                sumContra += contra[k]
                if (abs(ipsi[k]) > maxI) {
                    maxI = abs(ipsi[k])
                    peakIpsiIdx[p] = k
                }
                if (abs(contra[k]) > maxC) {
                    maxC = abs(contra[k])
                    peakContraIdx[p] = k
                }
            }
            assertEquals(
                "Profile $p mono-center DC sum (ipsi + contra) must be exact unity to avoid vocal coloration",
                1.0,
                sumIpsi + sumContra,
                1e-6,
            )
            assertTrue(
                "Profile $p contralateral arrival (${peakContraIdx[p]}) must lag ipsilateral (${peakIpsiIdx[p]})",
                peakContraIdx[p] > peakIpsiIdx[p],
            )
        }

        // Wider profiles (Proximite 0 < Cinema 1 < Large 2) must exhibit monotonically increasing ITD lag
        val itd0 = peakContraIdx[0] - peakIpsiIdx[0]
        val itd1 = peakContraIdx[1] - peakIpsiIdx[1]
        val itd2 = peakContraIdx[2] - peakIpsiIdx[2]
        assertTrue(
            "HRIR ITD must widen across profiles Proximite < Cinema < Large (itd0=$itd0, itd1=$itd1, itd2=$itd2)",
            itd0 < itd1 && itd1 < itd2,
        )

        // Pure centered mono voice through Spatial HRIR must stay identical L == R and uncolored
        val spatial = Spatial().apply { prepare(sampleRate) }
        val f = DspFrame().apply {
            sampleRateHz = sampleRate
            calMode = AuraCalMode.NEXT
            isNextOrCustom = true
            isExternalEffective = true
            hrtfActive = true
            hrtfIdx = 1
            hrtfXfGainSm = 0.22
            hrtfConchaMixSm = 0.17
            roomMixSm = 0.0
            rearMixSm = 0.0
            domeMixSm = 0.0
            xtcMixSm = 0.0
        }
        var maxLrDiff = 0.0
        for (n in 0 until 2048) {
            val v = 0.22 * sin(2.0 * PI * 900.0 * n / sampleRate)
            f.midOut = v
            f.sideBase = 0.0
            f.extraSide = 0.0
            spatial.process(f)
            val diff = abs(f.hrtfAddL - f.hrtfAddR)
            if (diff > maxLrDiff) maxLrDiff = diff
        }
        assertTrue(
            "Centered mono voice through 64-tap binaural HRIR must remain strictly symmetric L == R (maxDiff=$maxLrDiff)",
            maxLrDiff < 1e-12,
        )
    }

    @Test
    fun asymmetricXtcAndGeometryCoupledEarlyReflectionsAdaptToHeadAndTabletGeometry() {
        val spatial = Spatial().apply { prepare(sampleRate) }

        // 1. Geometry-coupled early reflection taps adapt smoothly to distance and speaker spacing
        spatial.updateGeometry(spkHalfMeters = 0.12, distMeters = 0.40)
        val nearL1 = spatial.tapL1
        val nearL3 = spatial.tapL3
        val nearR2 = spatial.tapR2
        spatial.updateGeometry(spkHalfMeters = 0.20, distMeters = 0.90)
        assertTrue(
            "Larger distance/spacing must lengthen geometry-coupled early reflection taps " +
                "(L1: $nearL1->${spatial.tapL1}, L3: $nearL3->${spatial.tapL3}, R2: $nearR2->${spatial.tapR2})",
            spatial.tapL1 > nearL1 && spatial.tapL3 > nearL3 && spatial.tapR2 > nearR2,
        )

        // 2. Asymmetric XTC: off-center head (xtcTapFL != xtcTapFR, xtcIldL != xtcIldR) produces distinct L/R cancellation
        // while centered mono voice (side = 0) produces exact 0.0 XTC output
        val spAsym = Spatial().apply {
            prepare(sampleRate)
            updateXtcRegularization(0.00018)
        }
        val fMono = DspFrame().apply {
            sampleRateHz = sampleRate
            calMode = AuraCalMode.NEXT
            isNextOrCustom = true
            isExternalEffective = false
            hrtfActive = false
            xtcMixSm = 0.48
            xtcCpuFade = 1.0
            xtcLpA = 0.28
            xtcTapF = 8.6
            xtcTapFL = 10.5
            xtcTapFR = 6.7
            xtcIldL = 0.94
            xtcIldR = 1.06
            vocGateSmooth = 0.0
        }
        var maxMonoXtc = 0.0
        for (n in 0 until 512) {
            fMono.midOut = 0.30 * sin(2.0 * PI * 600.0 * n / sampleRate)
            fMono.sideBase = 0.0
            fMono.side = 0.0
            spAsym.process(fMono)
            maxMonoXtc = maxOf(maxMonoXtc, abs(fMono.xtcAddL), abs(fMono.xtcAddR))
        }
        assertEquals("Centered mono voice must generate ZERO XTC crosstalk", 0.0, maxMonoXtc, 1e-12)

        // Feed stereo side signal under asymmetric head geometry -> L and R XTC must deviate from pure anti-symmetry
        var asymSq = 0.0
        var sumSq = 0.0
        for (n in 0 until 2048) {
            val s = 0.24 * sin(2.0 * PI * 1150.0 * n / sampleRate)
            fMono.midOut = 0.0
            fMono.sideBase = s
            fMono.side = s
            fMono.sideOut = s
            spAsym.process(fMono)
            if (n >= 256) {
                // For symmetric head (tapFL == tapFR, ildL == ildR), xtcAddR == -xtcAddL so (xtcAddL + xtcAddR) == 0.0
                val asym = fMono.xtcAddL + fMono.xtcAddR
                asymSq += asym * asym
                sumSq += fMono.xtcAddL * fMono.xtcAddL + fMono.xtcAddR * fMono.xtcAddR
            }
        }
        val asymRatio = sqrt(asymSq / (sumSq + 1e-18))
        assertTrue(
            "Asymmetric head offset must generate active, distinct L/R XTC compensation (sumSq=$sumSq, asymRatio=$asymRatio)",
            sumSq > 1e-3 && asymRatio > 0.10,
        )
    }

    @Test
    fun causalFir2x2XtcAchievesRealCrosstalkCancellationWithZeroMonoLeak() {
        val spatial = Spatial().apply { prepare(sampleRate) }
        val tau = 0.000137
        val gContra = 0.82
        val fc = DspTuning.L5_SideAndSpatial.XTC_HI_SHADOW_LANDSCAPE_HZ
        spatial.rebuildXtcFir2x2(tau, tau, gContra, gContra, fc)

        // 1. Evaluate acoustic crosstalk cancellation improvement at 1.8 kHz (symmetric Tab S8U plant)
        val f = 1800.0
        var dRe = 1.0
        var dIm = 0.0
        var cRe = 0.0
        var cIm = 0.0
        val kTaps = spatial.firTapCount()
        for (n in 0 until kTaps) {
            val a = -2.0 * PI * f * n / sampleRate
            val ca = cos(a)
            val sa = sin(a)
            dRe += spatial.firDiagTap(n) * ca
            dIm += spatial.firDiagTap(n) * sa
            cRe += spatial.firCrossLTap(n) * ca
            cIm += spatial.firCrossLTap(n) * sa
        }
        val wl = f / fc
        val lpDen = 1.0 + wl * wl
        val lpRe = 1.0 / lpDen
        val lpIm = -wl / lpDen
        val ph = -2.0 * PI * f * tau
        val pRe = gContra * (lpRe * cos(ph) - lpIm * sin(ph))
        val pIm = gContra * (lpRe * sin(ph) + lpIm * cos(ph))
        val eLRe = dRe + (pRe * cRe - pIm * cIm)
        val eLIm = dIm + (pRe * cIm + pIm * cRe)
        val eRRe = (pRe * dRe - pIm * dIm) + cRe
        val eRIm = (pRe * dIm + pIm * dRe) + cIm
        val drySepDb = 20.0 * log10(1.0 / (hypot(pRe, pIm) + 1e-12))
        val firSepDb = 20.0 * log10((hypot(eLRe, eLIm) + 1e-12) / (hypot(eRRe, eRIm) + 1e-12))
        val improvementDb = firSepDb - drySepDb
        val sideGainDb = 20.0 * log10(hypot(dRe - cRe, dIm - cIm))

        assertTrue(
            "2x2 FIR XTC must deliver >6 dB crosstalk cancellation at 1.8 kHz (got ${improvementDb} dB, firSep=${firSepDb} dB)",
            improvementDb > 6.0,
        )
        assertTrue(
            "2x2 FIR XTC side gain must stay bounded (<+8 dB, got ${sideGainDb} dB)",
            sideGainDb < 8.0,
        )

        // 2. Verify exact zero output on centered mono voice & bypass on V66
        val fMono = DspFrame().apply {
            sampleRateHz = sampleRate
            calMode = AuraCalMode.NEXT
            isNextOrCustom = true
            isExternalEffective = false
            xtcMixSm = 0.68
            xtcCpuFade = 1.0
            xtcTapFL = tau * sampleRate
            xtcTapFR = tau * sampleRate
            xtcIldL = 1.0
            xtcIldR = 1.0
            xtcIldLoL = 1.0
            xtcIldLoR = 1.0
            xtcIldHiL = 1.0
            xtcIldHiR = 1.0
        }
        var maxMonoLeak = 0.0
        for (n in 0 until 512) {
            fMono.midOut = 0.28 * sin(2.0 * PI * 750.0 * n / sampleRate)
            fMono.side = 0.0
            fMono.sideBase = 0.0
            fMono.sideOut = 0.0
            spatial.process(fMono)
            maxMonoLeak = maxOf(maxMonoLeak, abs(fMono.xtcAddL), abs(fMono.xtcAddR))
        }
        assertEquals("2x2 FIR XTC must have zero leak on centered mono voice", 0.0, maxMonoLeak, 1e-12)
    }

    @Test
    fun spatialMidSideExpanderEngagesOnlyOnWideSpeakersMaterial() {
        fun measureExpanderGainDb(
            freqHz: Double,
            isNextOrCustom: Boolean = true,
            isExternalEffective: Boolean = false,
            heritageActive: Boolean = false,
            isStereoSpace: Boolean = false,
            vocGate: Double = 0.0,
            stemVoice: Double = 0.0,
            totalSamples: Int = 36000,
            measureStart: Int = 24000,
        ): Pair<Double, Double> {
            val spatial = Spatial().apply { prepare(sampleRate) }
            val f = DspFrame().apply {
                sampleRateHz = sampleRate
                calMode = if (isNextOrCustom) AuraCalMode.NEXT else AuraCalMode.V66
                this.isNextOrCustom = isNextOrCustom
                this.isExternalEffective = isExternalEffective
                this.heritageActive = heritageActive
                this.isStereoSpace = isStereoSpace
                vocGateSmooth = vocGate
                this.stemVoice = stemVoice
                quietFloorGate = 1.0
                inCrestDbLive = 6.0
                widthGainSm = 1.0
                autoWidthMul = 1.0
                sceneRespirationMode = 0
                dlgPriorityMul = 1.0
                roomMixSm = 0.0
                rearMixSm = 0.0
                domeMixSm = 0.0
                xtcMixSm = 0.0
            }
            var drySq = 0.0
            var outSq = 0.0
            var maxExtra = 0.0
            for (n in 0 until totalSamples) {
                val s = 0.22 * sin(2.0 * PI * freqHz * n / sampleRate)
                f.midOut = 0.0
                f.side = s
                f.sideSpatial = s
                f.sideOut = s
                spatial.process(f)
                if (n >= measureStart) {
                    val out = f.sideBase + f.extraSide
                    drySq += s * s
                    outSq += out * out
                    maxExtra = maxOf(maxExtra, abs(f.extraSide))
                }
            }
            val gainDb = 10.0 * log10((outSq + 1e-18) / (drySq + 1e-18))
            return gainDb to maxExtra
        }

        // (a) Strictly zero on headphones, V66, Heritage, and Stereo mode
        val (_, extraHp) = measureExpanderGainDb(900.0, isExternalEffective = true)
        val (_, extraV66) = measureExpanderGainDb(900.0, isNextOrCustom = false)
        val (_, extraHer) = measureExpanderGainDb(900.0, heritageActive = true)
        val (_, extraSt) = measureExpanderGainDb(900.0, isStereoSpace = true)
        assertEquals("Expander must be strictly 0.0 on headphones", 0.0, extraHp, 1e-12)
        assertEquals("Expander must be strictly 0.0 on V66", 0.0, extraV66, 1e-12)
        assertEquals("Expander must be strictly 0.0 on Heritage", 0.0, extraHer, 1e-12)
        assertEquals("Expander must be strictly 0.0 in Stereo mode", 0.0, extraSt, 1e-12)

        // (b) Strictly zero when vocGate >= 0.50 or stemVoice >= 0.50
        val (_, extraDlg) = measureExpanderGainDb(900.0, vocGate = 0.55)
        val (_, extraStemV) = measureExpanderGainDb(900.0, stemVoice = 0.55)
        assertEquals("Expander must be strictly 0.0 during dialogue (vocGate=0.55)", 0.0, extraDlg, 1e-12)
        assertEquals("Expander must be strictly 0.0 during voice stem (stemVoice=0.55)", 0.0, extraStemV, 1e-12)

        // Anti-pumping: after dialogue stops, a 60 ms micro-pause must open < 35% of steady-state ASW gain
        val (fullGainDb, _) = measureExpanderGainDb(900.0)
        val pauseSpatial = Spatial().apply { prepare(sampleRate) }
        val fp = DspFrame().apply {
            sampleRateHz = sampleRate
            calMode = AuraCalMode.NEXT
            isNextOrCustom = true
            isExternalEffective = false
            heritageActive = false
            isStereoSpace = false
            quietFloorGate = 1.0
            inCrestDbLive = 6.0
            widthGainSm = 1.0
            autoWidthMul = 1.0
            sceneRespirationMode = 0
            dlgPriorityMul = 1.0
            roomMixSm = 0.0
            rearMixSm = 0.0
            domeMixSm = 0.0
            xtcMixSm = 0.0
        }
        for (n in 0 until 12000) {
            val s = 0.22 * sin(2.0 * PI * 900.0 * n / sampleRate)
            fp.side = s; fp.sideSpatial = s; fp.sideOut = s; fp.vocGateSmooth = 0.85
            pauseSpatial.process(fp)
        }
        var pauseDrySq = 0.0
        var pauseOutSq = 0.0
        val pauseSamples = (0.060 * sampleRate).toInt()
        for (n in 0 until pauseSamples) {
            val s = 0.22 * sin(2.0 * PI * 900.0 * n / sampleRate)
            fp.side = s; fp.sideSpatial = s; fp.sideOut = s; fp.vocGateSmooth = 0.0
            pauseSpatial.process(fp)
            if (n >= pauseSamples - 512) {
                val out = fp.sideBase + fp.extraSide
                pauseDrySq += s * s
                pauseOutSq += out * out
            }
        }
        val pauseGainDb = 10.0 * log10((pauseOutSq + 1e-18) / (pauseDrySq + 1e-18))
        assertTrue(
            "60 ms micro-pause must stay well below 35% of steady-state gain (pause=${pauseGainDb} dB vs full=${fullGainDb} dB)",
            pauseGainDb < fullGainDb * 0.35,
        )

        // (c) Spectral shaping: ASW boost at 900 Hz, minimal at 150 Hz and 2850 Hz (Tab S8U resonance guard)
        val (gain150Db, _) = measureExpanderGainDb(150.0)
        val (gain2850Db, _) = measureExpanderGainDb(2850.0)
        assertTrue(
            "ASW expander must boost 900 Hz side by +1.15..+1.75 dB (got $fullGainDb dB)",
            fullGainDb in 1.15..1.75,
        )
        assertTrue(
            "ASW expander must avoid low-bass buildup at 150 Hz (< +0.25 dB, got $gain150Db dB)",
            gain150Db < 0.25,
        )
        assertTrue(
            "ASW expander must stay gentle at Tab S8U 2850 Hz resonance (< +0.55 dB, got $gain2850Db dB)",
            gain2850Db < 0.55,
        )

        // (d) Verify strictly downstream placement: upstream XTC/ER/FDN outputs stay identical whether expander is eligible or not
        fun runWithBus(isStereo: Boolean): DoubleArray {
            val sp = Spatial().apply { prepare(sampleRate) }
            val f = DspFrame().apply {
                sampleRateHz = sampleRate
                calMode = AuraCalMode.NEXT
                isNextOrCustom = true
                isExternalEffective = false
                heritageActive = false
                isStereoSpace = isStereo
                quietFloorGate = 1.0
                inCrestDbLive = 6.0
                widthGainSm = 1.0
                autoWidthMul = 1.0
                sceneRespirationMode = 0
                dlgPriorityMul = 1.0
                roomMixSm = 0.25
                rearMixSm = 0.15
                xtcMixSm = 0.45
                xtcCpuFade = 1.0
                xtcTapFL = 6.6
                xtcTapFR = 6.6
                xtcIldL = 1.0; xtcIldR = 1.0
                xtcIldLoL = 1.0; xtcIldLoR = 1.0
                xtcIldHiL = 1.0; xtcIldHiR = 1.0
            }
            var acc = DoubleArray(4)
            for (n in 0 until 4096) {
                val s = 0.20 * sin(2.0 * PI * 900.0 * n / sampleRate)
                f.side = s; f.sideSpatial = s; f.sideOut = s
                sp.process(f)
                acc[0] += abs(f.xtcAddL); acc[1] += abs(f.xtcAddR)
                acc[2] += abs(f.rL); acc[3] += abs(f.rR)
            }
            return acc
        }
        val busOn = runWithBus(false)
        val busOff = runWithBus(true)
        for (i in 0..3) {
            assertEquals("Upstream XTC/ER bus[$i] must be bit-identical regardless of ASW expander", busOff[i], busOn[i], 1e-12)
        }
    }

    @Test
    fun xtcStereoLinkedSaturationPreservesAsymmetricBalanceAndPhysicalGeometry() {
        val spatial = Spatial().apply { prepare(sampleRate) }

        // 1. Portrait Tab S8 Ultra geometry (0.078 m) must be accepted without clamping up to 0.10 m
        spatial.updateGeometry(spkHalfMeters = 0.078, distMeters = 0.55)
        val portraitR1 = spatial.tapR1
        spatial.updateGeometry(spkHalfMeters = 0.100, distMeters = 0.55)
        val widerR1 = spatial.tapR1
        assertTrue(
            "Portrait spkHalf=0.078 m must yield distinct narrower geometry than 0.100 m (portraitR1=$portraitR1, widerR1=$widerR1)",
            portraitR1 < widerR1,
        )

        // 2. Stereo-linked saturation on strong asymmetric XTC peak:
        //    must bound max(|L|,|R|) <= XTC_OUT_SAT_KNEE and preserve the exact linear L/R RMS ratio
        //    (whereas independent channel tanh flattens the ratio toward 1.0).
        val l5 = DspTuning.L5_SideAndSpatial
        fun measureAsymXtc(amp: Double): Triple<Double, Double, Double> {
            val spSat = Spatial().apply { prepare(sampleRate) }
            val f = DspFrame().apply {
                sampleRateHz = sampleRate
                calMode = AuraCalMode.NEXT
                isNextOrCustom = true
                isExternalEffective = false
                xtcMixSm = 0.82
                xtcCpuFade = 1.0
                xtcHiCpuFade = 1.0
                xtcTapFL = 6.6
                xtcTapFR = 6.6
                xtcTapLoFL = 7.4
                xtcTapLoFR = 7.4
                xtcLoLpA = 0.28
                xtcIldL = 0.88; xtcIldR = 1.12
                xtcIldLoL = 0.85; xtcIldLoR = 1.15
                xtcIldHiL = 0.55; xtcIldHiR = 1.45
                vocGateSmooth = 0.0
                quietFloorGate = 1.0
            }
            var maxPeak = 0.0
            var sqL = 0.0
            var sqR = 0.0
            for (n in 0 until 2048) {
                val s = amp * sin(2.0 * PI * 3200.0 * n / sampleRate)
                f.side = s; f.sideSpatial = s; f.sideOut = s
                spSat.process(f)
                val pk = maxOf(abs(f.xtcAddL), abs(f.xtcAddR))
                if (pk > maxPeak) maxPeak = pk
                if (n >= 512) {
                    sqL += f.xtcAddL * f.xtcAddL
                    sqR += f.xtcAddR * f.xtcAddR
                }
            }
            val rmsL = sqrt(sqL / 1536.0)
            val rmsR = sqrt(sqR / 1536.0)
            return Triple(maxPeak, rmsL, rmsR)
        }
        val (linPeak, linL, linR) = measureAsymXtc(0.05)
        val (satPeak, satL, satR) = measureAsymXtc(2.6)
        val linRatio = linL / (linR + 1e-18)
        val satRatio = satL / (satR + 1e-18)
        assertTrue("Linear reference must stay below knee (linPeak=$linPeak)", linPeak < 0.05)
        assertTrue("Linear reference must show clear L/R asymmetry (linRatio=$linRatio)", linRatio < 0.82)
        assertTrue("Stereo-linked XTC peak must stay <= knee (${l5.XTC_OUT_SAT_KNEE}, got $satPeak)", satPeak <= l5.XTC_OUT_SAT_KNEE + 1e-12)
        assertTrue("Asymmetric XTC test must drive strong saturation region (satPeak=$satPeak)", satPeak > 0.72)
        assertTrue(
            "Stereo-linked saturation must preserve linear L/R RMS ratio (linRatio=$linRatio, satRatio=$satRatio)",
            abs(satRatio - linRatio) < 0.03,
        )
    }

    @Test
    fun nativeStereoDipole2x2SeparatesAndControlsCombRipple() {
        val sp = Spatial().apply { prepare(sampleRate) }
        val d = 0.55
        val spkHalf = 0.163
        sp.rebuildXtcStereoDipole(d = d, hx = 0.0, spkHalf = spkHalf, calOffS = 0.0, isLand = true, s8uCal = true)
        val kTaps = sp.sdTapCount()
        assertEquals("48 kHz Stereo-Dipole FIR must be 64 taps", 64, kTaps)

        // Exact Brown-Duda + Woodworth 2x2 acoustic plant evaluator (identical to WebView TEST 1)
        fun evalPlantBand(hxEval: Double, baffleUs: Double = 16.0): Pair<Double, Double> {
            val c = 343.0; val a = 0.0875; val inv2w0 = a / (2.0 * c)
            val twoPi = 2.0 * PI; val halfPi = 0.5 * PI; val thMax = 2.6179938779914944
            val tRef = d / c
            val dx0 = -spkHalf - hxEval; val dx1 = spkHalf - hxEval
            val r0 = hypot(dx0, d); val r1 = hypot(dx1, d)
            val az0 = atan2(dx0, d); val az1 = atan2(dx1, d)
            fun mkTh(az: Double, right: Boolean): Double {
                var th = abs((if (right) halfPi else -halfPi) - az)
                if (th > PI) th = twoPi - th
                return th
            }
            fun lag(th: Double): Double = if (th < halfPi) -(a / c) * cos(th) else (a / c) * (th - halfPi)
            val th00 = mkTh(az0, false); val th01 = mkTh(az1, false)
            val th10 = mkTh(az0, true); val th11 = mkTh(az1, true)
            val al00 = 1.05 + 0.95 * cos(min(th00, thMax) / thMax * PI)
            val al01 = 1.05 + 0.95 * cos(min(th01, thMax) / thMax * PI)
            val al10 = 1.05 + 0.95 * cos(min(th10, thMax) / thMax * PI)
            val al11 = 1.05 + 0.95 * cos(min(th11, thMax) / thMax * PI)
            val t00 = r0 / c + lag(th00) - tRef; val g00 = d / r0
            val t01 = r1 / c + lag(th01) - tRef + baffleUs * 1e-6; val g01 = d / r1
            val t10 = r0 / c + lag(th10) - tRef + baffleUs * 1e-6; val g10 = d / r0
            val t11 = r1 / c + lag(th11) - tRef; val g11 = d / r1

            fun evalH(al: Double, g: Double, tau: Double, fHz: Double): Pair<Double, Double> {
                val w = twoPi * fHz; val x = w * inv2w0; val x2 = x * x; val invDd = 1.0 / (1.0 + x2)
                val hr = (1.0 + al * x2) * invDd; val hi = (al * x - x) * invDd
                val cs = cos(w * tau); val sn = -sin(w * tau)
                return Pair(g * (hr * cs - hi * sn), g * (hr * sn + hi * cs))
            }

            var sepSum = 0.0; var sepCnt = 0
            var minEarDb = 1e9; var maxEarDb = -1e9
            var fHz = 200.0
            while (fHz <= 3500.0) {
                var dRe = 0.0; var dIm = 0.0
                for (n in 0 until kTaps) {
                    val ang = -twoPi * fHz * n / sampleRate
                    val tap = sp.sdTapL(n)
                    dRe += tap * cos(ang)
                    dIm += tap * sin(ang)
                }
                val (h00Re, h00Im) = evalH(al00, g00, t00, fHz)
                val (h01Re, h01Im) = evalH(al01, g01, t01, fHz)
                val (h10Re, h10Im) = evalH(al10, g10, t10, fHz)
                val (h11Re, h11Im) = evalH(al11, g11, t11, fHz)
                val oLRe = 1.0 + 0.5 * dRe; val oLIm = 0.5 * dIm
                val oRRe = -0.5 * dRe; val oRIm = -0.5 * dIm
                val eLRe = (h00Re * oLRe - h00Im * oLIm) + (h01Re * oRRe - h01Im * oRIm)
                val eLIm = (h00Re * oLIm + h00Im * oLRe) + (h01Re * oRIm + h01Im * oRRe)
                val eRRe = (h10Re * oLRe - h10Im * oLIm) + (h11Re * oRRe - h11Im * oRIm)
                val eRIm = (h10Re * oLIm + h10Im * oLRe) + (h11Re * oRIm + h11Im * oRRe)
                val magL = hypot(eLRe, eLIm) + 1e-12
                val magR = hypot(eRRe, eRIm) + 1e-12
                if (fHz in 350.0..1400.0) {
                    sepSum += 20.0 * log10(magL / magR)
                    sepCnt++
                }
                if (fHz in 2000.0..3500.0) {
                    val magH00 = hypot(h00Re, h00Im) + 1e-12
                    val dbRel = 20.0 * log10(magL / magH00)
                    if (dbRel < minEarDb) minEarDb = dbRel
                    if (dbRel > maxEarDb) maxEarDb = dbRel
                }
                fHz += 25.0
            }
            return Pair(sepSum / sepCnt, maxEarDb - minEarDb)
        }

        val (sep0, rip0) = evalPlantBand(0.0)
        val (sep4p, rip4p) = evalPlantBand(0.04)
        val (sep4m, rip4m) = evalPlantBand(-0.04)
        val sep4Avg = 0.5 * (sep4p + sep4m)
        val rip4Max = maxOf(rip4p, rip4m)
        assertTrue("Stereo-Dipole 0 cm avg sep (350-1400 Hz) must be >= 7.5 dB (got $sep0 dB)", sep0 >= 7.5)
        assertTrue("Stereo-Dipole 0 cm comb ripple (2-3.5 kHz) must be <= 3.8 dB (got $rip0 dB)", rip0 <= 3.8)
        assertTrue("Stereo-Dipole ±4 cm avg sep must be >= 6.0 dB (got $sep4Avg dB)", sep4Avg >= 6.0)
        assertTrue("Stereo-Dipole ±4 cm max comb ripple (2-3.5 kHz) must be <= 3.8 dB (got $rip4Max dB)", rip4Max <= 3.8)
    }

    @Test
    fun discrete51CenterBypassesXtcAndFdn() {
        val chain = DspChain().apply { prepare(sampleRate) }
        val f = chain.frame
        f.calMode = AuraCalMode.NEXT
        f.isNextOrCustom = true
        f.isExternalEffective = false
        f.widthGainSm = 1.38
        f.roomMixSm = 0.22
        f.rearMixSm = 0.35
        f.domeMixSm = 0.32
        f.xtcMixSm = 0.62
        f.subBoostSm = 0.30
        f.midGainSm = 1.06
        f.lookOutGainLinSm = 1.0
        f.abGainLinSm = 1.0
        f.wetSmooth = 1.0
        f.fdnCpuFade = 1.0
        f.xtcCpuFade = 1.0
        f.xtcHiCpuFade = 1.0
        chain.ensureFilters(
            calMode = AuraCalMode.NEXT,
            look = com.example.data.AuraSoundLook.AUTO,
            space = com.example.data.AuraSpaceMode.AURA,
            voice = 0.65f,
            immersion = 0.80f,
            heightSound = true,
            calSighDetail = 1.0f,
            calAmbClarity = 1.0f,
            deviceProfile = DeviceProfileSpec.TAB_S8_ULTRA,
        )

        var maxXtc = 0.0
        var maxFdn = 0.0
        var maxDome = 0.0
        var midEnergy = 0.0
        var otherEnergy = 0.0
        val total = 4800
        for (n in 0 until total) {
            val t = n.toDouble() / sampleRate
            val fcRaw = 0.32 * sin(2.0 * PI * 900.0 * t) + 0.14 * sin(2.0 * PI * 2100.0 * t)
            val fcScaled = 0.70710678 * fcRaw * 0.58
            f.hasDiscreteMultichannel = true
            f.frontL = 0.0; f.frontR = 0.0
            f.fc = fcScaled
            f.lfe = 0.0; f.surL = 0.0; f.surR = 0.0
            chain.processSample(
                rawL = fcScaled,
                rawR = fcScaled,
                effPlaneSep = 1.0,
                effAmb = 1.0,
                voiceSetting = 0.65,
                reducedCpuTier = false,
            )
            maxXtc = maxOf(maxXtc, abs(f.xtcAddL), abs(f.xtcAddR))
            maxFdn = maxOf(maxFdn, abs(f.fdnSigL), abs(f.fdnSigR))
            maxDome = maxOf(maxDome, abs(f.domeSigL), abs(f.domeSigR))
            if (n >= 480) {
                midEnergy += f.midOut * f.midOut
                val nonMidL = f.sideBase + f.extraSide + f.xtcAddL + f.rL + f.fdnSigL + f.rearSigL + f.domeSigL + f.subTotalL
                val nonMidR = -f.sideBase - f.extraSide + f.xtcAddR + f.rR + f.fdnSigR + f.rearSigR + f.domeSigR + f.subTotalR
                otherEnergy += 0.5 * (nonMidL * nonMidL + nonMidR * nonMidR)
            }
        }
        val midShare = midEnergy / (midEnergy + otherEnergy + 1e-18)
        assertEquals("Discrete 5.1 FC must generate exact 0.0 XTC", 0.0, maxXtc, 1e-12)
        assertEquals("Discrete 5.1 FC must generate exact 0.0 FDN", 0.0, maxFdn, 1e-12)
        assertEquals("Discrete 5.1 FC must generate exact 0.0 Dome", 0.0, maxDome, 1e-12)
        assertTrue("Discrete 5.1 FC must keep > 99% energy on midOut (got ${midShare * 100}%)", midShare > 0.99)
    }

    @Test
    fun discrete51LfeFeedsSubBassOnly() {
        val chain = DspChain().apply { prepare(sampleRate) }
        val f = chain.frame
        f.calMode = AuraCalMode.NEXT
        f.isNextOrCustom = true
        f.isExternalEffective = false
        f.widthGainSm = 1.38
        f.roomMixSm = 0.22
        f.rearMixSm = 0.35
        f.domeMixSm = 0.32
        f.xtcMixSm = 0.62
        f.subBoostSm = 0.32
        f.midGainSm = 1.06
        f.lookOutGainLinSm = 1.0
        f.abGainLinSm = 1.0
        f.wetSmooth = 1.0
        f.fdnCpuFade = 1.0
        f.xtcCpuFade = 1.0
        f.xtcHiCpuFade = 1.0
        chain.ensureFilters(
            calMode = AuraCalMode.NEXT,
            look = com.example.data.AuraSoundLook.AUTO,
            space = com.example.data.AuraSpaceMode.AURA,
            voice = 0.65f,
            immersion = 0.80f,
            heightSound = true,
            calSighDetail = 1.0f,
            calAmbClarity = 1.0f,
            deviceProfile = DeviceProfileSpec.TAB_S8_ULTRA,
        )

        var maxMid = 0.0
        var maxSpatial = 0.0
        var subEnergy = 0.0
        val total = 4800
        for (n in 0 until total) {
            val t = n.toDouble() / sampleRate
            val lfeRaw = 0.45 * sin(2.0 * PI * 65.0 * t)
            val lfeScaled = 0.50 * lfeRaw * 0.58
            f.hasDiscreteMultichannel = true
            f.frontL = 0.0; f.frontR = 0.0; f.fc = 0.0
            f.lfe = lfeScaled
            f.surL = 0.0; f.surR = 0.0
            chain.processSample(
                rawL = lfeScaled,
                rawR = lfeScaled,
                effPlaneSep = 1.0,
                effAmb = 1.0,
                voiceSetting = 0.65,
                reducedCpuTier = false,
            )
            maxMid = maxOf(maxMid, abs(f.midOut))
            maxSpatial = maxOf(
                maxSpatial,
                abs(f.xtcAddL), abs(f.xtcAddR),
                abs(f.rL), abs(f.rR),
                abs(f.fdnSigL), abs(f.fdnSigR),
                abs(f.rearSigL), abs(f.rearSigR),
                abs(f.domeSigL), abs(f.domeSigR),
            )
            if (n >= 480) {
                subEnergy += 0.5 * (f.subTotalL * f.subTotalL + f.subTotalR * f.subTotalR)
            }
        }
        assertEquals("Discrete 5.1 LFE must have ZERO leak into VocalPlane midOut", 0.0, maxMid, 1e-12)
        assertEquals("Discrete 5.1 LFE must have ZERO leak into Spatial (XTC/ER/FDN/Rear/Dome)", 0.0, maxSpatial, 1e-12)
        assertTrue("Discrete 5.1 LFE must deliver active sub-bass on SubBass (subEnergy=$subEnergy)", subEnergy > 15.0)
    }

    @Test
    fun stftPrimaryAmbientHermitianDiscriminatesItdAndProtectsVoicesAndHeadphones() {
        val sampleRate = 48000.0
        val total = 48000 // 1.0 s

        fun runCase(useCovPae: Boolean, lBuf: DoubleArray, rBuf: DoubleArray): Triple<Double, Double, Double> {
            val stft = StftDialogueAnalyzer()
            stft.prepare(sampleRate)
            for (n in 0 until total) {
                stft.pushSample(
                    rawL = lBuf[n],
                    rawR = rBuf[n],
                    effPlaneSep = 1.0,
                    effAmb = 1.0,
                    voiceSetting = 0.65,
                    prevVocGateSmooth = stft.stftVocGate,
                    reducedCpuTier = false,
                    sidechainOnly = true,
                    useCovPae = useCovPae,
                )
            }
            return Triple(stft.stftCohObj, stft.stftVocGate, stft.stftCoherence)
        }

        // 1. Coherent panned object with 0.4 ms ITD (19 samples delay)
        val itdL = DoubleArray(total)
        val itdR = DoubleArray(total)
        val src = DoubleArray(total) { n ->
            val t = n / sampleRate
            0.14 * (sin(2.0 * PI * 720.0 * t) + 0.7 * sin(2.0 * PI * 1440.0 * t) + 0.5 * sin(2.0 * PI * 2880.0 * t))
        }
        for (n in 0 until total) {
            itdL[n] = src[n]
            itdR[n] = if (n >= 19) 0.55 * src[n - 19] else 0.0
        }
        val (itdCohObjSpk, _, _) = runCase(useCovPae = true, itdL, itdR)
        val (itdCohObjHp, _, _) = runCase(useCovPae = false, itdL, itdR)
        assertTrue("ITD 0.4ms panned object must classify as coherent Primary (stftCohObj=$itdCohObjSpk)", itdCohObjSpk > 0.70)
        assertEquals("Headphones (useCovPae=false) must strictly bypass stftCohObj", 0.0, itdCohObjHp, 0.0)

        // 2. Stationary uncorrelated diffuse pink-like noise
        val difL = DoubleArray(total)
        val difR = DoubleArray(total)
        var seed = 1337L
        fun rnd(): Double {
            seed = (seed * 1664525L + 1013904223L) and 0xffffffffL
            return (seed.toDouble() / 0xffffffffL.toDouble()) * 2.0 - 1.0
        }
        var bL = 0.0; var bR = 0.0
        for (n in 0 until total) {
            bL = 0.85 * bL + 0.15 * rnd()
            bR = 0.85 * bR + 0.15 * rnd()
            difL[n] = 0.22 * bL
            difR[n] = 0.22 * bR
        }
        val (difCohObj, _, _) = runCase(useCovPae = true, difL, difR)
        assertTrue("Stationary diffuse tail must keep low stftCohObj (got $difCohObj)", difCohObj < 0.20)

        // 3. Centered voice + diffuse stereo bed: vocal gate & coherence must be 0.00 drift bit-identical,
        //    and centered voice must NOT falsely trigger lateral cohObj suppression on the diffuse bed.
        val vmL = DoubleArray(total)
        val vmR = DoubleArray(total)
        for (n in 0 until total) {
            val t = n / sampleRate
            val syll = 0.5 + 0.5 * sin(2.0 * PI * 4.2 * t)
            val v = 0.14 * syll * (sin(2.0 * PI * 180.0 * t) + 0.8 * sin(2.0 * PI * 540.0 * t) +
                0.65 * sin(2.0 * PI * 1450.0 * t) + 0.45 * sin(2.0 * PI * 2650.0 * t))
            vmL[n] = v + 0.45 * difL[n]
            vmR[n] = v + 0.45 * difR[n]
        }
        val (vmCohObj, vmVocSpk, vmCohSpk) = runCase(useCovPae = true, vmL, vmR)
        val (_, vmVocHp, vmCohHp) = runCase(useCovPae = false, vmL, vmR)
        assertEquals("stftVocGate must have 0.0 drift when useCovPae is enabled", vmVocHp, vmVocSpk, 0.0)
        assertEquals("stftCoherence must have 0.0 drift when useCovPae is enabled", vmCohHp, vmCohSpk, 0.0)
        assertTrue("Centered voice over diffuse bed must keep stftCohObj low ($vmCohObj) so background stays natural", vmCohObj < 0.25)
    }

    @Test
    fun wienerHopfXtcLiveHeadTrackedTightensOffAxisSeparation() {
        val d = 0.55
        val spkHalf = 0.163
        val hxOff = 0.08 // 8 cm off-axis lean tracked by front camera

        val spStatic = Spatial().apply { prepare(sampleRate) }
        spStatic.rebuildXtcStereoDipole(d = d, hx = hxOff, spkHalf = spkHalf, calOffS = 0.0, isLand = true, s8uCal = true, liveTracked = false)

        val spLive = Spatial().apply { prepare(sampleRate) }
        spLive.rebuildXtcStereoDipole(d = d, hx = hxOff, spkHalf = spkHalf, calOffS = 0.0, isLand = true, s8uCal = true, liveTracked = true)

        val kTaps = spLive.sdTapCount()
        assertEquals(64, kTaps)

        var asymDiff = 0.0
        var liveVsStaticDiff = 0.0
        for (k in 0 until kTaps) {
            val l = spLive.sdTapL(k)
            val r = spLive.sdTapR(k)
            assertTrue("Live tap L[$k] must be finite", l.isFinite())
            assertTrue("Live tap R[$k] must be finite", r.isFinite())
            asymDiff += abs(l - r)
            liveVsStaticDiff += abs(l - spStatic.sdTapL(k)) + abs(r - spStatic.sdTapR(k))
        }
        assertTrue("Off-axis hx=8 cm must produce asymmetric L/R Wiener-Hopf taps (diff=$asymDiff)", asymDiff > 0.05)
        assertTrue("liveTracked=true must actively tighten Wiener-Hopf taps vs static (diff=$liveVsStaticDiff)", liveVsStaticDiff > 0.05)

        // Verify exact off-axis separation improvement under Brown-Duda plant at hx = +8 cm
        fun evalOffAxisSepDb(sp: Spatial): Double {
            val c = 343.0; val a = 0.0875; val inv2w0 = a / (2.0 * c)
            val twoPi = 2.0 * PI; val halfPi = 0.5 * PI; val thMax = 2.6179938779914944
            val tRef = d / c
            val dx0 = -spkHalf - hxOff; val dx1 = spkHalf - hxOff
            val r0 = hypot(dx0, d); val r1 = hypot(dx1, d)
            val az0 = atan2(dx0, d); val az1 = atan2(dx1, d)
            fun mkTh(az: Double, right: Boolean): Double {
                var th = abs((if (right) halfPi else -halfPi) - az)
                if (th > PI) th = twoPi - th
                return th
            }
            fun lag(th: Double): Double = if (th < halfPi) -(a / c) * cos(th) else (a / c) * (th - halfPi)
            val th00 = mkTh(az0, false); val th01 = mkTh(az1, false)
            val th10 = mkTh(az0, true); val th11 = mkTh(az1, true)
            val al00 = 1.05 + 0.95 * cos(min(th00, thMax) / thMax * PI)
            val al01 = 1.05 + 0.95 * cos(min(th01, thMax) / thMax * PI)
            val al10 = 1.05 + 0.95 * cos(min(th10, thMax) / thMax * PI)
            val al11 = 1.05 + 0.95 * cos(min(th11, thMax) / thMax * PI)
            val t00 = r0 / c + lag(th00) - tRef; val g00 = d / r0
            val t01 = r1 / c + lag(th01) - tRef + 15e-6; val g01 = d / r1
            val t10 = r0 / c + lag(th10) - tRef + 15e-6; val g10 = d / r0
            val t11 = r1 / c + lag(th11) - tRef; val g11 = d / r1
            fun evalH(al: Double, g: Double, tau: Double, fHz: Double): Pair<Double, Double> {
                val w = twoPi * fHz; val x = w * inv2w0; val x2 = x * x; val invDd = 1.0 / (1.0 + x2)
                val hr = (1.0 + al * x2) * invDd; val hi = (al * x - x) * invDd
                val cs = cos(w * tau); val sn = -sin(w * tau)
                return Pair(g * (hr * cs - hi * sn), g * (hr * sn + hi * cs))
            }
            var sepSum = 0.0; var cnt = 0
            var fHz = 600.0
            while (fHz <= 2000.0) {
                var dLRe = 0.0; var dLIm = 0.0; var dRRe = 0.0; var dRIm = 0.0
                for (n in 0 until kTaps) {
                    val ang = -twoPi * fHz * n / sampleRate
                    val ca = cos(ang); val sa = sin(ang)
                    val tl = sp.sdTapL(n); val tr = sp.sdTapR(n)
                    dLRe += tl * ca; dLIm += tl * sa
                    dRRe += tr * ca; dRIm += tr * sa
                }
                val (h00Re, h00Im) = evalH(al00, g00, t00, fHz)
                val (h01Re, h01Im) = evalH(al01, g01, t01, fHz)
                val (h10Re, h10Im) = evalH(al10, g10, t10, fHz)
                val (h11Re, h11Im) = evalH(al11, g11, t11, fHz)
                // Pure Left excitation -> side = +0.5 -> oL = 1 + 0.5*dL, oR = -0.5*dR
                val oLRe = 1.0 + 0.5 * dLRe; val oLIm = 0.5 * dLIm
                val oRRe = -0.5 * dRRe; val oRIm = -0.5 * dRIm
                val eLRe = (h00Re * oLRe - h00Im * oLIm) + (h01Re * oRRe - h01Im * oRIm)
                val eLIm = (h00Re * oLIm + h00Im * oLRe) + (h01Re * oRIm + h01Im * oRRe)
                val eRRe = (h10Re * oLRe - h10Im * oLIm) + (h11Re * oRRe - h11Im * oRIm)
                val eRIm = (h10Re * oLIm + h10Im * oLRe) + (h11Re * oRIm + h11Im * oRRe)
                sepSum += 20.0 * log10((hypot(eLRe, eLIm) + 1e-12) / (hypot(eRRe, eRIm) + 1e-12))
                cnt++
                fHz += 50.0
            }
            return sepSum / cnt
        }

        val sepStatic = evalOffAxisSepDb(spStatic)
        val sepLive = evalOffAxisSepDb(spLive)
        assertTrue(
            "Live head-tracked off-axis separation must stay high and exceed static (live=$sepLive dB vs static=$sepStatic dB)",
            sepLive > 6.5 && sepLive > sepStatic + 0.08,
        )
    }

    @Test
    fun limiterRoomPhaseFirAndCoilThermalGuardPreserveCleanAudioAndBypass() {
        // 1. Exact 0.00e+0 bypass when roomPhaseFir is empty or on headphones
        val limRef = Limiter().apply { prepare(sampleRate) }
        val limHp = Limiter().apply { prepare(sampleRate) }
        val unitFir = List(64) { if (it == 16) 1.0f else 0.0f }
        limHp.configureRoomPhaseFir(unitFir, unitFir)

        val fRef = DspFrame().apply {
            sampleRateHz = sampleRate
            calMode = AuraCalMode.NEXT
            isNextOrCustom = true
            isExternalEffective = true
            roomEqMixSm = 1.0
            wetSmooth = 1.0
            lookOutGainLinSm = 1.0
            abGainLinSm = 1.0
        }
        val fHp = DspFrame().apply {
            sampleRateHz = sampleRate
            calMode = AuraCalMode.NEXT
            isNextOrCustom = true
            isExternalEffective = true
            roomEqMixSm = 1.0
            wetSmooth = 1.0
            lookOutGainLinSm = 1.0
            abGainLinSm = 1.0
        }
        var maxHpDiff = 0.0
        for (n in 0 until 2048) {
            val s = 0.25 * sin(2.0 * PI * 1000.0 * n / sampleRate)
            fRef.midOut = 0.0; fRef.sideBase = s; fRef.rawL = s; fRef.rawR = -s
            fHp.midOut = 0.0; fHp.sideBase = s; fHp.rawL = s; fHp.rawR = -s
            limRef.process(fRef)
            limHp.process(fHp)
            maxHpDiff = maxOf(
                maxHpDiff,
                abs(fRef.outL.toDouble() - fHp.outL.toDouble()),
                abs(fRef.outR.toDouble() - fHp.outR.toDouble()),
            )
        }
        assertEquals("Headphones must strictly bypass 64-tap room phase FIR (0.00e+0)", 0.0, maxHpDiff, 0.0)

        // 2. Active unit-impulse 64-tap FIR on speakers matches bypass RMS within 0.05 dB on 1 kHz sine
        val limBase = Limiter().apply { prepare(sampleRate) }
        val limFir = Limiter().apply { prepare(sampleRate) }
        limFir.configureRoomPhaseFir(unitFir, unitFir)
        val fBase = DspFrame().apply {
            sampleRateHz = sampleRate
            calMode = AuraCalMode.NEXT
            isNextOrCustom = true
            isExternalEffective = false
            roomEqMixSm = 1.0
            wetSmooth = 1.0
            lookOutGainLinSm = 1.0
            abGainLinSm = 1.0
        }
        val fFir = DspFrame().apply {
            sampleRateHz = sampleRate
            calMode = AuraCalMode.NEXT
            isNextOrCustom = true
            isExternalEffective = false
            roomEqMixSm = 1.0
            wetSmooth = 1.0
            lookOutGainLinSm = 1.0
            abGainLinSm = 1.0
        }
        var baseSq = 0.0
        var firSq = 0.0
        for (n in 0 until 4096) {
            val s = 0.20 * sin(2.0 * PI * 1000.0 * n / sampleRate)
            fBase.midOut = s; fBase.rawL = s; fBase.rawR = s
            fFir.midOut = s; fFir.rawL = s; fFir.rawR = s
            limBase.process(fBase)
            limFir.process(fFir)
            if (n >= 512) {
                baseSq += fBase.outL.toDouble() * fBase.outL.toDouble()
                firSq += fFir.outL.toDouble() * fFir.outL.toDouble()
            }
        }
        val gainDb = 10.0 * log10((firSq + 1e-18) / (baseSq + 1e-18))
        assertTrue("Unit-impulse 64-tap phase FIR must preserve unity gain (got $gainDb dB)", abs(gainDb) < 0.05)

        // 3. Voice-coil thermal integrator stays dormant on normal 82 Hz sub-bass, engages gently on sustained 48 Hz overload
        fun runCoilTemp(freqHz: Double, amp: Double, seconds: Double): Double {
            val lim = Limiter().apply {
                prepare(sampleRate)
                configureDeviceProfile(DeviceProfileSpec.TAB_S8_ULTRA)
            }
            val fr = DspFrame().apply {
                sampleRateHz = sampleRate
                calMode = AuraCalMode.NEXT
                isNextOrCustom = true
                isExternalEffective = false
                deviceProfile = DeviceProfileSpec.TAB_S8_ULTRA
                deviceEqMixSm = 1.0
                smartAmpVolDrive = 1.0
                wetSmooth = 1.0
                lookOutGainLinSm = 1.0
                abGainLinSm = 1.0
            }
            val total = (sampleRate * seconds).toInt()
            for (n in 0 until total) {
                val s = amp * sin(2.0 * PI * freqHz * n / sampleRate)
                fr.midOut = s; fr.rawL = s; fr.rawR = s
                lim.process(fr)
            }
            return lim.lastS8uCoilTemp
        }
        val tempNormal = runCoilTemp(freqHz = 82.0, amp = 0.14, seconds = 1.5)
        val tempOverload = runCoilTemp(freqHz = 62.0, amp = 0.78, seconds = 7.0)
        assertTrue("Normal 82 Hz music must keep voice-coil temp below 0.045 threshold (got $tempNormal)", tempNormal < 0.045)
        assertTrue("Sustained 62 Hz high-power overload must engage coil thermal guard (>0.045, got $tempOverload)", tempOverload > 0.045)
    }

    @Test
    fun roomAwareXtcRegularizationBypassesFlatRoomAndDampsMeasuredNotch() {
        val d = 0.55
        val spkHalf = 0.163

        val spBase = Spatial().apply { prepare(sampleRate) }
        spBase.rebuildXtcStereoDipole(d = d, hx = 0.0, spkHalf = spkHalf, calOffS = 0.0, isLand = true, s8uCal = true)

        // 1. roomEqEnabled=false or gentle <= 1.0 dB room bands must produce exact 0.00e+0 identical FIR taps
        val spOff = Spatial().apply { prepare(sampleRate) }
        spOff.configureRoomXtcRegularization(
            roomEqEnabled = false,
            leftBandsDb = listOf(0f, 0f, 0f, 0f, -4.0f, -3.5f, 0f, 0f, 0f),
            rightBandsDb = listOf(0f, 0f, 0f, 0f, -1.0f, -0.5f, 0f, 0f, 0f),
        )
        spOff.rebuildXtcStereoDipole(d = d, hx = 0.0, spkHalf = spkHalf, calOffS = 0.0, isLand = true, s8uCal = true)

        val spFlat = Spatial().apply { prepare(sampleRate) }
        spFlat.configureRoomXtcRegularization(
            roomEqEnabled = true,
            leftBandsDb = listOf(0.4f, -0.5f, 0.3f, -0.6f, 0.8f, -0.7f, 0.5f, -0.4f, 0.2f),
            rightBandsDb = listOf(0.3f, -0.4f, 0.3f, -0.5f, 0.7f, -0.6f, 0.5f, -0.4f, 0.2f),
        )
        spFlat.rebuildXtcStereoDipole(d = d, hx = 0.0, spkHalf = spkHalf, calOffS = 0.0, isLand = true, s8uCal = true)

        val kTaps = spBase.sdTapCount()
        var maxOffDiff = 0.0
        var maxFlatDiff = 0.0
        for (k in 0 until kTaps) {
            maxOffDiff = maxOf(maxOffDiff, abs(spBase.sdTapL(k) - spOff.sdTapL(k)), abs(spBase.sdTapR(k) - spOff.sdTapR(k)))
            maxFlatDiff = maxOf(maxFlatDiff, abs(spBase.sdTapL(k) - spFlat.sdTapL(k)), abs(spBase.sdTapR(k) - spFlat.sdTapR(k)))
        }
        assertEquals("Disabled room EQ must yield exact 0.00e+0 identical XTC taps", 0.0, maxOffDiff, 0.0)
        assertEquals("Flat <=1.0 dB room EQ must yield exact 0.00e+0 identical XTC taps", 0.0, maxFlatDiff, 0.0)

        // 2. Severe asymmetric measured room notch at 720 Hz & 1300 Hz (9-band indices 4 & 5) damps XTC gain selectively there
        val spRoom = Spatial().apply { prepare(sampleRate) }
        spRoom.configureRoomXtcRegularization(
            roomEqEnabled = true,
            leftBandsDb = listOf(0f, 0f, 0f, 0f, -4.0f, -3.8f, 0f, 0f, 0f),
            rightBandsDb = listOf(0f, 0f, 0f, 0f, -1.0f, -1.0f, 0f, 0f, 0f),
        )
        spRoom.rebuildXtcStereoDipole(d = d, hx = 0.0, spkHalf = spkHalf, calOffS = 0.0, isLand = true, s8uCal = true)

        fun evalSdMagDb(sp: Spatial, fHz: Double): Double {
            var re = 0.0
            var im = 0.0
            for (k in 0 until sp.sdTapCount()) {
                val ang = -2.0 * PI * fHz * k / sampleRate
                val t = sp.sdTapL(k)
                re += t * cos(ang)
                im += t * sin(ang)
            }
            return 20.0 * log10(hypot(re, im) + 1e-12)
        }

        val baseNotchDb = evalSdMagDb(spBase, 1000.0)
        val roomNotchDb = evalSdMagDb(spRoom, 1000.0)
        val baseCleanDb = evalSdMagDb(spBase, 400.0)
        val roomCleanDb = evalSdMagDb(spRoom, 400.0)

        assertTrue(
            "Room-aware regularization must measurably damp XTC drive at measured 720-1300 Hz notch (room=$roomNotchDb dB vs base=$baseNotchDb dB)",
            roomNotchDb < baseNotchDb - 0.15,
        )
        assertTrue(
            "Room-aware regularization must preserve clean 400 Hz passband within 0.20 dB (room=$roomCleanDb dB vs base=$baseCleanDb dB)",
            abs(roomCleanDb - baseCleanDb) < 0.20,
        )
    }

    @Test
    fun xtcWorkerTripleBufferStressHasZeroTearingAndCleanCrossfade() {
        val sp = Spatial().apply { prepare(sampleRate) }
        sp.startXtcWorker()
        try {
            val f = DspFrame().apply {
                sampleRateHz = sampleRate
                calMode = AuraCalMode.NEXT
                isNextOrCustom = true
                isExternalEffective = false
                isLandscape = true
                deviceProfile = DeviceProfileSpec.TAB_S8_ULTRA
                distMeters = 0.55
                spkHalfMeters = 0.163
                xtcMixSm = 0.82
                xtcCpuFade = 1.0
                xtcHiCpuFade = 1.0
                xtcIldL = 1.0; xtcIldR = 1.0
                xtcIldLoL = 1.0; xtcIldLoR = 1.0
                xtcIldHiL = 1.0; xtcIldHiR = 1.0
                quietFloorGate = 1.0
            }
            var prevL = 0.0
            var prevR = 0.0
            var maxStep = 0.0
            var nonFinite = 0
            val totalSamples = 24_000
            for (n in 0 until totalSamples) {
                if ((n and 127) == 0) {
                    f.headOffsetMeters = 0.06 * sin(2.0 * PI * n / 4096.0)
                    f.liveHeadActive = true
                    f.liveFaceDetected = true
                }
                if (n == 12_000) {
                    sp.reset()
                    prevL = 0.0
                    prevR = 0.0
                }
                val s = 0.25 * sin(2.0 * PI * 900.0 * n / sampleRate)
                f.side = s; f.sideSpatial = s; f.sideOut = s
                sp.process(f)
                val oL = f.xtcAddL
                val oR = f.xtcAddR
                if (!oL.isFinite() || !oR.isFinite()) {
                    nonFinite++
                } else if (n > 200 && n !in 12_000..12_020) {
                    maxStep = maxOf(maxStep, abs(oL - prevL), abs(oR - prevR))
                }
                prevL = oL
                prevR = oR
                if ((n and 511) == 0) Thread.yield()
            }
            assertEquals("Triple-buffer XTC worker must produce zero NaN/Inf samples", 0, nonFinite)
            val kTaps = sp.sdTapCount()
            var badTaps = 0
            for (k in 0 until kTaps) {
                if (!sp.sdTapL(k).isFinite() || !sp.sdTapR(k).isFinite()) badTaps++
            }
            assertEquals("All FIR taps must remain finite after continuous stress", 0, badTaps)
            assertTrue("XTC crossfade step must stay smooth with zero tearing jump (maxStep=$maxStep)", maxStep < 0.35)
        } finally {
            sp.shutdownXtcWorker()
        }
    }

    @Test
    fun stereoDiffuseAmbienceExtractsUncorrelatedLRAndStaysZeroOnMonoVoice() {
        val stft = StftDialogueAnalyzer().apply { prepare(sampleRate) }

        // 1. Uncorrelated diffuse stereo rain (bandlimited broadband > 250 Hz) -> uncorrelated L/R ambience
        var seedL = 0x123456789ABCDEFL
        var seedR = 0x7F4A7C159E3779B9L
        var lpL = 0.0
        var lpR = 0.0
        val hpA = 1.0 - kotlin.math.exp(-2.0 * PI * 320.0 / sampleRate)
        var sumLL = 0.0
        var sumRR = 0.0
        var sumLR = 0.0
        var count = 0
        val totalDiffuse = (sampleRate * 0.90).toInt()
        val measureStart = (sampleRate * 0.45).toInt()
        for (n in 0 until totalDiffuse) {
            seedL = seedL * 6364136223846793005L + 1442695040888963407L
            seedR = seedR * 6364136223846793005L + 1442695040888963407L
            val wL = (((seedL ushr 33) and 0x7FFFFFFFL).toDouble() / 1073741824.0 - 1.0) * 0.25
            val wR = (((seedR ushr 33) and 0x7FFFFFFFL).toDouble() / 1073741824.0 - 1.0) * 0.25
            lpL += hpA * (wL - lpL)
            lpR += hpA * (wR - lpR)
            val inL = wL - lpL
            val inR = wR - lpR
            stft.pushSample(
                rawL = inL,
                rawR = inR,
                effPlaneSep = 1.0,
                effAmb = 1.0,
                voiceSetting = 0.6,
                prevVocGateSmooth = 0.0,
                reducedCpuTier = false,
                sidechainOnly = true,
                useCovPae = true,
            )
            if (n >= measureStart) {
                val aL = stft.outStemAmbL
                val aR = stft.outStemAmbR
                sumLL += aL * aL
                sumRR += aR * aR
                sumLR += aL * aR
                count++
            }
        }
        val rmsL = sqrt(sumLL / count)
        val rmsR = sqrt(sumRR / count)
        val corrLR = sumLR / (sqrt(sumLL * sumRR) + 1e-18)
        assertTrue("Stereo diffuse ambience L must carry energy (rmsL=$rmsL)", rmsL > 1e-3)
        assertTrue("Stereo diffuse ambience R must carry energy (rmsR=$rmsR)", rmsR > 1e-3)
        assertTrue("Stereo diffuse ambience L/R must stay uncorrelated (corrLR=$corrLR)", abs(corrLR) < 0.25)

        // 2. Pure centered mono voice (L == R) -> strictly zero stereo ambience leak
        stft.reset()
        var maxMonoLeak = 0.0
        val totalMono = (sampleRate * 0.50).toInt()
        for (n in 0 until totalMono) {
            val t = n / sampleRate
            val v = 0.22 * (0.55 * sin(2.0 * PI * 180.0 * t) +
                0.35 * sin(2.0 * PI * 540.0 * t) +
                0.25 * sin(2.0 * PI * 1260.0 * t))
            stft.pushSample(
                rawL = v,
                rawR = v,
                effPlaneSep = 1.0,
                effAmb = 1.0,
                voiceSetting = 0.6,
                prevVocGateSmooth = 0.85,
                reducedCpuTier = false,
                sidechainOnly = true,
                useCovPae = true,
            )
            maxMonoLeak = maxOf(maxMonoLeak, abs(stft.outStemAmbL), abs(stft.outStemAmbR))
        }
        assertTrue("Pure mono voice must produce zero stereo ambience leak (max=$maxMonoLeak)", maxMonoLeak < 1e-6)

        // 3. Coherent lateral object azimuth: ILD+ITD Left (> +0.30), Pure ITD 0.4ms Left (> +0.30), ILD+ITD Right (< -0.30)
        fun runAzimuthProbe(gainL: Double, gainR: Double, delayRSamples: Int, delayLSamples: Int): Double {
            stft.reset()
            val delayBuf = DoubleArray(64)
            var w = 0
            val dur = (sampleRate * 0.35).toInt()
            for (n in 0 until dur) {
                val t = n / sampleRate
                val s = 0.30 * (0.45 * sin(2.0 * PI * 420.0 * t) +
                    0.40 * sin(2.0 * PI * 760.0 * t) +
                    0.35 * sin(2.0 * PI * 1020.0 * t))
                delayBuf[w] = s
                val sL = delayBuf[(w - delayLSamples) and 63] * gainL
                val sR = delayBuf[(w - delayRSamples) and 63] * gainR
                w = (w + 1) and 63
                stft.pushSample(
                    rawL = sL,
                    rawR = sR,
                    effPlaneSep = 1.0,
                    effAmb = 1.0,
                    voiceSetting = 0.6,
                    prevVocGateSmooth = 0.0,
                    reducedCpuTier = false,
                    sidechainOnly = true,
                    useCovPae = true,
                )
            }
            return stft.stftObjAzimuth
        }

        val azLeftIldItd = runAzimuthProbe(gainL = 0.90, gainR = 0.18, delayRSamples = 19, delayLSamples = 0)
        val azLeftPureItd = runAzimuthProbe(gainL = 0.70, gainR = 0.70, delayRSamples = 19, delayLSamples = 0)
        val azRightIldItd = runAzimuthProbe(gainL = 0.18, gainR = 0.90, delayRSamples = 0, delayLSamples = 19)
        assertTrue("Coherent Left object (ILD+ITD) must track positive azimuth (got $azLeftIldItd)", azLeftIldItd > 0.30)
        assertTrue("Coherent Left object (pure 0.4ms ITD) must track positive azimuth (got $azLeftPureItd)", azLeftPureItd > 0.30)
        assertTrue("Coherent Right object (ILD+ITD) must track negative azimuth (got $azRightIldItd)", azRightIldItd < -0.30)
    }

    @Test
    fun velvetNoiseAllPassDecorrelatorHasFlatEnergyLowCorrelationAndZeroMonoLeak() {
        val sp = Spatial().apply { prepare(sampleRate) }

        // 1. Tap structure: 32 taps, exact unit energy on L & R, zero L/R sample-index collision
        val nTaps = sp.vndTapCount()
        assertEquals(32, nTaps)
        var energyL = 0.0
        var energyR = 0.0
        for (i in 0 until nTaps) {
            val gL = sp.vndGainL(i)
            val gR = sp.vndGainR(i)
            energyL += gL * gL
            energyR += gR * gR
            assertTrue("Velvet-noise L/R taps must not collide at index $i", sp.vndTapL(i) != sp.vndTapR(i))
        }
        assertEquals("Velvet-noise L energy must be unit-normalized", 1.0, energyL, 1e-4)
        assertEquals("Velvet-noise R energy must be unit-normalized", 1.0, energyR, 1e-4)

        // 2. Diffuse stereo excitation -> low L/R correlation in Plan 3 output
        val f = DspFrame().apply {
            sampleRateHz = sampleRate
            calMode = AuraCalMode.NEXT
            isNextOrCustom = true
            isExternalEffective = false
            isLandscape = true
            deviceProfile = DeviceProfileSpec.TAB_S8_ULTRA
            roomMixSm = 0.55
            fdnCpuFade = 1.0
            xtcCpuFade = 0.0
            xtcMixSm = 0.0
            quietFloorGate = 1.0
            stemAmb = 0.85
            stemAmbDiffSimult = 0.80
            stemAmbMaskDiffuse = 0.85
            stftOlaDelaySamples = 1024
            dlgPriorityMul = 1.0
            fdnPollLp = 0.36
        }
        var seedL = 0x517CC1B727220A95L
        var seedR = 0x2545F4914F6CDD1DL
        var sumLL = 0.0
        var sumRR = 0.0
        var sumLR = 0.0
        var count = 0
        val dur = (sampleRate * 0.55).toInt()
        val startMeasure = (sampleRate * 0.25).toInt()
        for (n in 0 until dur) {
            seedL = seedL * 6364136223846793005L + 1442695040888963407L
            seedR = seedR * 6364136223846793005L + 1442695040888963407L
            val aL = (((seedL ushr 33) and 0x7FFFFFFFL).toDouble() / 1073741824.0 - 1.0) * 0.22
            val aR = (((seedR ushr 33) and 0x7FFFFFFFL).toDouble() / 1073741824.0 - 1.0) * 0.22
            f.stemAmbAudioL = aL
            f.stemAmbAudioR = aR
            f.stemAmbAudio = 0.5 * (aL - aR)
            f.side = 0.5 * (aL - aR)
            f.sideSpatial = f.side
            f.sideOut = f.side
            sp.process(f)
            if (n >= startMeasure) {
                sumLL += f.fdnSigL * f.fdnSigL
                sumRR += f.fdnSigR * f.fdnSigR
                sumLR += f.fdnSigL * f.fdnSigR
                count++
            }
        }
        val rmsL = sqrt(sumLL / count)
        val rmsR = sqrt(sumRR / count)
        val corrLR = sumLR / (sqrt(sumLL * sumRR) + 1e-18)
        assertTrue("Plan 3 Velvet+FDN L must be active on diffuse ambience (rmsL=$rmsL)", rmsL > 1e-3)
        assertTrue("Plan 3 Velvet+FDN R must be active on diffuse ambience (rmsR=$rmsR)", rmsR > 1e-3)
        assertTrue("Plan 3 Velvet+FDN L/R correlation must stay low (corrLR=$corrLR)", abs(corrLR) < 0.25)

        // 3. Pure centered mono voice -> zero leak into FDN/Velvet-Noise
        sp.reset()
        f.stemAmb = 0.0; f.stemAmbDiffSimult = 0.0; f.stemAmbMaskDiffuse = 0.0
        f.stemVoice = 0.92; f.vocGateSmooth = 0.90; f.stftVocGate = 0.90
        f.stemAmbAudio = 0.0; f.stemAmbAudioL = 0.0; f.stemAmbAudioR = 0.0
        f.side = 0.0; f.sideSpatial = 0.0; f.sideOut = 0.0
        var maxMonoFdn = 0.0
        for (n in 0 until 8_000) {
            val v = 0.30 * sin(2.0 * PI * 440.0 * n / sampleRate)
            f.mid = v; f.midOut = v; f.sigL = v; f.sigR = v
            sp.process(f)
            maxMonoFdn = maxOf(maxMonoFdn, abs(f.fdnSigL), abs(f.fdnSigR))
        }
        assertTrue("Mono voice must have zero Velvet-Noise/FDN leak (max=$maxMonoFdn)", maxMonoFdn < 1e-9)

        // 4. Discrete 5.1 FC alone -> strictly zero bleed into FDN/Velvet-Noise
        sp.reset()
        f.hasDiscreteMultichannel = true
        f.frontL = 0.0; f.frontR = 0.0; f.surL = 0.0; f.surR = 0.0
        f.side = 0.0; f.sideSpatial = 0.0; f.sideOut = 0.0
        f.stemAmb = 0.80; f.stemAmbAudioL = 0.25; f.stemAmbAudioR = -0.25
        var maxFcFdn = 0.0
        for (n in 0 until 8_000) {
            val fc = 0.35 * sin(2.0 * PI * 620.0 * n / sampleRate)
            f.fc = fc; f.mid = fc; f.midOut = fc
            sp.process(f)
            maxFcFdn = maxOf(maxFcFdn, abs(f.fdnSigL), abs(f.fdnSigR))
        }
        assertTrue("Discrete 5.1 FC alone must have strictly zero FDN/Velvet-Noise bleed (max=$maxFcFdn)", maxFcFdn < 1e-9)
    }

    @Test
    fun hybridXtcHighPresenceStaysBoundedAndPreservesOffScreenWidthAndHeadShadow() {
        val sp = Spatial().apply { prepare(sampleRate) }

        fun makeFrame(
            headX: Double,
            ildHiL: Double,
            ildHiR: Double,
            stemAmbVal: Double,
            stemSfxVal: Double,
            cohObj: Double,
            objAz: Double,
        ): DspFrame = DspFrame().apply {
            sampleRateHz = sampleRate
            calMode = AuraCalMode.NEXT
            isNextOrCustom = true
            isExternalEffective = false
            isLandscape = true
            deviceProfile = DeviceProfileSpec.TAB_S8_ULTRA
            distMeters = 0.55
            spkHalfMeters = 0.163
            headOffsetMeters = headX
            xtcMixSm = 0.82
            xtcCpuFade = 1.0
            xtcHiCpuFade = 1.0
            xtcIldL = 1.0; xtcIldR = 1.0
            xtcIldLoL = 1.0; xtcIldLoR = 1.0
            xtcIldHiL = ildHiL; xtcIldHiR = ildHiR
            quietFloorGate = 1.0
            stemAmb = stemAmbVal
            stemSfx = stemSfxVal
            stftCohObj = cohObj
            stftObjAzimuth = objAz
        }

        // 1. High-drive 3.2 kHz with off-center head (+14 cm): bounded <= sat knee & asymmetric head-shadow preserved
        val fShadow = makeFrame(
            headX = 0.14,
            ildHiL = 1.32,
            ildHiR = 0.72,
            stemAmbVal = 0.0,
            stemSfxVal = 0.45,
            cohObj = 0.65,
            objAz = 0.0,
        )
        var peakHi = 0.0
        var sqL = 0.0
        var sqR = 0.0
        var cnt = 0
        for (n in 0 until 4_000) {
            val s = 0.45 * sin(2.0 * PI * 3200.0 * n / sampleRate)
            fShadow.side = s; fShadow.sideSpatial = s; fShadow.sideOut = s
            sp.process(fShadow)
            peakHi = maxOf(peakHi, abs(fShadow.xtcAddL), abs(fShadow.xtcAddR))
            if (n >= 1_500) {
                sqL += fShadow.xtcAddL * fShadow.xtcAddL
                sqR += fShadow.xtcAddR * fShadow.xtcAddR
                cnt++
            }
        }
        val rmsShadowL = sqrt(sqL / cnt)
        val rmsShadowR = sqrt(sqR / cnt)
        assertTrue(
            "Hybrid XTC HF presence must stay bounded <= XTC_OUT_SAT_KNEE (peak=$peakHi)",
            peakHi <= DspTuning.L5_SideAndSpatial.XTC_OUT_SAT_KNEE + 1e-6,
        )
        assertTrue("Hybrid XTC must maintain off-screen 3.2 kHz presence (rmsL=$rmsShadowL)", rmsShadowL > 0.05)
        assertTrue(
            "Hybrid XTC must preserve spherical head-shadow asymmetry at +14 cm (L=$rmsShadowL vs R=$rmsShadowR)",
            rmsShadowL > rmsShadowR * 1.40,
        )

        // 2. DirAC modulation: coherent lateral SFX (900 Hz) drives stronger dipole than pure diffuse ambience,
        //    and positive azimuth micro-steers 3.2 kHz presence toward Left.
        sp.reset()
        val fDiff = makeFrame(0.0, 1.0, 1.0, stemAmbVal = 0.85, stemSfxVal = 0.0, cohObj = 0.05, objAz = 0.0)
        var diffSq = 0.0
        for (n in 0 until 3_000) {
            val s = 0.25 * sin(2.0 * PI * 900.0 * n / sampleRate)
            fDiff.side = s; fDiff.sideSpatial = s; fDiff.sideOut = s
            sp.process(fDiff)
            if (n >= 1_200) diffSq += fDiff.xtcAddL * fDiff.xtcAddL
        }
        sp.reset()
        val fSfx = makeFrame(0.0, 1.0, 1.0, stemAmbVal = 0.0, stemSfxVal = 0.85, cohObj = 0.80, objAz = 0.80)
        var sfxSq = 0.0
        for (n in 0 until 3_000) {
            val s = 0.25 * sin(2.0 * PI * 900.0 * n / sampleRate)
            fSfx.side = s; fSfx.sideSpatial = s; fSfx.sideOut = s
            sp.process(fSfx)
            if (n >= 1_200) sfxSq += fSfx.xtcAddL * fSfx.xtcAddL
        }
        assertTrue(
            "Coherent lateral SFX must drive stronger XTC dipole than pure diffuse ambience (sfx=${sqrt(sfxSq)} vs diff=${sqrt(diffSq)})",
            sfxSq > diffSq * 1.25,
        )

        sp.reset()
        val fAz = makeFrame(0.0, 1.0, 1.0, stemAmbVal = 0.0, stemSfxVal = 0.30, cohObj = 0.80, objAz = 0.85)
        var azSqL = 0.0
        var azSqR = 0.0
        for (n in 0 until 3_000) {
            val s = 0.25 * sin(2.0 * PI * 3200.0 * n / sampleRate)
            fAz.side = s; fAz.sideSpatial = s; fAz.sideOut = s
            sp.process(fAz)
            if (n >= 1_200) {
                azSqL += fAz.xtcAddL * fAz.xtcAddL
                azSqR += fAz.xtcAddR * fAz.xtcAddR
            }
        }
        assertTrue(
            "DirAC positive Left azimuth must micro-steer 3.2 kHz ILD presence toward Left (L=${sqrt(azSqL)} vs R=${sqrt(azSqR)})",
            azSqL > azSqR * 1.08,
        )
    }
}


