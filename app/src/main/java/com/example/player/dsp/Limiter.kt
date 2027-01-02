package com.example.player.dsp

import com.example.data.AuraSurfaceMode
import com.example.player.AcousticRoomCalibrator
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.round
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Multi-band LR4 Headroom, DeviceProfile Final EQ, BS.1770 A/B Loudness Matcher, and Transparent Peak Limiter.
 *
 * Key 20/20 upgrade:
 * - Splits `dir` and `add` into 3 phase-aligned Linkwitz-Riley 4th-order bands (< 200 Hz, 200 Hz–4 kHz, > 4 kHz).
 * - Uses measured original crest factor (`inCrestDb`) to reserve per-band dynamic headroom on climaxes
 *   so immersion up to 100% never crushes peaks or compresses crest factor (< 0.5 dB crest drop).
 */
class Limiter : DspStage {
    private val dirLr4 = LinkwitzRiley4BandSplitter(DspTuning.L7_HeadroomAndFatigue.LR4_LOW_HZ, DspTuning.L7_HeadroomAndFatigue.LR4_HIGH_HZ)
    private val addLr4 = LinkwitzRiley4BandSplitter(DspTuning.L7_HeadroomAndFatigue.LR4_LOW_HZ, DspTuning.L7_HeadroomAndFatigue.LR4_HIGH_HZ)

    // DeviceProfile speaker EQ (loaded dynamically from active DeviceProfileSpec)
    private val devHpf = StereoBiquad()
    private val devLowPunch = StereoBiquad()
    private val devWarmMid = StereoBiquad()
    private val devAirLift = StereoBiquad()
    private var configuredProfile: DeviceProfileSpec? = null

    // SmartAmp < 68 Hz volume-coupled dynamic excursion guard + 2nd-order mechanical X(s) + slow voice-coil thermal guard (Tab S8 Ultra NEXT/CUSTOM speakers only)
    private var s8uSubLpA = 0.00704
    private var s8uSubLpL = 0.0
    private var s8uSubLpR = 0.0
    private var s8uSubEnv = 0.0
    private val s8uExc2 = MonoBiquad()
    private var s8uXDispEnv = 0.0
    private var s8uCoilTemp = 0.0
    private var s8uCoilHeatA = 0.0000035
    private var s8uCoilCoolA = 0.0000015
    private val s8uSlideHp = StereoTptHighPass()
    private var s8uSlideHpHz = 58.0
    private var s8uSlideHpAtk = 0.0017
    private var s8uSlideHpRel = 0.00015
    private var s8uActiveLast = false
    val lastS8uCoilTemp: Double get() = s8uCoilTemp
    val lastS8uSlideHpHz: Double get() = s8uSlideHpHz

    // Up to 9-band acoustic Room Auto-EQ (speakers-only, independent L/R curves + micro-delay + L/R gain trim)
    // Accepts legacy 5-band [140..4200 Hz] and 9-band [125..10500 Hz] profiles with zero allocation in process().
    private val roomEqLeft = Array(9) { MonoBiquad() }
    private val roomEqRight = Array(9) { MonoBiquad() }
    private val configuredRoomEqLeftDb = DoubleArray(9)
    private val configuredRoomEqRightDb = DoubleArray(9)
    private var activeRoomEqCount = 5
    private var roomEqWasActive = false
    private var roomGainTrimL = 1.0
    private var roomGainTrimR = 1.0
    private var roomDelayBufL = DoubleArray(256)
    private var roomDelayBufR = DoubleArray(256)
    private var roomDelayW = 0
    private var roomDelaySamplesL = 0
    private var roomDelaySamplesR = 0
    private var roomEqDirty = true
    private var lastRoomEqLeftRef: List<Float>? = null
    private var lastRoomEqRightRef: List<Float>? = null
    private var lastRoomEqTrimDb: Float = Float.NaN
    private var lastRoomEqDelayUs: Float = Float.NaN
    private var lastRoomEqFs: Double = -1.0
    var hasNonZeroRoomEq: Boolean = false
        private set

    // Mixed-Phase 64-tap excess-phase inverse FIR (speakers-only, zero-alloc double-length mirror ring; empty = exact 0.00e+0 bypass)
    private val roomPhaseFirL = DoubleArray(64)
    private val roomPhaseFirR = DoubleArray(64)
    private val roomPhaseBufL = DoubleArray(128)
    private val roomPhaseBufR = DoubleArray(128)
    private var roomPhaseW = 0
    private var roomPhaseAsym = false
    private var lastRoomPhaseLeftRef: List<Float>? = null
    private var lastRoomPhaseRightRef: List<Float>? = null
    private val cachedRawRoomPhaseL = FloatArray(64)
    private val cachedRawRoomPhaseR = FloatArray(64)
    private var roomPhaseCachedValid = false
    var hasRoomPhaseFir: Boolean = false
        private set

    // Physical surface boundary EQ (Next/Custom built-in speakers only; exact 0.00e+0 bypass on NEUTRAL/headphones/V66/CURRENT)
    private val surfaceEq0 = StereoBiquad()
    private val surfaceEq1 = StereoBiquad()
    private val surfaceEq2 = StereoBiquad()
    private var configuredSurfaceMode: AuraSurfaceMode = AuraSurfaceMode.NEUTRAL
    private var surfaceBandCount = 0
    private var surfaceEqWasActive = false

    // Headphone 7.6 kHz pinna elevation notch
    private val hrtfPinnaNotch = StereoBiquad()

    // [LOOP 7] Long-Duration Ear-Fatigue Shield Suite (Next/Custom only; 0.00 dB on V66/CURRENT):
    // 1) Speaker 3.1 kHz & Headphone 3.4 kHz presence glare shields
    private val fatigueBand = StereoBiquad()
    private val fatigueHpBand = StereoBiquad()
    // 2) Surgical 5.0 kHz "bite" guard (only when HF/mid ratio indicates harsh metallic aggression)
    private val biteBand = StereoBiquad()
    private val biteMidRef = StereoBiquad()
    // 3) Stereo independent L/R 6.6 kHz headphone de-esser
    private val deessHpL = MonoBiquad()
    private val deessHpR = MonoBiquad()
    // 4) Silky >10 kHz air sheen on calm scenes + gentle >3 kHz cumulative dose softening
    private val calmAirBand = StereoBiquad()
    private var doseTiltLpL = 0.0; private var doseTiltLpR = 0.0; private var doseTiltLpA = 0.325
    private var fatigueFastAtk = 0.00083; private var fatigueFastRel = 0.00015
    private var fatigueSlowAtk = 0.000013; private var fatigueSlowRel = 0.000026
    private var fatigueFastEnv = 0.0; private var fatigueSlowEnv = 0.0
    private var fatigueShieldSm = 0.0
    private var fatigueHpFastEnv = 0.0; private var fatigueHpSlowEnv = 0.0
    private var fatigueHpShieldSm = 0.0
    private var biteAtk = 0.0026; private var biteRel = 0.00023
    private var biteEnv = 0.0; private var biteMidEnv = 0.0; private var biteCutSm = 0.0
    private var biteMidEnvL = 0.0; private var biteMidEnvR = 0.0
    private var deessAtk = 0.008; private var deessRel = 0.00055
    private var deessEnvL = 0.0; private var deessEnvR = 0.0
    private var deessDuckL = 0.0; private var deessDuckR = 0.0
    private var doseUpAlpha = 0.0000007; private var doseDownAlpha = 0.0000012
    private var fatigueDose = 0.0
    private var calmAirMixSm = 0.0
    // Aura Next speakers-only phase-coherent 1-pole <44 Hz cone excursion guard (0 dB on normal audio, monotonic trim on heavy rumble)
    private var excLpA = 0.00782
    private var excLpL = 0.0; private var excLpR = 0.0
    private var excAtk = 0.0026; private var excRel = 0.00022
    private var excEnv = 0.0
    // Ratio-driven adaptive 1.95 kHz tablet de-box (speakers-only Next/Custom; 0.00 dB on calm dialogue/1 kHz/headphones)
    private val deboxBand = StereoBiquad()
    private val deboxBodyBand = StereoBiquad()
    private var deboxAtk = 0.00046; private var deboxRel = 0.000087
    private var deboxEnv = 0.0; private var deboxBodyEnv = 0.0; private var deboxCutSm = 0.0

    // BS.1770-4 K-Weighting filters (ref & processed — strictly ITU-R BS.1770-4 RBJ standard!)
    private val kwShelfRef = StereoBiquad()
    private val kwHpfRef = StereoBiquad()
    private val kwShelfProc = StereoBiquad()
    private val kwHpfProc = StereoBiquad()
    private var kwActiveLast = false

    private var sampleRateHz = 48000.0
    private var shareAtk = 0.04
    private var shareRel = 0.0006
    private var crestRel = 0.00017
    // Dual-time-constant program-dependent True-Peak limiter release (20 ms brief peaks -> 250 ms sustained)
    private var finLimRelFast = 0.00104
    private var finLimRelSlow = 0.000083
    private var limHoldTransitionSamples = 720.0
    private var limGrHoldSamples = 0.0
    private var kIntAlpha = 0.00001
    private var slowAlpha = 0.00003
    private var pkDecayAlpha = 0.000012
    private var phraseSlowAlpha = 0.00007
    private var phrasePkDecayAlpha = 0.000083
    private var maxAbStepDbPerCtrl = 0.004

    // Per-band LR4 gain-sharing smoothers
    private var shareLowSm = 1.0
    private var shareMidSm = 1.0
    val lastShareMid: Double get() = shareMidSm
    private var shareHighSm = 1.0
    val lastShareHigh: Double get() = shareHighSm
    private var lowTrimSm = 1.0
    private var crestGuardSm = 1.0
    private var shareAmbSm = 1.0
    val lastShareAmb: Double get() = shareAmbSm
    private var shareGeoSm = 1.0
    val lastShareGeo: Double get() = shareGeoSm
    private var bbShareSm = 1.0
    private var climaxBonusSm = 0.0
    private var climaxAtkAlpha = 0.00026
    private var climaxRelAlpha = 0.000046

    // DC blocker (exact 5.3 Hz cutoff across all sample rates: exp(-2*PI*5.3/fs)) & 2.0 ms predictive lookahead 4x True-Peak limiter (-1.0 dBTP)
    var dcPole: Double = exp(-2.0 * PI * 5.3 / 48000.0)
        private set
    private var dcPrevInL = 0.0; private var dcPrevOutL = 0.0
    private var dcPrevInR = 0.0; private var dcPrevOutR = 0.0
    private var finLimGain = 1.0
    private var finLimHoldGain = 1.0

    // Lookahead ring buffer (1.50 ms at fs -> smooth C1 predictive ramp before peak arrives, exact -1.0 dBTP ceiling)
    var lookaheadSamples: Int = 72
        private set
    private var laMask = 127
    private var laWrite = 0
    private var laBufL = DoubleArray(128)
    private var laBufR = DoubleArray(128)
    private var laRefL = DoubleArray(128)
    private var laRefR = DoubleArray(128)
    private var laTgtBuf = DoubleArray(128) { 1.0 }
    private var laAtkAlpha = 0.045
    // True 4x oversampling polyphase FIR (8-tap Hann-windowed sinc evaluating phases 0.25, 0.50, 0.75)
    private val tpC25 = DoubleArray(8)
    private val tpC50 = DoubleArray(8)
    private val tpC75 = DoubleArray(8)
    private val laHistL = DoubleArray(8)
    private val laHistR = DoubleArray(8)
    private var laHistW = 0
    // O(1) amortized monotonic deque tracking minimum 4x True-Peak gain across the 2.0 ms lookahead window
    private var dqSample = LongArray(128)
    private var dqGain = DoubleArray(128)
    private var dqHead = 0
    private var dqTail = 0
    private var dqMask = 127
    private var laSampleCounter = 0L

    // BS.1770 integrated energies & A/B gain state
    private val refKPowerByMode = DoubleArray(4) { 1e-6 }
    private val procKPowerByMode = DoubleArray(4) { 1e-6 }
    private var dlgKPowerRef = 1e-6
    private var dlgKPowerProc = 1e-6
    private var dlgKAlpha = 0.000015
    private var dlgActiveFrames = 0
    private var refInstPowerSmooth = 1e-6
    private var refPwrAlpha = 0.00007
    private var abQuietReliefSm = 0.0
    private var abQuietAtkCtrl = 0.011
    private var abQuietRelCtrl = 0.0038
    var abGainDbSmooth = 0.0
        private set
    var abGainLin = 1.0
        private set

    // Objective telemetry trackers (Input/Output Crest, true 4x polyphase True-Peak, L/R Correlation, Width)
    private var inPkFast = 0.0
    private var inPwrSlow = 1e-9
    private var phrasePkFast = 0.0
    private var phrasePwrSlow = 1e-9
    private var dryDecimCnt = 0
    private var dirPwrSlow = 1e-9
    private var ambPwrSlow = 1e-12
    private var outPkFast = 0.0
    private var outPwrSlow = 1e-9
    private var tpMax = 0.0
    private val tpHistL = DoubleArray(8)
    private val tpHistR = DoubleArray(8)
    private var tpHistW = 0
    private var laTpHotCountdown = 0
    private var tpOutHotCountdown = 0
    private var tmpOutL = 0.0
    private var tmpOutR = 0.0
    private var corrLR = 0.0; private var corrLL = 1e-12; private var corrRR = 1e-12
    private var corrMid = 1e-12; private var corrSide = 0.0

    companion object {
        // Exact -1.000 dBTP linear ceiling (10^(-1/20)) sourced from DspTuning.L7_HeadroomAndFatigue
        private const val TRUE_PEAK_CEIL = DspTuning.L7_HeadroomAndFatigue.TRUE_PEAK_CEIL_LIN
        // Safe exact short-circuit threshold: Hann-sinc 8-tap L1 norm (~1.31) * 0.54 = 0.707 < TRUE_PEAK_CEIL (0.875)
        private const val LA_TP_SAFE_SKIP = 0.54
    }

    private fun buildTruePeak4xPolyphaseKernels() {
        fun fillPhase(u: Double, dst: DoubleArray) {
            var sum = 0.0
            for (j in 0 until 8) {
                // Taps j=0..7 map to x[n-7]..x[n]; center interval is between j=3 (x[n-4]) and j=4 (x[n-3])
                val d = (3.0 + u) - j.toDouble()
                val sinc = if (abs(d) < 1e-12) 1.0 else kotlin.math.sin(PI * d) / (PI * d)
                val win = 0.5 + 0.5 * kotlin.math.cos(PI * d / 4.0)
                val coeff = sinc * win
                dst[j] = coeff
                sum += coeff
            }
            val inv = 1.0 / sum
            for (j in 0 until 8) dst[j] *= inv
        }
        fillPhase(0.25, tpC25)
        fillPhase(0.50, tpC50)
        fillPhase(0.75, tpC75)
    }

    /** Evaluates true 4x oversampled peak across integer sample x[n-3] and inter-sample phases 0.25, 0.50, 0.75 (unrolled). */
    private fun evalTruePeak4x(hist: DoubleArray, latestIdx: Int): Double {
        val c25 = tpC25
        val c50 = tpC50
        val c75 = tpC75
        // j=0 is oldest sample (latestIdx - 7), j=7 is newest sample (latestIdx)
        val s0 = hist[(latestIdx - 7) and 7]
        val s1 = hist[(latestIdx - 6) and 7]
        val s2 = hist[(latestIdx - 5) and 7]
        val s3 = hist[(latestIdx - 4) and 7]
        val s4 = hist[(latestIdx - 3) and 7]
        val s5 = hist[(latestIdx - 2) and 7]
        val s6 = hist[(latestIdx - 1) and 7]
        val s7 = hist[latestIdx]
        val p25 = c25[0] * s0 + c25[1] * s1 + c25[2] * s2 + c25[3] * s3 + c25[4] * s4 + c25[5] * s5 + c25[6] * s6 + c25[7] * s7
        val p50 = c50[0] * s0 + c50[1] * s1 + c50[2] * s2 + c50[3] * s3 + c50[4] * s4 + c50[5] * s5 + c50[6] * s6 + c50[7] * s7
        val p75 = c75[0] * s0 + c75[1] * s1 + c75[2] * s2 + c75[3] * s3 + c75[4] * s4 + c75[5] * s5 + c75[6] * s6 + c75[7] * s7
        val intPk = max(abs(s4), abs(s3))
        val interPk = max(abs(p50), max(abs(p25), abs(p75)))
        return max(intPk, interPk)
    }

    override fun prepare(sampleRateHz: Double) {
        this.sampleRateHz = sampleRateHz
        buildTruePeak4xPolyphaseKernels()
        dirLr4.configure(sampleRateHz)
        addLr4.configure(sampleRateHz)
        val l7 = DspTuning.L7_HeadroomAndFatigue
        val l6 = DspTuning.L6_Bs1770Match
        hrtfPinnaNotch.setPeakingAnalogMatched(sampleRateHz, 7600.0, 2.60, -2.0)
        fatigueBand.setBandPass(sampleRateHz, l7.FATIGUE_BAND_HZ, l7.FATIGUE_BAND_Q)
        fatigueHpBand.setBandPass(sampleRateHz, l7.FATIGUE_HP_BAND_HZ, l7.FATIGUE_HP_BAND_Q)
        biteBand.setBandPass(sampleRateHz, l7.BITE_GUARD_HZ, l7.BITE_GUARD_Q)
        biteMidRef.setBandPass(sampleRateHz, 1000.0, 0.65)
        deessHpL.setBandPass(sampleRateHz, l7.DEESS_HP_HZ, l7.DEESS_HP_Q)
        deessHpR.setBandPass(sampleRateHz, l7.DEESS_HP_HZ, l7.DEESS_HP_Q)
        calmAirBand.setHighShelfAnalogMatched(sampleRateHz, l7.CALM_AIR_HZ, l7.CALM_AIR_Q, l7.CALM_AIR_DB)
        doseTiltLpA = 1.0 - exp(-2.0 * PI * 3000.0 / sampleRateHz)
        fatigueFastAtk = 1.0 - exp(-1.0 / (sampleRateHz * 0.025))
        fatigueFastRel = 1.0 - exp(-1.0 / (sampleRateHz * 0.140))
        fatigueSlowAtk = 1.0 - exp(-1.0 / (sampleRateHz * 1.600))
        fatigueSlowRel = 1.0 - exp(-1.0 / (sampleRateHz * 0.800))
        biteAtk = 1.0 - exp(-1.0 / (sampleRateHz * l7.BITE_ATK_MS * 0.001))
        biteRel = 1.0 - exp(-1.0 / (sampleRateHz * l7.BITE_REL_MS * 0.001))
        deessAtk = 1.0 - exp(-1.0 / (sampleRateHz * 0.0025))
        deessRel = 1.0 - exp(-1.0 / (sampleRateHz * 0.042))
        doseUpAlpha = 1.0 - exp(-1.0 / (sampleRateHz * l7.DOSE_TAU_UP_S))
        doseDownAlpha = 1.0 - exp(-1.0 / (sampleRateHz * l7.DOSE_TAU_DOWN_S))
        excLpA = 1.0 - exp(-2.0 * PI * l7.EXC_GUARD_LP_HZ / sampleRateHz)
        s8uSubLpA = 1.0 - exp(-2.0 * PI * 54.0 / sampleRateHz)
        s8uExc2.setLowPass(sampleRateHz, 148.0, 0.85)
        s8uCoilHeatA = 1.0 - exp(-1.0 / (sampleRateHz * 6.0))
        s8uCoilCoolA = 1.0 - exp(-1.0 / (sampleRateHz * 14.0))
        excAtk = 1.0 - exp(-1.0 / (sampleRateHz * 0.008))
        excRel = 1.0 - exp(-1.0 / (sampleRateHz * 0.095))
        val l5 = DspTuning.L5_SideAndSpatial
        deboxBand.setBandPass(sampleRateHz, l5.DEBOX_CENTER_HZ, l5.DEBOX_Q)
        deboxBodyBand.setBandPass(sampleRateHz, l5.DEBOX_BODY_HZ, 0.70)
        deboxAtk = 1.0 - exp(-1.0 / (sampleRateHz * l5.DEBOX_ATK_MS * 0.001))
        deboxRel = 1.0 - exp(-1.0 / (sampleRateHz * l5.DEBOX_REL_MS * 0.001))

        kwShelfRef.setHighShelf(sampleRateHz, 1681.97, 0.7071, 4.0)
        kwHpfRef.setHighPass(sampleRateHz, 38.135, 0.5003)
        kwShelfProc.setHighShelf(sampleRateHz, 1681.97, 0.7071, 4.0)
        kwHpfProc.setHighPass(sampleRateHz, 38.135, 0.5003)

        shareAtk = 1.0 - exp(-1.0 / (sampleRateHz * 0.0005))
        shareRel = 1.0 - exp(-1.0 / (sampleRateHz * 0.032))
        crestRel = 1.0 - exp(-1.0 / (sampleRateHz * 0.140))
        climaxAtkAlpha = 1.0 - exp(-1.0 / (sampleRateHz * 0.080))
        climaxRelAlpha = 1.0 - exp(-1.0 / (sampleRateHz * 0.450))
        finLimRelFast = 1.0 - exp(-1.0 / (sampleRateHz * l7.LIM_FAST_REL_MS * 0.001))
        finLimRelSlow = 1.0 - exp(-1.0 / (sampleRateHz * l7.LIM_SLOW_REL_MS * 0.001))
        limHoldTransitionSamples = (sampleRateHz * l7.LIM_HOLD_TRANSITION_MS * 0.001).coerceAtLeast(16.0)
        kIntAlpha = 1.0 - exp(-1.0 / (sampleRateHz * 2.2))
        dlgKAlpha = 1.0 - exp(-1.0 / (sampleRateHz * 1.4))
        s8uSlideHpAtk = 1.0 - exp(-1.0 / (sampleRateHz * 0.012))
        s8uSlideHpRel = 1.0 - exp(-1.0 / (sampleRateHz * 0.140))
        s8uSlideHp.setCutoff(sampleRateHz, 58.0, 0.7071067811865476)
        refPwrAlpha = 1.0 - exp(-1.0 / (sampleRateHz * 0.300))
        slowAlpha = 1.0 - exp(-1.0 / (sampleRateHz * 0.700))
        pkDecayAlpha = 1.0 - exp(-1.0 / (sampleRateHz * 1.800))
        phraseSlowAlpha = 1.0 - exp(-1.0 / (sampleRateHz * 0.350))
        phrasePkDecayAlpha = 1.0 - exp(-1.0 / (sampleRateHz * 0.450))
        val ctrlRateHz = sampleRateHz / 64.0
        maxAbStepDbPerCtrl = l6.MAX_SLEW_DB_PER_SEC / ctrlRateHz
        abQuietAtkCtrl = 1.0 - exp(-1.0 / (ctrlRateHz * l6.QUIET_RELIEF_ATK_SEC))
        abQuietRelCtrl = 1.0 - exp(-1.0 / (ctrlRateHz * l6.QUIET_RELIEF_REL_SEC))
        dcPole = exp(-2.0 * PI * l7.DC_BLOCKER_HZ / sampleRateHz)

        // Configure 1.50 ms predictive lookahead ring buffer (72 samples @ 48 kHz, -25% algorithmic latency)
        val laLen = (sampleRateHz * 0.0015).toInt().coerceIn(12, 512)
        lookaheadSamples = laLen
        var cap = 128
        while (cap < laLen + 16) cap = cap shl 1
        if (laBufL.size != cap) {
            laBufL = DoubleArray(cap)
            laBufR = DoubleArray(cap)
            laRefL = DoubleArray(cap)
            laRefR = DoubleArray(cap)
            laTgtBuf = DoubleArray(cap) { 1.0 }
            dqSample = LongArray(cap)
            dqGain = DoubleArray(cap)
        }
        laMask = cap - 1
        dqMask = cap - 1
        // Smooth predictive ramp reaches ~99% of target gain across the 1.50 ms lookahead window
        laAtkAlpha = 1.0 - exp(-4.5 / (laLen - 4).coerceAtLeast(4).toDouble())

        configuredProfile = null
        configureDeviceProfile(DeviceProfileSpec.TAB_S8_ULTRA)
        roomEqDirty = true
        applyRoomEqCoefficients()
        applySurfaceModeCoefficients()
        reset()
    }

    override fun reset() {
        dirLr4.resetState()
        addLr4.resetState()
        devHpf.resetState(); devLowPunch.resetState(); devWarmMid.resetState(); devAirLift.resetState()
        for (i in 0 until 9) {
            roomEqLeft[i].resetState()
            roomEqRight[i].resetState()
        }
        roomEqWasActive = false
        surfaceEq0.resetState(); surfaceEq1.resetState(); surfaceEq2.resetState()
        surfaceEqWasActive = false
        s8uSubLpL = 0.0; s8uSubLpR = 0.0; s8uSubEnv = 0.0
        s8uExc2.resetState(); s8uXDispEnv = 0.0; s8uCoilTemp = 0.0
        s8uSlideHp.resetState(); s8uSlideHp.setCutoff(sampleRateHz, 58.0, 0.7071067811865476); s8uSlideHpHz = 58.0; s8uActiveLast = false
        roomDelayBufL.fill(0.0); roomDelayBufR.fill(0.0); roomDelayW = 0
        roomPhaseBufL.fill(0.0); roomPhaseBufR.fill(0.0); roomPhaseW = 0
        hrtfPinnaNotch.resetState()
        fatigueBand.resetState()
        fatigueHpBand.resetState()
        biteBand.resetState()
        biteMidRef.resetState()
        deessHpL.resetState()
        deessHpR.resetState()
        calmAirBand.resetState()
        doseTiltLpL = 0.0; doseTiltLpR = 0.0
        fatigueFastEnv = 0.0; fatigueSlowEnv = 0.0; fatigueShieldSm = 0.0; calmAirMixSm = 0.0
        fatigueHpFastEnv = 0.0; fatigueHpSlowEnv = 0.0; fatigueHpShieldSm = 0.0
        biteEnv = 0.0; biteMidEnv = 0.0; biteCutSm = 0.0
        biteMidEnvL = 0.0; biteMidEnvR = 0.0
        deessEnvL = 0.0; deessEnvR = 0.0; deessDuckL = 0.0; deessDuckR = 0.0
        fatigueDose = 0.0
        excLpL = 0.0; excLpR = 0.0; excEnv = 0.0
        deboxBand.resetState(); deboxBodyBand.resetState()
        deboxEnv = 0.0; deboxBodyEnv = 0.0; deboxCutSm = 0.0
        kwShelfRef.resetState(); kwHpfRef.resetState()
        kwShelfProc.resetState(); kwHpfProc.resetState()
        kwActiveLast = false
        shareLowSm = 1.0; shareMidSm = 1.0; shareHighSm = 1.0; lowTrimSm = 1.0; crestGuardSm = 1.0; shareAmbSm = 1.0; shareGeoSm = 1.0; bbShareSm = 1.0
        climaxBonusSm = 0.0
        dcPrevInL = 0.0; dcPrevOutL = 0.0; dcPrevInR = 0.0; dcPrevOutR = 0.0
        finLimGain = 1.0; finLimHoldGain = 1.0; limGrHoldSamples = 0.0
        laBufL.fill(0.0); laBufR.fill(0.0); laRefL.fill(0.0); laRefR.fill(0.0)
        laTgtBuf.fill(1.0)
        laWrite = 0
        laHistL.fill(0.0); laHistR.fill(0.0); laHistW = 0
        laTpHotCountdown = 0; tpOutHotCountdown = 0
        dqHead = 0; dqTail = 0; laSampleCounter = 0L
        refKPowerByMode.fill(1e-6)
        procKPowerByMode.fill(1e-6)
        dlgKPowerRef = 1e-6; dlgKPowerProc = 1e-6; dlgActiveFrames = 0
        refInstPowerSmooth = 1e-6
        abQuietReliefSm = 0.0
        abGainDbSmooth = 0.0; abGainLin = 1.0
        inPkFast = 0.0; inPwrSlow = 1e-9; phrasePkFast = 0.0; phrasePwrSlow = 1e-9; dryDecimCnt = 0
        dirPwrSlow = 1e-9; ambPwrSlow = 1e-12
        outPkFast = 0.0; outPwrSlow = 1e-9
        tpMax = 0.0; tpHistL.fill(0.0); tpHistR.fill(0.0); tpHistW = 0
        corrLR = 0.0; corrLL = 1e-12; corrRR = 1e-12; corrMid = 1e-12; corrSide = 0.0
    }

    fun configureDeviceProfile(profile: DeviceProfileSpec) {
        if (configuredProfile === profile) return
        configuredProfile = profile
        devHpf.setHighPass(sampleRateHz, profile.hpfHz, 0.7071)
        devLowPunch.setPeakingAnalogMatched(sampleRateHz, profile.lowPunchHz, profile.lowPunchQ, profile.lowPunchDb)
        devWarmMid.setPeakingAnalogMatched(sampleRateHz, profile.warmMidHz, profile.warmMidQ, profile.warmMidDb)
        devAirLift.setPeakingAnalogMatched(sampleRateHz, profile.airLiftHz, profile.airLiftQ, profile.airLiftDb)
    }

    /** Configures the speakers-only Room Auto-EQ symmetrically (legacy 5-band or 9-band 125..10500 Hz). */
    fun configureRoomEq(bandsDb: List<Float>) {
        configureRoomEqAsymmetric(bandsDb, bandsDb, 0f, 0f)
    }

    /**
     * Configures independent L/R Room Auto-EQ (5-band legacy [140..4200 Hz, Q=1.15] or
     * 9-band [125..10500 Hz, Q=1.45]), L/R gain trim (+/-2.0 dB), and micro-delay alignment (+/-1.5 ms).
     */
    fun configureRoomEqAsymmetric(
        leftBandsDb: List<Float>,
        rightBandsDb: List<Float>,
        lrGainTrimDb: Float = 0f,
        lrDelayMicros: Float = 0f,
    ) {
        if (!roomEqDirty && leftBandsDb === lastRoomEqLeftRef && rightBandsDb === lastRoomEqRightRef &&
            lrGainTrimDb == lastRoomEqTrimDb && lrDelayMicros == lastRoomEqDelayUs && sampleRateHz == lastRoomEqFs
        ) {
            return
        }
        val newCount = if (leftBandsDb.size == 9 || rightBandsDb.size == 9) 9 else 5
        var changed = roomEqDirty || (newCount != activeRoomEqCount)
        activeRoomEqCount = newCount
        val centers = if (newCount == 9) {
            AcousticRoomCalibrator.ROOM_EQ_CENTERS_HZ_9
        } else {
            AcousticRoomCalibrator.ROOM_EQ_CENTERS_HZ
        }
        val minGain = if (newCount == 9) -4.0 else -3.5
        var anyActive = false
        for (i in 0 until 9) {
            val clL: Double
            val clR: Double
            if (i < newCount) {
                val fc = centers[i]
                val maxGain = if (newCount == 9) {
                    when {
                        fc >= 10_000.0 -> 1.5
                        fc >= 4_000.0 -> 2.0
                        else -> 4.0
                    }
                } else {
                    if (i == 4) 1.5 else 3.5
                }
                val rawL = leftBandsDb.getOrNull(i)?.toDouble()?.takeIf { it.isFinite() } ?: 0.0
                val rawR = rightBandsDb.getOrNull(i)?.toDouble()?.takeIf { it.isFinite() } ?: 0.0
                clL = rawL.coerceIn(minGain, maxGain)
                clR = rawR.coerceIn(minGain, maxGain)
            } else {
                clL = 0.0
                clR = 0.0
            }
            if (abs(clL - configuredRoomEqLeftDb[i]) > 0.005) {
                configuredRoomEqLeftDb[i] = clL
                changed = true
            }
            if (abs(clR - configuredRoomEqRightDb[i]) > 0.005) {
                configuredRoomEqRightDb[i] = clR
                changed = true
            }
            if (i < newCount && (abs(configuredRoomEqLeftDb[i]) > 0.03 || abs(configuredRoomEqRightDb[i]) > 0.03)) {
                anyActive = true
            }
        }
        val trimDb = lrGainTrimDb.toDouble().takeIf { it.isFinite() }?.coerceIn(-2.0, 2.0) ?: 0.0
        if (abs(trimDb) > 0.05) anyActive = true
        // Attenuate louder side only (never boosts above 0 dB)
        roomGainTrimL = if (trimDb < 0.0) 10.0.pow(trimDb / 20.0) else 1.0
        roomGainTrimR = if (trimDb > 0.0) 10.0.pow(-trimDb / 20.0) else 1.0

        val delayUs = lrDelayMicros.toDouble().takeIf { it.isFinite() }?.coerceIn(-1500.0, 1500.0) ?: 0.0
        val delaySamples = round((abs(delayUs) * 1e-6) * sampleRateHz).toInt().coerceIn(0, 180)
        if (delaySamples > 0) anyActive = true
        roomDelaySamplesL = if (delayUs > 0.0) delaySamples else 0
        roomDelaySamplesR = if (delayUs < 0.0) delaySamples else 0

        hasNonZeroRoomEq = anyActive
        if (changed) {
            applyRoomEqCoefficients()
        }
        lastRoomEqLeftRef = leftBandsDb
        lastRoomEqRightRef = rightBandsDb
        lastRoomEqTrimDb = lrGainTrimDb
        lastRoomEqDelayUs = lrDelayMicros
        lastRoomEqFs = sampleRateHz
    }

    /** Configures the 64-tap mixed-phase excess-phase inverse FIR (empty = exact 0.00e+0 bypass). */
    fun configureRoomPhaseFir(leftTaps: List<Float>, rightTaps: List<Float>) {
        if (leftTaps === lastRoomPhaseLeftRef && rightTaps === lastRoomPhaseRightRef) {
            return
        }
        if (leftTaps.size != 64) {
            lastRoomPhaseLeftRef = leftTaps
            lastRoomPhaseRightRef = rightTaps
            roomPhaseCachedValid = false
            if (hasRoomPhaseFir) {
                hasRoomPhaseFir = false
                roomPhaseAsym = false
                roomPhaseBufL.fill(0.0)
                roomPhaseBufR.fill(0.0)
                roomPhaseW = 0
            }
            return
        }
        val useR = if (rightTaps.size == 64) rightTaps else leftTaps
        if (roomPhaseCachedValid && hasRoomPhaseFir) {
            var same = true
            for (i in 0 until 64) {
                if (leftTaps[i] != cachedRawRoomPhaseL[i] || useR[i] != cachedRawRoomPhaseR[i]) {
                    same = false
                    break
                }
            }
            if (same) {
                lastRoomPhaseLeftRef = leftTaps
                lastRoomPhaseRightRef = rightTaps
                return
            }
        }
        var eL = 0.0
        var eR = 0.0
        for (i in 0 until 64) {
            val l = leftTaps[i].toDouble()
            val r = useR[i].toDouble()
            if (!l.isFinite() || !r.isFinite() || abs(l) > 2.0 || abs(r) > 2.0) {
                hasRoomPhaseFir = false
                roomPhaseCachedValid = false
                lastRoomPhaseLeftRef = leftTaps
                lastRoomPhaseRightRef = rightTaps
                return
            }
            eL += l * l
            eR += r * r
        }
        if (eL < 0.25 || eL > 4.0 || eR < 0.25 || eR > 4.0) {
            hasRoomPhaseFir = false
            roomPhaseCachedValid = false
            lastRoomPhaseLeftRef = leftTaps
            lastRoomPhaseRightRef = rightTaps
            return
        }
        val invL = 1.0 / sqrt(eL)
        val invR = 1.0 / sqrt(eR)
        var asym = false
        for (i in 0 until 64) {
            val rawL = leftTaps[i]
            val rawR = useR[i]
            cachedRawRoomPhaseL[i] = rawL
            cachedRawRoomPhaseR[i] = rawR
            val vL = rawL.toDouble() * invL
            val vR = rawR.toDouble() * invR
            roomPhaseFirL[i] = vL
            roomPhaseFirR[i] = vR
            if (abs(vL - vR) > 1e-4) asym = true
        }
        roomPhaseAsym = asym
        hasRoomPhaseFir = true
        roomPhaseCachedValid = true
        lastRoomPhaseLeftRef = leftTaps
        lastRoomPhaseRightRef = rightTaps
    }

    /** Configures physical placement boundary EQ (NEUTRAL = exact 0.00e+0 bypass). */
    fun configureSurfaceMode(mode: AuraSurfaceMode) {
        val resolved = if (mode == AuraSurfaceMode.AUTO) AuraSurfaceMode.NEUTRAL else mode
        if (resolved == configuredSurfaceMode) return
        configuredSurfaceMode = resolved
        applySurfaceModeCoefficients()
    }

    private fun applySurfaceModeCoefficients() {
        when (configuredSurfaceMode) {
            AuraSurfaceMode.NEUTRAL, AuraSurfaceMode.AUTO -> {
                surfaceBandCount = 0
                surfaceEq0.resetState()
                surfaceEq1.resetState()
                surfaceEq2.resetState()
            }
            AuraSurfaceMode.TABLE -> {
                surfaceEq0.setPeakingAnalogMatched(sampleRateHz, 240.0, 1.4, -1.8)
                surfaceEq1.setPeakingAnalogMatched(sampleRateHz, 1450.0, 1.3, -0.6)
                surfaceEq2.resetState()
                surfaceBandCount = 2
            }
            AuraSurfaceMode.BED_SOFA -> {
                surfaceEq0.setPeakingAnalogMatched(sampleRateHz, 220.0, 1.2, -0.8)
                surfaceEq1.setPeakingAnalogMatched(sampleRateHz, 4200.0, 1.0, +0.6)
                surfaceEq2.setPeakingAnalogMatched(sampleRateHz, 8500.0, 0.9, +0.8)
                surfaceBandCount = 3
            }
            AuraSurfaceMode.HANDHELD -> {
                surfaceEq0.setPeakingAnalogMatched(sampleRateHz, 180.0, 1.2, -1.2)
                surfaceEq1.setPeakingAnalogMatched(sampleRateHz, 5200.0, 1.0, +0.4)
                surfaceEq2.resetState()
                surfaceBandCount = 2
            }
        }
    }

    private fun applyRoomEqCoefficients() {
        val is9 = activeRoomEqCount == 9
        val freqs = if (is9) {
            AcousticRoomCalibrator.ROOM_EQ_CENTERS_HZ_9
        } else {
            AcousticRoomCalibrator.ROOM_EQ_CENTERS_HZ
        }
        val q = if (is9) 1.45 else 1.15
        for (i in 0 until activeRoomEqCount) {
            roomEqLeft[i].setPeakingAnalogMatched(sampleRateHz, freqs[i], q, configuredRoomEqLeftDb[i])
            roomEqRight[i].setPeakingAnalogMatched(sampleRateHz, freqs[i], q, configuredRoomEqRightDb[i])
        }
        for (i in activeRoomEqCount until 9) {
            roomEqLeft[i].resetState()
            roomEqRight[i].resetState()
        }
        roomEqDirty = false
    }

    /** Tracks original dry input crest factor BEFORE stages run so Limiter has live dynamic headroom margin. */
    fun trackDryInput(rawL: Double, rawR: Double, frame: DspFrame) {
        val dryInAbs = max(abs(rawL), abs(rawR))
        val dryInPwr = 0.5 * (rawL * rawL + rawR * rawR)
        val newPeak = dryInAbs > inPkFast || dryInAbs > phrasePkFast
        inPkFast = if (dryInAbs > inPkFast) dryInAbs else inPkFast + pkDecayAlpha * (dryInAbs - inPkFast)
        inPwrSlow += slowAlpha * (dryInPwr - inPwrSlow)
        phrasePkFast = if (dryInAbs > phrasePkFast) dryInAbs else phrasePkFast + phrasePkDecayAlpha * (dryInAbs - phrasePkFast)
        phrasePwrSlow += phraseSlowAlpha * (dryInPwr - phrasePwrSlow)
        if ((dryDecimCnt++ and 15) == 0 || newPeak) {
            frame.inCrestDbLive = 20.0 * log10((inPkFast / sqrt(inPwrSlow + 1e-12)).coerceIn(1.0, 24.0))
            frame.phraseCrestDbLive = 20.0 * log10((phrasePkFast / sqrt(phrasePwrSlow + 1e-12)).coerceIn(1.0, 24.0))
        }
    }

    override fun process(frame: DspFrame) {
        val l7 = DspTuning.L7_HeadroomAndFatigue
        val l6 = DspTuning.L6_Bs1770Match
        val headroom = l7.HEADROOM_PRE_GAIN
        val dirL = (frame.midOut + frame.sideBase) * headroom
        val dirR = (frame.midOut - frame.sideBase) * headroom
        val addLowL = frame.subTotalL * headroom
        val addLowR = frame.subTotalR * headroom
        val xtcL = if (frame.xtcAddL != 0.0 || frame.xtcAddR != 0.0) frame.xtcAddL else frame.xtcAdd
        val xtcR = if (frame.xtcAddL != 0.0 || frame.xtcAddR != 0.0) frame.xtcAddR else -frame.xtcAdd
        val geoL = (frame.extraSide + xtcL + frame.rL + frame.rearSigL + frame.hrtfAddL) * headroom
        val geoR = (-frame.extraSide + xtcR + frame.rR + frame.rearSigR + frame.hrtfAddR) * headroom
        val fdnL = frame.fdnSigL * headroom
        val fdnR = frame.fdnSigR * headroom
        val addMidL = geoL + fdnL
        val addMidR = geoR + fdnR
        val addHighL = frame.domeSigL * headroom
        val addHighR = frame.domeSigR * headroom
        val addL = addLowL + addMidL + addHighL
        val addR = addLowR + addMidR + addHighR

        var outL: Double
        var outR: Double

        if (frame.isNextOrCustom) {
            // 3-band LR4 sidechain headroom detector (<200 Hz, 200 Hz–4 kHz, >4 kHz):
            // Reduces added stems FIRST before touching direct signal so original transient attack stays intact.
            dirLr4.process(dirL, dirR)
            addLr4.process(addL, addR)

            // Scale per-band headroom ceiling inversely with original source crest factor and align to -1.0 dBTP:
            val baseCeil = (TRUE_PEAK_CEIL * 0.985) / frame.abGainLinSm.coerceAtLeast(0.5)
            val dynMargin = smoothStep(11.0, 16.5, frame.inCrestDbLive)
            val climaxMarginPre = smoothStep(16.8, 18.8, frame.inCrestDbLive)
            val climaxTgt = max(smoothStep(1.05, 1.35, frame.impactBoost), frame.sceneCrescendo)
            climaxBonusSm += (if (climaxTgt > climaxBonusSm) climaxAtkAlpha else climaxRelAlpha) * (climaxTgt - climaxBonusSm)
            val climaxBandEase = 1.0 + l7.CLIMAX_HEADROOM_BONUS * climaxBonusSm * (1.0 - climaxMarginPre)
            val ceilLow = baseCeil * (0.82 - 0.16 * dynMargin)
            val ceilMid = baseCeil * (0.90 - 0.12 * dynMargin) * climaxBandEase
            val ceilHigh = baseCeil * (0.86 - 0.12 * dynMargin) * climaxBandEase

            val tgtLow = computeGainShare(dirLr4.lowL, dirLr4.lowR, addLr4.lowL, addLr4.lowR, ceilLow)
            val tgtMid = computeGainShare(dirLr4.midL, dirLr4.midR, addLr4.midL, addLr4.midR, ceilMid)
            val tgtHigh = computeGainShare(dirLr4.highL, dirLr4.highR, addLr4.highL, addLr4.highR, ceilHigh)

            shareLowSm += (if (tgtLow < shareLowSm) shareAtk else shareRel) * (tgtLow - shareLowSm)
            shareMidSm += (if (tgtMid < shareMidSm) shareAtk else shareRel) * (tgtMid - shareMidSm)
            shareHighSm += (if (tgtHigh < shareHighSm) shareAtk else shareRel) * (tgtHigh - shareHighSm)

            // Absorb remaining broadband peak excess in added low stem FIRST, then added mid/high, before final True-Peak limiter
            val bbCeil = baseCeil * (1.0 - 0.06 * dynMargin)
            val nonLowL = dirL + shareMidSm * addMidL + shareHighSm * addHighL
            val nonLowR = dirR + shareMidSm * addMidR + shareHighSm * addHighR
            val lowTgt = computeGainShare(nonLowL, nonLowR, shareLowSm * addLowL, shareLowSm * addLowR, bbCeil * 0.94)
            lowTrimSm += (if (lowTgt < lowTrimSm) shareAtk else shareRel * 0.68) * (lowTgt - lowTrimSm)

            val ambCandL = shareMidSm * addMidL + shareHighSm * addHighL
            val ambCandR = shareMidSm * addMidR + shareHighSm * addHighR
            val dirPwrInst = 0.5 * (dirL * dirL + dirR * dirR)
            val ambPwrInst = 0.5 * (ambCandL * ambCandL + ambCandR * ambCandR)
            dirPwrSlow += slowAlpha * (dirPwrInst - dirPwrSlow)
            ambPwrSlow += slowAlpha * (ambPwrInst - ambPwrSlow)

            val climaxMargin = smoothStep(16.8, 18.8, frame.inCrestDbLive)
            val crestReserve = if (climaxMargin > 0.01 && ambPwrSlow > 1e-12) {
                val maxAmbGain = sqrt((0.018 * dirPwrSlow) / (ambPwrSlow + 1e-18)).coerceIn(0.09, 1.0)
                1.0 - climaxMargin * (1.0 - maxAmbGain)
            } else {
                1.0
            }
            crestGuardSm += (if (crestReserve < crestGuardSm) shareAtk else crestRel) * (crestReserve - crestGuardSm)

            // During extreme cinema climaxes (>16.8 dB crest), ease sustained added sub-bass tail gently while keeping visceral punch
            val lowCrestReserve = 1.0 - 0.64 * climaxMargin
            val lowCandL = (shareLowSm * lowTrimSm * lowCrestReserve) * addLowL
            val lowCandR = (shareLowSm * lowTrimSm * lowCrestReserve) * addLowR
            val geoCandL = crestGuardSm * shareMidSm * geoL
            val geoCandR = crestGuardSm * shareMidSm * geoR
            val ambCandBaseL = crestGuardSm * (shareMidSm * fdnL + shareHighSm * addHighL)
            val ambCandBaseR = crestGuardSm * (shareMidSm * fdnR + shareHighSm * addHighR)
            // 2-stage hierarchical Gain-Sharing on non-low headroom: duck diffuse background (FDN + Dome, floor 0.08) FIRST
            // so geometry (XTC + ER + Rear, floor 0.24) stays locked and <105 Hz sub overloads never pump >4 kHz air
            val dirNonLowL = dirLr4.midL + dirLr4.highL
            val dirNonLowR = dirLr4.midR + dirLr4.highR
            val ambTgt = computeGainShare(dirNonLowL + geoCandL, dirNonLowR + geoCandR, ambCandBaseL, ambCandBaseR, bbCeil * 0.96).coerceIn(0.08, 1.0)
            shareAmbSm += (if (ambTgt < shareAmbSm) shareAtk else shareRel) * (ambTgt - shareAmbSm)
            val geoTgt = computeGainShare(dirNonLowL + shareAmbSm * ambCandBaseL, dirNonLowR + shareAmbSm * ambCandBaseR, geoCandL, geoCandR, bbCeil).coerceIn(0.24, 1.0)
            shareGeoSm += (if (geoTgt < shareGeoSm) shareAtk else shareRel) * (geoTgt - shareGeoSm)
            val candAddL = lowCandL + shareGeoSm * geoCandL + shareAmbSm * ambCandBaseL
            val candAddR = lowCandR + shareGeoSm * geoCandR + shareAmbSm * ambCandBaseR
            val bbShare = computeGainShare(dirL, dirR, candAddL, candAddR, bbCeil)
            bbShareSm += (if (bbShare < bbShareSm) shareAtk else shareRel) * (bbShare - bbShareSm)

            outL = (dirL + bbShareSm * candAddL) * frame.lookOutGainLinSm
            outR = (dirR + bbShareSm * candAddR) * frame.lookOutGainLinSm
        } else {
            shareLowSm = 1.0; shareMidSm = 1.0; shareHighSm = 1.0; lowTrimSm = 1.0; crestGuardSm = 1.0; shareAmbSm = 1.0; shareGeoSm = 1.0; bbShareSm = 1.0; climaxBonusSm = 0.0
            outL = (dirL + addL) * frame.lookOutGainLinSm
            outR = (dirR + addR) * frame.lookOutGainLinSm
        }

        // Headphone-only natural 7.6 kHz pinna elevation notch
        if (frame.hrtfActive) {
            outL = hrtfPinnaNotch.processL(outL)
            outR = hrtfPinnaNotch.processR(outR)
        }

        // Active DeviceProfile Speaker Acoustic Calibration (Tab S8 Ultra / Generic Tablet, bypassed on headphones & refs)
        if (frame.deviceEqMixSm > 1e-4) {
            // SmartAmp excursion + 2nd-order X(s) (148 Hz, Q=0.85) + slow voice-coil thermal protector:
            // On TAB_S8_ULTRA active, ONE sliding 2-pole ZDF/TPT HPF (58 -> 92 Hz, Q=0.7071) replaces static devHpf + s8uSubCut.
            val s8uActive = frame.isNextOrCustom && !frame.isExternalEffective &&
                frame.deviceProfile === DeviceProfileSpec.TAB_S8_ULTRA && frame.smartAmpVolDrive > 0.0
            s8uActiveLast = s8uActive
            var sL: Double
            var sR: Double
            if (s8uActive) {
                s8uSubLpL += s8uSubLpA * (outL - s8uSubLpL)
                s8uSubLpR += s8uSubLpA * (outR - s8uSubLpR)
                val s8uSubA = max(abs(s8uSubLpL), abs(s8uSubLpR))
                s8uSubEnv += (if (s8uSubA > s8uSubEnv) excAtk else excRel) * (s8uSubA - s8uSubEnv)
                val xDisp = s8uExc2.process(0.5 * (outL + outR))
                val xDispA = abs(xDisp)
                s8uXDispEnv += (if (xDispA > s8uXDispEnv) excAtk else excRel) * (xDispA - s8uXDispEnv)
                val coilPwr = max(s8uSubEnv * s8uSubEnv, 0.70 * s8uXDispEnv * s8uXDispEnv) *
                    frame.smartAmpVolDrive * frame.smartAmpVolDrive
                s8uCoilTemp += (if (coilPwr > s8uCoilTemp) s8uCoilHeatA else s8uCoilCoolA) * (coilPwr - s8uCoilTemp)
                val subDrive = smoothStep(0.11, 0.28, s8uSubEnv)
                val xDispAssist = 0.45 * smoothStep(0.22, 0.50, s8uXDispEnv) * smoothStep(0.04, 0.16, s8uSubEnv)
                val coilAssist = 0.35 * smoothStep(0.045, 0.16, s8uCoilTemp) * smoothStep(0.04, 0.16, s8uSubEnv)
                val slideAmt = min(1.0, (subDrive + xDispAssist + coilAssist) * frame.smartAmpVolDrive)
                val tgtHpHz = 58.0 + 34.0 * slideAmt
                s8uSlideHpHz += (if (tgtHpHz > s8uSlideHpHz) s8uSlideHpAtk else s8uSlideHpRel) * (tgtHpHz - s8uSlideHpHz)
                s8uSlideHp.setCutoff(sampleRateHz, s8uSlideHpHz, 0.7071067811865476)
                sL = s8uSlideHp.processL(outL)
                sR = s8uSlideHp.processR(outR)
            } else {
                if (s8uSubEnv != 0.0 || s8uXDispEnv != 0.0 || s8uCoilTemp != 0.0 || s8uSubLpL != 0.0 || s8uSubLpR != 0.0 || s8uSlideHpHz != 58.0) {
                    s8uSubLpL = 0.0; s8uSubLpR = 0.0; s8uSubEnv = 0.0
                    s8uExc2.resetState(); s8uXDispEnv = 0.0; s8uCoilTemp = 0.0
                    s8uSlideHpHz = 58.0; s8uSlideHp.setCutoff(sampleRateHz, 58.0, 0.7071067811865476); s8uSlideHp.resetState()
                }
                sL = devHpf.processL(outL)
                sR = devHpf.processR(outR)
            }
            sL = devLowPunch.processL(sL)
            sR = devLowPunch.processR(sR)
            sL = devWarmMid.processL(sL)
            sR = devWarmMid.processR(sR)
            sL = devAirLift.processL(sL)
            sR = devAirLift.processR(sR)
            outL += frame.deviceEqMixSm * (sL - outL)
            outR += frame.deviceEqMixSm * (sR - outR)
        } else {
            s8uActiveLast = false
            if (s8uSubEnv != 0.0 || s8uXDispEnv != 0.0 || s8uCoilTemp != 0.0 || s8uSubLpL != 0.0 || s8uSubLpR != 0.0 || s8uSlideHpHz != 58.0) {
                s8uSubLpL = 0.0; s8uSubLpR = 0.0; s8uSubEnv = 0.0
                s8uExc2.resetState(); s8uXDispEnv = 0.0; s8uCoilTemp = 0.0
                s8uSlideHpHz = 58.0; s8uSlideHp.setCutoff(sampleRateHz, 58.0, 0.7071067811865476); s8uSlideHp.resetState()
            }
        }

        // Up to 9-band Asymmetric L/R Room Auto-EQ + L/R trim + micro-delay + 64-tap Mixed-Phase FIR (speakers-only)
        tmpOutL = outL
        tmpOutR = outR
        if (frame.roomEqMixSm > 1e-4 && (hasNonZeroRoomEq || hasRoomPhaseFir) && !frame.isExternalEffective) {
            applyRoomEqAndPhaseFir(frame)
            outL = tmpOutL
            outR = tmpOutR
        } else if (roomEqWasActive) {
            resetRoomEqState()
        }

        // Physical surface boundary EQ (Next/Custom built-in speakers only; exact 0.00e+0 bypass on NEUTRAL/headphones/V66/CURRENT)
        if (frame.isNextOrCustom && !frame.isExternalEffective && surfaceBandCount > 0) {
            surfaceEqWasActive = true
            outL = surfaceEq0.processL(outL)
            outR = surfaceEq0.processR(outR)
            if (surfaceBandCount >= 2) {
                outL = surfaceEq1.processL(outL)
                outR = surfaceEq1.processR(outR)
            }
            if (surfaceBandCount >= 3) {
                outL = surfaceEq2.processL(outL)
                outR = surfaceEq2.processR(outR)
            }
        } else if (surfaceEqWasActive) {
            surfaceEq0.resetState()
            surfaceEq1.resetState()
            surfaceEq2.resetState()
            surfaceEqWasActive = false
        }

        // [LOOP 7] Long-Duration Ear-Fatigue Shield Suite (extracted to keep process() compact for JVM/ART JIT)
        tmpOutL = outL
        tmpOutR = outR
        applyFatigueShield(frame)

        // [LOOP 6] BS.1770-4 K-Weighting + DC Blocker + 1.50 ms Lookahead 4x True-Peak Limiter
        applyBs1770AndLookahead(frame)
    }

    private fun resetRoomEqState() {
        for (i in 0 until 9) {
            roomEqLeft[i].resetState()
            roomEqRight[i].resetState()
        }
        roomDelayBufL.fill(0.0)
        roomDelayBufR.fill(0.0)
        roomDelayW = 0
        roomPhaseBufL.fill(0.0)
        roomPhaseBufR.fill(0.0)
        roomPhaseW = 0
        roomEqWasActive = false
    }

    private fun applyRoomEqAndPhaseFir(frame: DspFrame) {
        roomEqWasActive = true
        var rEqL = tmpOutL
        var rEqR = tmpOutR
        if (hasNonZeroRoomEq) {
            for (i in 0 until activeRoomEqCount) {
                if (abs(configuredRoomEqLeftDb[i]) > 0.03) {
                    rEqL = roomEqLeft[i].process(rEqL)
                }
                if (abs(configuredRoomEqRightDb[i]) > 0.03) {
                    rEqR = roomEqRight[i].process(rEqR)
                }
            }
            rEqL *= roomGainTrimL
            rEqR *= roomGainTrimR
            if (roomDelaySamplesL > 0 || roomDelaySamplesR > 0) {
                roomDelayBufL[roomDelayW] = rEqL
                roomDelayBufR[roomDelayW] = rEqR
                if (roomDelaySamplesL > 0) rEqL = roomDelayBufL[(roomDelayW - roomDelaySamplesL) and 255]
                if (roomDelaySamplesR > 0) rEqR = roomDelayBufR[(roomDelayW - roomDelaySamplesR) and 255]
                roomDelayW = (roomDelayW + 1) and 255
            }
        }
        if (hasRoomPhaseFir) {
            val pw = roomPhaseW
            val bufL = roomPhaseBufL
            val bufR = roomPhaseBufR
            bufL[pw] = rEqL; bufL[pw + 64] = rEqL
            bufR[pw] = rEqR; bufR[pw + 64] = rEqR
            val base = pw + 64
            val firL = roomPhaseFirL
            var accL0 = 0.0; var accL1 = 0.0
            var accR0 = 0.0; var accR1 = 0.0
            if (roomPhaseAsym) {
                val firR = roomPhaseFirR
                var k = 0
                while (k < 64) {
                    val b = base - k
                    accL0 += firL[k] * bufL[b] + firL[k + 1] * bufL[b - 1]
                    accL1 += firL[k + 2] * bufL[b - 2] + firL[k + 3] * bufL[b - 3]
                    accR0 += firR[k] * bufR[b] + firR[k + 1] * bufR[b - 1]
                    accR1 += firR[k + 2] * bufR[b - 2] + firR[k + 3] * bufR[b - 3]
                    k += 4
                }
            } else {
                var k = 0
                while (k < 64) {
                    val b = base - k
                    val t0 = firL[k]; val t1 = firL[k + 1]; val t2 = firL[k + 2]; val t3 = firL[k + 3]
                    accL0 += t0 * bufL[b] + t1 * bufL[b - 1]
                    accL1 += t2 * bufL[b - 2] + t3 * bufL[b - 3]
                    accR0 += t0 * bufR[b] + t1 * bufR[b - 1]
                    accR1 += t2 * bufR[b - 2] + t3 * bufR[b - 3]
                    k += 4
                }
            }
            roomPhaseW = (pw + 1) and 63
            rEqL = accL0 + accL1
            rEqR = accR0 + accR1
        }
        tmpOutL += frame.roomEqMixSm * (rEqL - tmpOutL)
        tmpOutR += frame.roomEqMixSm * (rEqR - tmpOutR)
    }

    private fun applyFatigueShield(frame: DspFrame) {
        val l7 = DspTuning.L7_HeadroomAndFatigue
        var outL = tmpOutL
        var outR = tmpOutR
        // Strict cumulative 2.5-7 kHz attenuation budget: <= -4.0 dB (0.369) on speakers, <= -3.0 dB (0.292) on headphones.
        if (frame.isNextOrCustom) {
            val bL = biteBand.processL(outL)
            val bR = biteBand.processR(outR)
            val mRefL = biteMidRef.processL(outL)
            val mRefR = biteMidRef.processR(outR)
            val bAbs = if (!frame.isExternalEffective) {
                max(abs(0.5 * (bL + bR)), 0.45 * max(abs(bL), abs(bR)))
            } else {
                max(abs(bL), abs(bR))
            }
            val mRefAbsL = abs(mRefL)
            val mRefAbsR = abs(mRefR)
            val mRefAbs = max(mRefAbsL, mRefAbsR)
            biteEnv += (if (bAbs > biteEnv) biteAtk else biteRel) * (bAbs - biteEnv)
            biteMidEnv += (if (mRefAbs > biteMidEnv) biteAtk else biteRel) * (mRefAbs - biteMidEnv)
            biteMidEnvL += (if (mRefAbsL > biteMidEnvL) biteAtk else biteRel) * (mRefAbsL - biteMidEnvL)
            biteMidEnvR += (if (mRefAbsR > biteMidEnvR) biteAtk else biteRel) * (mRefAbsR - biteMidEnvR)
            val biteRatio = biteEnv / (biteMidEnv + 0.008)
            val biteTgt = l7.BITE_MAX_CUT *
                smoothStep(0.65, 1.25, biteRatio) *
                smoothStep(0.075, 0.18, biteEnv)
            biteCutSm += (if (biteTgt > biteCutSm) biteAtk else biteRel) * (biteTgt - biteCutSm)

            val doseExc = max(fatigueSlowEnv, max(fatigueHpSlowEnv, biteEnv * 0.90))
            val doseTgt = smoothStep(l7.DOSE_REF_LIN, l7.DOSE_REF_LIN * 2.4, doseExc)
            fatigueDose += (if (doseTgt > fatigueDose) doseUpAlpha else doseDownAlpha) * (doseTgt - fatigueDose)
            val fusedDose = (fatigueDose + 0.35 * frame.sfHarshAssist).coerceIn(0.0, 1.0)
            val doseThreshScale = 1.0 - l7.DOSE_MAX_THRESH_SHIFT * fusedDose
            val harshAssistScale = 1.0 - DspTuning.L8_StreamAdapt.HARSH_THR_DROP_MAX * frame.sfHarshAssist
            val rawDoseCut = l7.DOSE_MAX_TILT_CUT * fusedDose

            if (!frame.isExternalEffective) {
                excLpL += excLpA * (outL - excLpL)
                excLpR += excLpA * (outR - excLpR)
                val excAbs = max(abs(excLpL), abs(excLpR))
                excEnv += (if (excAbs > excEnv) excAtk else excRel) * (excAbs - excEnv)
                val s8uExcScale = if (s8uActiveLast) (1.0 - smoothStep(60.0, 78.0, s8uSlideHpHz)) else 1.0
                val excTrim = l7.EXC_GUARD_MAX_TRIM * smoothStep(l7.EXC_GUARD_LO, l7.EXC_GUARD_HI, excEnv) * s8uExcScale
                if (excTrim > 1e-4) {
                    outL -= excTrim * excLpL
                    outR -= excTrim * excLpR
                }

                val fL = fatigueBand.processL(outL)
                val fR = fatigueBand.processR(outR)
                val fMid = 0.5 * (fL + fR)
                val fAbs = max(abs(fMid), 0.72 * max(abs(fL), abs(fR)))
                fatigueFastEnv += (if (fAbs > fatigueFastEnv) fatigueFastAtk else fatigueFastRel) * (fAbs - fatigueFastEnv)
                fatigueSlowEnv += (if (fAbs > fatigueSlowEnv) fatigueSlowAtk else fatigueSlowRel) * (fAbs - fatigueSlowEnv)
                val fatigueDriver = max(fatigueFastEnv * 0.56, fatigueSlowEnv * 1.28)
                val shieldTgt = l7.FATIGUE_MAX_CUT *
                    smoothStep(
                        l7.FATIGUE_DRIVER_LO * doseThreshScale * harshAssistScale,
                        l7.FATIGUE_DRIVER_HI * doseThreshScale * harshAssistScale,
                        fatigueDriver,
                    )
                fatigueShieldSm += (if (shieldTgt > fatigueShieldSm) fatigueFastAtk else fatigueFastRel) * (shieldTgt - fatigueShieldSm)

                val l5 = DspTuning.L5_SideAndSpatial
                val dL = deboxBand.processL(outL)
                val dR = deboxBand.processR(outR)
                val dbL = deboxBodyBand.processL(outL)
                val dbR = deboxBodyBand.processR(outR)
                val dAbs = max(abs(0.5 * (dL + dR)), 0.72 * max(abs(dL), abs(dR)))
                val dbAbs = max(abs(0.5 * (dbL + dbR)), 0.72 * max(abs(dbL), abs(dbR)))
                deboxEnv += (if (dAbs > deboxEnv) deboxAtk else deboxRel) * (dAbs - deboxEnv)
                deboxBodyEnv += (if (dbAbs > deboxBodyEnv) deboxAtk else deboxRel) * (dbAbs - deboxBodyEnv)
                val deboxRatio = deboxEnv / (deboxBodyEnv + 0.006)
                val deboxSpeechEase = 1.0 - 0.65 * frame.vocGateSmooth * (1.0 - smoothStep(0.14, 0.28, deboxEnv))
                val deboxTgt = l5.DEBOX_MAX_CUT *
                    deboxSpeechEase *
                    smoothStep(l5.DEBOX_RATIO_LO, l5.DEBOX_RATIO_HI, deboxRatio) *
                    smoothStep(0.035, 0.095, deboxEnv)
                deboxCutSm += (if (deboxTgt > deboxCutSm) deboxAtk else deboxRel) * (deboxTgt - deboxCutSm)

                val cumSpkRaw = fatigueShieldSm + biteCutSm + rawDoseCut + 0.55 * deboxCutSm
                val spkBudgetScale = if (cumSpkRaw > l7.MAX_CUMULATIVE_FATIGUE_CUT_SPK) {
                    l7.MAX_CUMULATIVE_FATIGUE_CUT_SPK / cumSpkRaw
                } else {
                    1.0
                }
                val effFatSpk = fatigueShieldSm * spkBudgetScale
                val effBiteSpk = biteCutSm * spkBudgetScale
                val effDoseSpk = rawDoseCut * spkBudgetScale
                val effDeboxSpk = deboxCutSm * spkBudgetScale
                if (effFatSpk > 1e-4) {
                    outL -= effFatSpk * fL
                    outR -= effFatSpk * fR
                }
                if (effBiteSpk > 1e-4) {
                    outL -= effBiteSpk * bL
                    outR -= effBiteSpk * bR
                }
                if (effDeboxSpk > 1e-4) {
                    outL -= effDeboxSpk * dL
                    outR -= effDeboxSpk * dR
                }

                doseTiltLpL += doseTiltLpA * (outL - doseTiltLpL)
                doseTiltLpR += doseTiltLpA * (outR - doseTiltLpR)
                if (effDoseSpk > 1e-4) {
                    outL -= effDoseSpk * (outL - doseTiltLpL)
                    outR -= effDoseSpk * (outR - doseTiltLpR)
                }

                val airTgt = l7.CALM_AIR_MAX_MIX * frame.quietFloorGate * (1.0 - smoothStep(0.03, 0.18, effFatSpk)) * (1.0 - 0.65 * fatigueDose)
                calmAirMixSm += fatigueFastRel * (airTgt - calmAirMixSm)
                val airL = calmAirBand.processL(outL)
                val airR = calmAirBand.processR(outR)
                if (calmAirMixSm > 1e-4) {
                    outL += calmAirMixSm * (airL - outL)
                    outR += calmAirMixSm * (airR - outR)
                }
                fatigueHpFastEnv *= 0.98; fatigueHpSlowEnv *= 0.98; fatigueHpShieldSm *= 0.98
                deessEnvL *= 0.98; deessEnvR *= 0.98; deessDuckL *= 0.98; deessDuckR *= 0.98
            } else {
                val hpL = fatigueHpBand.processL(outL)
                val hpR = fatigueHpBand.processR(outR)
                val hpAbs = max(abs(hpL), abs(hpR))
                fatigueHpFastEnv += (if (hpAbs > fatigueHpFastEnv) fatigueFastAtk else fatigueFastRel) * (hpAbs - fatigueHpFastEnv)
                fatigueHpSlowEnv += (if (hpAbs > fatigueHpSlowEnv) fatigueSlowAtk else fatigueSlowRel) * (hpAbs - fatigueHpSlowEnv)
                val hpDriver = max(fatigueHpFastEnv * 0.56, fatigueHpSlowEnv * 1.24)
                val hpTgt = l7.FATIGUE_HP_MAX_CUT *
                    smoothStep(
                        l7.FATIGUE_HP_DRIVER_LO * doseThreshScale * harshAssistScale,
                        l7.FATIGUE_HP_DRIVER_HI * doseThreshScale * harshAssistScale,
                        hpDriver,
                    )
                fatigueHpShieldSm += (if (hpTgt > fatigueHpShieldSm) fatigueFastAtk else fatigueFastRel) * (hpTgt - fatigueHpShieldSm)

                val sL = deessHpL.process(outL)
                val sR = deessHpR.process(outR)
                val asL = abs(sL); val asR = abs(sR)
                deessEnvL += (if (asL > deessEnvL) deessAtk else deessRel) * (asL - deessEnvL)
                deessEnvR += (if (asR > deessEnvR) deessAtk else deessRel) * (asR - deessEnvR)
                val dTgtL = l7.DEESS_HP_MAX_CUT *
                    smoothStep(0.45, 0.95, deessEnvL / (biteMidEnvL + 0.006)) *
                    smoothStep(0.014, 0.048, deessEnvL)
                val dTgtR = l7.DEESS_HP_MAX_CUT *
                    smoothStep(0.45, 0.95, deessEnvR / (biteMidEnvR + 0.006)) *
                    smoothStep(0.014, 0.048, deessEnvR)
                deessDuckL += (if (dTgtL > deessDuckL) deessAtk else deessRel) * (dTgtL - deessDuckL)
                deessDuckR += (if (dTgtR > deessDuckR) deessAtk else deessRel) * (dTgtR - deessDuckR)

                val cumHpL = fatigueHpShieldSm + biteCutSm + deessDuckL + rawDoseCut
                val cumHpR = fatigueHpShieldSm + biteCutSm + deessDuckR + rawDoseCut
                val hpBdgL = if (cumHpL > l7.MAX_CUMULATIVE_FATIGUE_CUT_HP) l7.MAX_CUMULATIVE_FATIGUE_CUT_HP / cumHpL else 1.0
                val hpBdgR = if (cumHpR > l7.MAX_CUMULATIVE_FATIGUE_CUT_HP) l7.MAX_CUMULATIVE_FATIGUE_CUT_HP / cumHpR else 1.0
                val effFatHpL = fatigueHpShieldSm * hpBdgL
                val effFatHpR = fatigueHpShieldSm * hpBdgR
                val effBiteHpL = biteCutSm * hpBdgL
                val effBiteHpR = biteCutSm * hpBdgR
                val effDeessL = deessDuckL * hpBdgL
                val effDeessR = deessDuckR * hpBdgR
                val effDoseHpL = rawDoseCut * hpBdgL
                val effDoseHpR = rawDoseCut * hpBdgR
                if (effFatHpL > 1e-4) outL -= effFatHpL * hpL
                if (effFatHpR > 1e-4) outR -= effFatHpR * hpR
                if (effBiteHpL > 1e-4) outL -= effBiteHpL * bL
                if (effBiteHpR > 1e-4) outR -= effBiteHpR * bR
                if (effDeessL > 1e-4) outL -= effDeessL * sL
                if (effDeessR > 1e-4) outR -= effDeessR * sR

                doseTiltLpL += doseTiltLpA * (outL - doseTiltLpL)
                doseTiltLpR += doseTiltLpA * (outR - doseTiltLpR)
                if (effDoseHpL > 1e-4) outL -= effDoseHpL * (outL - doseTiltLpL)
                if (effDoseHpR > 1e-4) outR -= effDoseHpR * (outR - doseTiltLpR)

                excLpL *= 0.98; excLpR *= 0.98; excEnv *= 0.98
                deboxEnv *= 0.98; deboxBodyEnv *= 0.98; deboxCutSm *= 0.98
                fatigueFastEnv *= 0.98; fatigueSlowEnv *= 0.98; fatigueShieldSm *= 0.98
                calmAirMixSm *= 0.98
            }
        } else {
            excLpL *= 0.98; excLpR *= 0.98; excEnv *= 0.98
            deboxEnv *= 0.98; deboxBodyEnv *= 0.98; deboxCutSm *= 0.98
            fatigueFastEnv *= 0.98; fatigueSlowEnv *= 0.98; fatigueShieldSm *= 0.98
            fatigueHpFastEnv *= 0.98; fatigueHpSlowEnv *= 0.98; fatigueHpShieldSm *= 0.98
            biteEnv *= 0.98; biteMidEnv *= 0.98; biteCutSm *= 0.98
            biteMidEnvL *= 0.98; biteMidEnvR *= 0.98
            deessEnvL *= 0.98; deessEnvR *= 0.98; deessDuckL *= 0.98; deessDuckR *= 0.98
            fatigueDose *= 0.995
            calmAirMixSm *= 0.98
            if (calmAirMixSm > 1e-4) {
                val airL = calmAirBand.processL(outL)
                val airR = calmAirBand.processR(outR)
                outL += calmAirMixSm * (airL - outL)
                outR += calmAirMixSm * (airR - outR)
            }
        }
        tmpOutL = outL
        tmpOutR = outR
    }

    private fun applyBs1770AndLookahead(frame: DspFrame) {
        val l6 = DspTuning.L6_Bs1770Match
        var outL = tmpOutL
        var outR = tmpOutR
        // [LOOP 6] BS.1770-4 K-Weighted energy integration (gated strictly on active Next/Custom A/B match)
        if (frame.isNextOrCustom && frame.abMatchEnabled) {
            kwActiveLast = true
            val refL = frame.refAlignedL * l6.REF_ALIGN_GAIN
            val refR = frame.refAlignedR * l6.REF_ALIGN_GAIN
            val kRefL = kwHpfRef.processL(kwShelfRef.processL(refL))
            val kRefR = kwHpfRef.processR(kwShelfRef.processR(refR))
            val kProcL = kwHpfProc.processL(kwShelfProc.processL(outL))
            val kProcR = kwHpfProc.processR(kwShelfProc.processR(outR))

            val refInstPower = 0.5 * (kRefL * kRefL + kRefR * kRefR)
            refInstPowerSmooth += refPwrAlpha * (refInstPower - refInstPowerSmooth)
            val vManComp = if (frame.vBassDelta > 0.0) {
                l6.VOC_MAN_PWR_COMP * frame.vBassDelta * frame.vocGateSmooth
            } else {
                0.0
            }
            val neuralDemaskComp = 0.05 * frame.stemVoiceMasking *
                frame.neuralVoiceRemix.coerceIn(0.0, 1.5) *
                (1.0 - 0.85 * frame.musicPureScore)
            val presPwrComp = 0.04 * frame.activeVocPresDb.coerceIn(0.0, 3.0) *
                frame.vocGateSmooth * (1.0 - 0.80 * frame.musicPureScore)
            val vAutoComp = (l6.VOC_AUTO_PWR_COMP + 0.14 * frame.softVocLiftDb) * frame.vocGateSmooth + presPwrComp + neuralDemaskComp
            val spComp = 0.015 * max(frame.sceneCrescendo, frame.stageBloom) *
                frame.immersionNorm.coerceIn(0.0, 1.0) * (1.0 - 0.50 * smoothStep(12.5, 16.5, frame.inCrestDbLive))
            val vBoostPwrComp = 1.0 / (1.0 + vManComp + vAutoComp + spComp)
            val procInstPower = 0.5 * (kProcL * kProcL + kProcR * kProcR) * vBoostPwrComp

            val modeIdx = frame.modeIdx
            val relGateThresh = max(1.0e-5, refKPowerByMode[modeIdx] * 0.10)
            if (frame.isBaselineLook && refInstPower > relGateThresh && procInstPower > 1.0e-5) {
                refKPowerByMode[modeIdx] += kIntAlpha * (refInstPower - refKPowerByMode[modeIdx])
                procKPowerByMode[modeIdx] += kIntAlpha * (procInstPower - procKPowerByMode[modeIdx])
            }
            val abDlgSig = max(
                frame.vocGateSmooth,
                0.72 * frame.stemVoice * (1.0 - 0.75 * frame.stemMusic) *
                    (1.0 - 0.85 * frame.musicPureScore) * frame.quietFloorGate *
                    smoothStep(0.15, 0.35, frame.centerPurityEnv),
            )
            if (frame.isBaselineLook &&
                abDlgSig >= 0.45 && frame.phraseCrestDbLive <= 15.0 &&
                frame.musicPureScore < 0.35 && frame.quietFloorGate > 0.20 &&
                refInstPower > 1.0e-5 && procInstPower > 1.0e-5
            ) {
                val dlgProcPwr = 0.5 * (kProcL * kProcL + kProcR * kProcR) /
                    (1.0 + vManComp + l6.VOC_AUTO_PWR_COMP * frame.vocGateSmooth + presPwrComp + 0.10 * frame.softVocLiftDb * frame.vocGateSmooth + neuralDemaskComp)
                dlgKPowerRef += dlgKAlpha * (refInstPower - dlgKPowerRef)
                dlgKPowerProc += dlgKAlpha * (dlgProcPwr - dlgKPowerProc)
                dlgActiveFrames++
            }
            outL *= frame.abGainLinSm
            outR *= frame.abGainLinSm
        } else if (kwActiveLast) {
            kwShelfRef.resetState(); kwHpfRef.resetState()
            kwShelfProc.resetState(); kwHpfProc.resetState()
            kwActiveLast = false
        }

        // Sample-rate-invariant 5.3 Hz DC blocker (exp(-2*PI*5.3/fs) -> 0.999306 @ 48 kHz, 0.999653 @ 96 kHz)
        var dcL = outL - dcPrevInL + dcPole * dcPrevOutL
        dcPrevInL = outL; dcPrevOutL = dcL
        var dcR = outR - dcPrevInR + dcPole * dcPrevOutR
        dcPrevInR = outR; dcPrevOutR = dcR

        if (frame.isNextOrCustom) {
            laBufL[laWrite] = dcL
            laBufR[laWrite] = dcR
            laRefL[laWrite] = frame.refAlignedL
            laRefR[laWrite] = frame.refAlignedR
            laTgtBuf[laWrite] = 1.0

            // True 4x oversampled 8-tap polyphase FIR True-Peak detection (bit-exact short-circuit when all 8 taps < 0.54)
            laHistL[laHistW] = dcL
            laHistR[laHistW] = dcR
            val instAbs = max(abs(dcL), abs(dcR))
            if (instAbs >= LA_TP_SAFE_SKIP) laTpHotCountdown = 8
            val inTp = if (laTpHotCountdown > 0) {
                laTpHotCountdown--
                val inTpL = evalTruePeak4x(laHistL, laHistW)
                val inTpR = evalTruePeak4x(laHistR, laHistW)
                max(max(inTpL, inTpR), instAbs)
            } else {
                instAbs
            }
            laHistW = (laHistW + 1) and 7
            val tpTgt = if (inTp > TRUE_PEAK_CEIL) TRUE_PEAK_CEIL / inTp else 1.0

            // Stamp target gain onto both bracketing samples of the 8-tap FIR center (n-3 and n-4) AND current sample
            val idx3 = (laWrite - 3) and laMask
            val idx4 = (laWrite - 4) and laMask
            if (tpTgt < laTgtBuf[idx3]) laTgtBuf[idx3] = tpTgt
            if (tpTgt < laTgtBuf[idx4]) laTgtBuf[idx4] = tpTgt
            laTgtBuf[laWrite] = tpTgt

            // Push (laSampleCounter, tpTgt) into O(1) monotonic min-deque covering the 1.50 ms lookahead window
            while (dqHead != dqTail) {
                val back = (dqTail - 1) and dqMask
                if (dqGain[back] >= tpTgt) dqTail = back else break
            }
            dqSample[dqTail] = laSampleCounter
            dqGain[dqTail] = tpTgt
            dqTail = (dqTail + 1) and dqMask
            val minValidSample = laSampleCounter - lookaheadSamples.toLong()
            while (dqHead != dqTail && dqSample[dqHead] <= minValidSample) {
                dqHead = (dqHead + 1) and dqMask
            }
            val winMinGain = if (dqHead != dqTail) dqGain[dqHead] else 1.0

            // Program-dependent dual-time-constant release: 20 ms on brief peaks (<15 ms), blending to 250 ms on sustained limiting
            if (winMinGain < 0.995) {
                limGrHoldSamples = min(limGrHoldSamples + 1.0, limHoldTransitionSamples * 3.0)
            } else {
                limGrHoldSamples = max(0.0, limGrHoldSamples - 2.0)
            }
            val sustainBlend = smoothStep(limHoldTransitionSamples * 0.5, limHoldTransitionSamples * 2.0, limGrHoldSamples)
            val dynLimRel = finLimRelFast + sustainBlend * (finLimRelSlow - finLimRelFast)

            if (winMinGain < finLimHoldGain) {
                finLimHoldGain = winMinGain
            } else {
                finLimHoldGain += dynLimRel * (winMinGain - finLimHoldGain)
            }
            finLimGain += laAtkAlpha * (finLimHoldGain - finLimGain)

            val readIdx = (laWrite - lookaheadSamples) and laMask
            val dL = laBufL[readIdx]
            val dR = laBufR[readIdx]
            val delayedTgt = laTgtBuf[readIdx]
            frame.refLatencyAlignedL = laRefL[readIdx]
            frame.refLatencyAlignedR = laRefR[readIdx]
            laWrite = (laWrite + 1) and laMask
            laSampleCounter++

            val effLimGain = min(finLimGain, delayedTgt)
            dcL = dL * effLimGain
            dcR = dR * effLimGain
        } else {
            finLimGain = 1.0
            finLimHoldGain = 1.0
            limGrHoldSamples = 0.0
            frame.refLatencyAlignedL = frame.refAlignedL
            frame.refLatencyAlignedR = frame.refAlignedR
        }

        frame.outL = softLimit(dcL, frame.isNextOrCustom)
        frame.outR = softLimit(dcR, frame.isNextOrCustom)
    }

    /** Control-rate (/64) BS.1770 A/B loudness gain slew update. */
    fun updateControlRate(frame: DspFrame) {
        val l6 = DspTuning.L6_Bs1770Match
        val modeIdx = frame.modeIdx
        if (frame.isNextOrCustom && frame.abMatchEnabled) {
            val abDlgSig = max(
                frame.vocGateSmooth,
                0.72 * frame.stemVoice * (1.0 - 0.75 * frame.stemMusic) *
                    (1.0 - 0.85 * frame.musicPureScore) * frame.quietFloorGate *
                    smoothStep(0.15, 0.35, frame.centerPurityEnv),
            )
            if (!frame.abMatchLocked) {
                if (frame.isBaselineLook) {
                    val targetDb = (10.0 * log10((refKPowerByMode[modeIdx] + 1e-12) / (procKPowerByMode[modeIdx] + 1e-12)))
                        .coerceIn(l6.TARGET_MIN_DB, l6.TARGET_MAX_DB)
                    val diff = targetDb - abGainDbSmooth
                    if (abs(diff) > l6.DEADBAND_DB) {
                        val maxUpStep = if (abGainDbSmooth < 0.0 && diff > 0.0 &&
                            abDlgSig > 0.30 && frame.musicPureScore < 0.35
                        ) {
                            max(maxAbStepDbPerCtrl, min(1.75 * maxAbStepDbPerCtrl, -abGainDbSmooth))
                        } else {
                            maxAbStepDbPerCtrl
                        }
                        abGainDbSmooth += diff.coerceIn(-maxAbStepDbPerCtrl, maxUpStep)
                    }
                } else {
                    val diff = -abGainDbSmooth
                    abGainDbSmooth += diff.coerceIn(-maxAbStepDbPerCtrl, maxAbStepDbPerCtrl)
                }
            }
            // Relieve negative BS.1770 A/B pull-down & negative macro pull-down on quiet active dialogue following louder scenes
            val quietReliefTgt = if (!frame.abMatchLocked && (abGainDbSmooth < 0.0 || frame.sfMacroGainDb < 0.0)) {
                val refInstDb = 10.0 * log10(refInstPowerSmooth + 1e-12)
                val refIntDb = 10.0 * log10(refKPowerByMode[modeIdx] + 1e-12)
                val relQuiet = smoothStep(3.0, 10.0, refIntDb - refInstDb)
                val absQuiet = 1.0 - smoothStep(-32.0, -25.5, refInstDb)
                val dlgModOrStem = max(
                    smoothStep(0.04, 0.14, frame.stftSyllabicMod),
                    0.72 * smoothStep(0.32, 0.65, frame.stemVoice * (1.0 - 0.75 * frame.musicPureScore)),
                )
                val dlgQuietCue = max(relQuiet, absQuiet) *
                    frame.quietFloorGate *
                    smoothStep(0.20, 0.55, frame.vocGateSmooth) *
                    dlgModOrStem *
                    (1.0 - 0.85 * frame.musicPureScore) *
                    (1.0 - 0.70 * smoothStep(13.0, 17.5, frame.phraseCrestDbLive))
                val crescCrestGuard = (1.0 - 0.52 * smoothStep(13.5, 18.5, frame.inCrestDbLive)) *
                    (1.0 - 0.55 * smoothStep(-5.5, -0.5, refInstDb)) * (if (frame.isBaselineLook) 1.0 else 0.35)
                val crescImpCue = max(
                    smoothStep(0.24, 0.65, frame.sceneCrescendo) * smoothStep(0.22, 0.60, max(frame.musicPureScore, frame.stemMusic)),
                    smoothStep(0.20, 0.55, max(frame.impactBoost - 1.0, frame.stemSfxSimult)) * smoothStep(0.20, 0.55, frame.stemSfx),
                ) * crescCrestGuard
                l6.QUIET_RELIEF_MAX * max(dlgQuietCue, 0.62 * crescImpCue)
            } else {
                0.0
            }
            val relAlpha = if (quietReliefTgt > abQuietReliefSm) abQuietAtkCtrl else abQuietRelCtrl
            abQuietReliefSm += relAlpha * (quietReliefTgt - abQuietReliefSm)
            val baseEffAbDb = if (dlgActiveFrames > 256 && abGainDbSmooth < 0.0 &&
                abDlgSig >= 0.35 && frame.musicPureScore < 0.35
            ) {
                val dlgTargetDb = (10.0 * log10((dlgKPowerRef + 1e-12) / (dlgKPowerProc + 1e-12))).coerceIn(-0.65, 0.0)
                val anchoredAbDb = max(abGainDbSmooth, dlgTargetDb)
                abGainDbSmooth + smoothStep(0.35, 0.70, abDlgSig) * (anchoredAbDb - abGainDbSmooth)
            } else {
                abGainDbSmooth
            }
            val effAbDb = if (baseEffAbDb < 0.0) baseEffAbDb * (1.0 - abQuietReliefSm) else baseEffAbDb
            val effMacroDb = if (!frame.abMatchLocked && frame.sfMacroGainDb < 0.0) {
                frame.sfMacroGainDb * (1.0 - 0.80 * abQuietReliefSm)
            } else if (!frame.abMatchLocked) {
                frame.sfMacroGainDb
            } else {
                0.0
            }
            abGainLin = 10.0.pow((effAbDb + effMacroDb) / 20.0)
        } else {
            if (!frame.abMatchLocked) {
                val diff = -abGainDbSmooth
                abGainDbSmooth += diff.coerceIn(-maxAbStepDbPerCtrl, maxAbStepDbPerCtrl)
            }
            abQuietReliefSm = 0.0
            abGainLin = 1.0
        }
    }

    /**
     * Reads a single comb-free latency-glided sample from the dry reference lookahead buffer.
     * `delaySamples == 0.0` returns the latest `refAligned` sample (`rawL/R`); `delaySamples == lookaheadSamples`
     * returns the exact latency-aligned `refLatencyAligned` sample. Never sums two time-shifted copies.
     */
    fun readDryRefL(delaySamples: Double): Double {
        val latest = (laWrite - 1) and laMask
        return readDelaySingleTap(laRefL, latest, laMask, delaySamples.coerceIn(0.0, lookaheadSamples.toDouble()))
    }

    fun readDryRefR(delaySamples: Double): Double {
        val latest = (laWrite - 1) and laMask
        return readDelaySingleTap(laRefR, latest, laMask, delaySamples.coerceIn(0.0, lookaheadSamples.toDouble()))
    }

    /** Tracks final output crest, true 4x polyphase True-Peak, L/R correlation, and stereo width. */
    fun trackFinalOutput(finL: Float, finR: Float) {
        val finLd = finL.toDouble()
        val finRd = finR.toDouble()
        val outAbs = max(abs(finLd), abs(finRd))
        val outPwr = 0.5 * (finLd * finLd + finRd * finRd)
        outPkFast = if (outAbs > outPkFast) outAbs else outPkFast + pkDecayAlpha * (outAbs - outPkFast)
        outPwrSlow += slowAlpha * (outPwr - outPwrSlow)

        tpHistL[tpHistW] = finLd
        tpHistR[tpHistW] = finRd
        if (outAbs > tpMax * 0.62 || tpMax < 0.01) tpOutHotCountdown = 8
        val tpInst = if (tpOutHotCountdown > 0) {
            tpOutHotCountdown--
            val tpL = evalTruePeak4x(tpHistL, tpHistW)
            val tpR = evalTruePeak4x(tpHistR, tpHistW)
            max(outAbs, max(tpL, tpR))
        } else {
            outAbs
        }
        tpHistW = (tpHistW + 1) and 7
        if (tpInst > tpMax) tpMax = tpInst

        corrLR += finLd * finRd
        corrLL += finLd * finLd
        corrRR += finRd * finRd
        val mFin = 0.5 * (finLd + finRd)
        val sFin = 0.5 * (finLd - finRd)
        corrMid += mFin * mFin
        corrSide += sFin * sFin
    }

    /** Reads and decays window telemetry metrics at 1 Hz. */
    fun consumeWindowMetrics(outMetrics: FloatArray) {
        // [0]=truePeakDb, [1]=inCrestDb, [2]=outCrestDb, [3]=correlation, [4]=stereoWidth
        outMetrics[0] = if (tpMax > 1e-6) (20.0 * log10(tpMax)).toFloat() else -96f
        outMetrics[1] = (20.0 * log10((inPkFast / sqrt(inPwrSlow + 1e-12)).coerceIn(1.0, 24.0))).toFloat()
        outMetrics[2] = (20.0 * log10((outPkFast / sqrt(outPwrSlow + 1e-12)).coerceIn(1.0, 24.0))).toFloat()
        outMetrics[3] = (corrLR / sqrt(corrLL * corrRR + 1e-18)).coerceIn(-1.0, 1.0).toFloat()
        outMetrics[4] = sqrt(corrSide / (corrMid + corrSide + 1e-18)).coerceIn(0.0, 1.0).toFloat()
        tpMax *= 0.5
        tpOutHotCountdown = 8
        corrLR = 0.0; corrLL = 1e-12; corrRR = 1e-12; corrMid = 1e-12; corrSide = 0.0
    }

    private fun computeGainShare(dirL: Double, dirR: Double, addL: Double, addR: Double, ceil: Double): Double {
        val totL = abs(dirL + addL)
        val totR = abs(dirR + addR)
        if (totL <= ceil && totR <= ceil) return 1.0
        var sL = 1.0
        var sR = 1.0
        if (totL > ceil) {
            val dA = abs(dirL)
            val aA = abs(addL)
            if (aA > 1e-9 && totL > dA) {
                val room = if (ceil > dA) ceil - dA else 0.0
                sL = room / aA
            }
        }
        if (totR > ceil) {
            val dA = abs(dirR)
            val aA = abs(addR)
            if (aA > 1e-9 && totR > dA) {
                val room = if (ceil > dA) ceil - dA else 0.0
                sR = room / aA
            }
        }
        return min(sL, sR).coerceIn(0.0, 1.0)
    }

    private fun softLimit(x: Double, isNextOrCustom: Boolean = false): Float {
        if (!x.isFinite()) return 0f
        val ax = abs(x)
        val kneeStart = if (isNextOrCustom) {
            DspTuning.L7_HeadroomAndFatigue.SOFT_LIMIT_KNEE_NEXT
        } else {
            DspTuning.L7_HeadroomAndFatigue.SOFT_LIMIT_KNEE
        }
        val head = if (isNextOrCustom) {
            DspTuning.L7_HeadroomAndFatigue.SOFT_LIMIT_HEAD_NEXT
        } else {
            DspTuning.L7_HeadroomAndFatigue.SOFT_LIMIT_HEAD
        }
        if (ax <= kneeStart) return x.toFloat()
        val knee = kneeStart + head * tanh((ax - kneeStart) / head)
        return (if (x >= 0.0) knee else -knee).toFloat()
    }
}
