package com.example.player.dsp

import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.locks.LockSupport
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * 3D Spatialization stage:
 * - 6 asymmetric prime early reflections coupled dynamically to tablet speaker geometry (`spkHalf` & `dist`)
 *   with C1-continuous 4-point cubic Hermite fractional delay interpolation on Next/Custom
 * - Blauert Rear Wrap (anti-phase enveloping) & Blauert Overhead Dome (median-plane correlated >3.1 kHz)
 * - Modulated 8x8 Sylvester-Hadamard Micro-FDN with input all-pass diffuser & OLA-aligned spectral stem pre-delay
 * - Asymmetric Band-Regularized Geometric Stereo-Dipole XTC solved off-audio-thread with 20 ms dual-FIR crossfade
 * - 3-Profile 64-Tap Short Binaural HRIR / BRIR Headphone Engine ([HrirBank]) + gentle BS2B low-frequency crossfeed
 */
class Spatial : DspStage {
    private val sideXtcHp = MonoBiquad()
    private val xtcRegNotchL = MonoBiquad()
    private val xtcRegNotchR = MonoBiquad()
    private val rearBlauertContour = StereoBiquad()
    private val hrtfConcha = StereoBiquad()
    // Aura Next speakers-only lateral HF phase micro-diffusion (unit magnitude, 0% Mid)
    private val sideDiffApL = MonoBiquad()
    private val sideDiffApR = MonoBiquad()
    // Gated ASW mid-side expander (380 Hz–1.65 kHz, +1.55 dB; strictly downstream on extraSide)
    private val sideExpShelfLo = MonoBiquad()
    private val sideExpShelfHi = MonoBiquad()
    private var sideMidExpSm = 0.0
    private var sideMidExpAtk = 0.00116
    private var sideMidExpRel = 0.000116
    val hrirBank = HrirBank()

    private var sampleRateHz = 48000.0
    private var lastGeomSpkHalf = -1.0
    private var lastGeomDist = -1.0
    private var curRegCombHz = -1.0
    private var targetRegCombHz = 3650.0

    private var reflBufL = FloatArray(4096)
    private var reflBufR = FloatArray(4096)
    private var reflWriteIdx = 0
    var tapL1 = 634; private set
    var tapL2 = 979; private set
    var tapL3 = 1238; private set
    var tapR1 = 749; private set
    var tapR2 = 1157; private set
    var tapR3 = 1463; private set
    private var curTapL1 = 634.0; private var curTapL2 = 979.0; private var curTapL3 = 1238.0
    private var curTapR1 = 749.0; private var curTapR2 = 1157.0; private var curTapR3 = 1463.0
    private var legacyTapL1 = 207; private var legacyTapL2 = 379; private var legacyTapL3 = 607
    private var legacyTapR1 = 245; private var legacyTapR2 = 451; private var legacyTapR3 = 725
    private var curLegacyTapL1 = 207.0; private var curLegacyTapL2 = 379.0; private var curLegacyTapL3 = 607.0
    private var curLegacyTapR1 = 245.0; private var curLegacyTapR2 = 451.0; private var curLegacyTapR3 = 725.0
    private var geomTapAlpha = 0.0005
    private var tapRear1 = 912; private var tapRear2 = 1392; private var tapRear3 = 984; private var tapRear4 = 1512
    private var tapDome1 = 178; private var tapDome2 = 235; private var tapDome3 = 341; private var tapDome4 = 398
    private var rearShadowLpL = 0.0; private var rearShadowLpR = 0.0
    private var rearShadowLpA = 0.32; private var rearShadowLpASpk = 0.27
    private var domeLpL = 0.0; private var domeLpR = 0.0
    private var domeHpA = 0.34; private var domeHpASpk = 0.39; private var domeHpANext = 0.42
    private var domeElevLoL = 0.0; private var domeElevLoR = 0.0
    private var domeElevTopL = 0.0; private var domeElevTopR = 0.0
    private var domeElevLoA = 0.59; private var domeElevTopA = 0.76
    private var erAirLpL = 0.0; private var erAirLpR = 0.0; private var erAirLpA = 0.41
    // Linear figure-ground vocal halo (speakers-only, outside XTC, zero mono coloration / zero headphone leak)
    private var vocHaloBuf = FloatArray(2048)
    private var vocHaloMask = 2047
    private var vocHaloW = 0
    private var vocHaloTapL = 758
    private var vocHaloTapR = 1046
    private var midEarlyTapL = 326
    private var midEarlyTapR = 547
    private var midEarlyLpL = 0.0; private var midEarlyLpR = 0.0; private var midEarlyLpA = 0.40
    private var vocHaloHpState = 0.0
    private var vocHaloHpA = 0.036
    private var vocHaloLpL = 0.0
    private var vocHaloLpR = 0.0
    private var vocHaloLpA = 0.316

    // Modulated 8x8 Sylvester-Hadamard Micro-FDN + 22 ms diffuse pre-delay (dry + OLA-aligned spectral stem) + dynamic air absorption
    private var fdnPreBuf = FloatArray(2048)
    private var fdnPreMask = 2047
    private var fdnPreW = 0
    private var fdnSpecPreBuf = FloatArray(2048)
    private var fdnSpecPreBufL = FloatArray(2048)
    private var fdnSpecPreBufR = FloatArray(2048)
    private var fdnSpecPreMask = 2047
    private var fdnSpecPreW = 0
    private var fdnScaleBuf = FloatArray(2048)
    private var fdnScaleMask = 2047
    private var fdnScaleW = 0
    private var fdnPreTap = 1056
    // Bond #1: 32-tap Orthogonal Velvet-Noise All-Pass Decorrelator (2.5-26.0 ms, speakers NEXT/CUSTOM stereo only, zero-alloc)
    private var vndLen = 2048
    private var vndMask = 2047
    private var vndW = 0
    private var vndBufL = FloatArray(2048)
    private var vndBufR = FloatArray(2048)
    private val vndTapL = IntArray(32)
    private val vndTapR = IntArray(32)
    private val vndGainL = DoubleArray(32)
    private val vndGainR = DoubleArray(32)
    private var vndAirLpL = 0.0
    private var vndAirLpR = 0.0
    private var vndOutL = 0.0
    private var vndOutR = 0.0
    private var vndDirty = false
    private var fdnAirLp = 0.0
    private var fdnAirLpA = 0.54
    private var fdnAirLpMinA = 0.35
    private var fdnAirLpMaxA = 0.57
    private var fdnMask = 2047
    private var fdnW = 0
    private var fdnBuf0 = FloatArray(2048); private var fdnBuf1 = FloatArray(2048)
    private var fdnBuf2 = FloatArray(2048); private var fdnBuf3 = FloatArray(2048)
    private var fdnBuf4 = FloatArray(2048); private var fdnBuf5 = FloatArray(2048)
    private var fdnBuf6 = FloatArray(2048); private var fdnBuf7 = FloatArray(2048)
    private var fdnD0 = 197; private var fdnD1 = 251; private var fdnD2 = 311; private var fdnD3 = 389
    private var fdnD4 = 463; private var fdnD5 = 547; private var fdnD6 = 641; private var fdnD7 = 739
    private var fdnLp0 = 0.0; private var fdnLp1 = 0.0; private var fdnLp2 = 0.0; private var fdnLp3 = 0.0
    private var fdnLp4 = 0.0; private var fdnLp5 = 0.0; private var fdnLp6 = 0.0; private var fdnLp7 = 0.0
    private var fdnDiffX1 = 0.0; private var fdnDiffY1 = 0.0
    private var fdnModSin = 0.0; private var fdnModCos = 1.0
    private var fdnModSinInc = sin(2.0 * PI * 0.35 / 48000.0)
    private var fdnModCosInc = cos(2.0 * PI * 0.35 / 48000.0)
    private var fdnModRenormCnt = 0
    private var fdnModDepthSamples = 12.0

    var xtcBufSize: Int = 64
        private set
    private var xtcMask = 63
    // Band 1: Low-Mid Diffraction XTC (200-950 Hz, Woodworth 1.12x ITD + dip recovery)
    private var xtcLoBufL = FloatArray(64)
    private var xtcLoBufR = FloatArray(64)
    private var xtcLoLpL = 0.0
    private var xtcLoLpR = 0.0
    private var curXtcTapLoFL = -1.0
    private var curXtcTapLoFR = -1.0
    private var xtcSplitLpState = 0.0
    private var xtcSplitA = 0.117
    // Band 2: High-Mid / Presence Head-Shadow XTC (950-6000 Hz, adaptive comb regularization + off-axis recede)
    private var xtcW = 0
    private var curXtcTapFL = -1.0
    private var curXtcTapFR = -1.0
    private var xtcLoRecLpState = 0.0
    private var xtcPresHpLp1 = 0.0
    private var xtcPresHpLp2 = 0.0
    private var xtcPresHpA = 0.230
    private var xtcPresAirLp1 = 0.0
    private var xtcPresAirLp2 = 0.0
    private var xtcPresAirA = 0.513
    private var xtcOffAxisFade = 1.0
    private var xtcOffAxisAlpha = 0.000052
    // Bond #2: Causal Regularized 2x2 FIR XTC (32 taps <= 50 kHz, 64 taps > 50 kHz; zero allocations in process)
    private var xtcFirK = 32
    private var xtcFirMask = 31
    private var xtcFirW = 0
    private var xtcFirBufL = FloatArray(32)
    private var xtcFirBufR = FloatArray(32)
    private var xtcFirDiag = FloatArray(32)
    private var xtcFirCrossL = FloatArray(32)
    private var xtcFirCrossR = FloatArray(32)
    private val xtcFirReD = DoubleArray(65)
    private val xtcFirImD = DoubleArray(65)
    private val xtcFirReL = DoubleArray(65)
    private val xtcFirImL = DoubleArray(65)
    private val xtcFirReR = DoubleArray(65)
    private val xtcFirImR = DoubleArray(65)
    private var xtcFirTauL = -1.0
    private var xtcFirTauR = -1.0
    private var xtcFirGL = -1.0
    private var xtcFirGR = -1.0
    private var xtcFirGHiL = -1.0
    private var xtcFirFc = -1.0

    // Chantier 2.1: Causal Woodworth-Kirke Stereo-Dipole 2x2 FIR (64 taps <=50 kHz, 128 taps >50 kHz; double-length mirror ring)
    private var sdK = 64
    private var sdMask = 63
    private var sdW = 0
    private var sdBuf = FloatArray(128)
    private var sdHL = FloatArray(64)
    private var sdHR = FloatArray(64)
    private var sdHLPrev = FloatArray(64)
    private var sdHRPrev = FloatArray(64)
    private var sdPrevSym = true
    private var sdXfadeLen = 960
    private var sdXfadePos = 960
    private var sdXtcHiFadeSm = 1.0
    private val sdReL = DoubleArray(129)
    private val sdImL = DoubleArray(129)
    private val sdReR = DoubleArray(129)
    private val sdImR = DoubleArray(129)
    private val sdHTmp = DoubleArray(128)
    private var sdD = -1.0
    private var sdHx = 0.0
    private var sdSpk = -1.0
    private var sdCal = -1.0
    private var sdLand = -1
    private var sdS8uCal = -1
    private var sdLive = -1
    private var sdRoomVer = -1
    private var sdSym = true
    private var sdActiveDirty = false
    // Track last dispatched async request so identical params are never re-dispatched while worker is busy
    private var sdReqD = -1.0
    private var sdReqHx = 0.0
    private var sdReqSpk = -1.0
    private var sdReqCal = -1.0
    private var sdReqLand = -1
    private var sdReqS8uCal = -1
    private var sdReqLive = -1
    private var sdReqRoomVer = -1
    // Lock-free 3-slot SPSC triple-buffered worker for Stereo-Dipole Wiener-Hopf solver (0.00 ms stalls, zero tearing)
    private class XtcReqSlot {
        var fs = 48000.0
        var kTaps = 64
        var d = 0.55
        var hx = 0.0
        var spk = 0.163
        var calOffS = 0.0
        var isLand = true
        var s8uCal = true
        var liveTracked = false
        var roomVer = 0
        var roomActive = false
        var roomBandCount = 9
        var resetGen = 0
        val roomBands = DoubleArray(9)
    }

    private class XtcOutSlot {
        val hL = FloatArray(128)
        val hR = FloatArray(128)
        var kTaps = 64
        var sym = true
        var resetGen = 0
        var d = 0.55
        var hx = 0.0
        var spk = 0.163
        var calOffS = 0.0
        var land = 1
        var s8u = 1
        var live = 0
        var roomVer = 0
    }

    private val xtcWorkerRunning = AtomicBoolean(false)
    @Volatile private var xtcWorkerThread: Thread? = null
    private val xtcResetGen = AtomicInteger(0)
    // Triple-buffer SPSC mailboxes: bit 0..1 = slot index (0..2), bit 2 = dirty flag
    private val xtcMailboxIn = AtomicInteger(1)
    private val xtcMailboxOut = AtomicInteger(1)
    private val xtcReqSlots = Array(3) { XtcReqSlot() }
    private val xtcOutSlots = Array(3) { XtcOutSlot() }
    private var xtcAudioReqSlot = 0
    private var xtcWorkerReqSlot = 2
    private var xtcWorkerOutSlot = 0
    private var xtcAudioOutSlot = 2
    // Worker-owned scratch buffers (pre-allocated once, zero alloc)
    private val wSdReL = DoubleArray(129)
    private val wSdImL = DoubleArray(129)
    private val wSdReR = DoubleArray(129)
    private val wSdImR = DoubleArray(129)
    private val wSdHTmp = DoubleArray(128)

    private val sdRoomRegBands = DoubleArray(9)
    private val sdRoomFreqs9 = doubleArrayOf(125.0, 220.0, 400.0, 720.0, 1300.0, 2300.0, 4000.0, 6800.0, 10500.0)
    private val sdRoomFreqs5 = doubleArrayOf(140.0, 320.0, 750.0, 1800.0, 4200.0)
    private var sdRoomBandCount = 9
    private var sdRoomRegActive = false
    private var sdRoomRegVersion = 0
    private var roomXtcCacheValid = false
    private var lastRoomXtcEnabled = false
    private var lastRoomXtcLeftRef: List<Float>? = null
    private var lastRoomXtcRightRef: List<Float>? = null

    // Chantier 2.2: Directional ER pan tracker + damped contralateral bounce + zero-alloc helper outputs
    private var erPanEnvL = 0.0
    private var erPanEnvR = 0.0
    private var erPanSm = 0.0
    private var erPanAtk = 0.0069
    private var erPanRel = 0.00083
    private var erPanSmA = 0.0042
    private var erContraLpL = 0.0
    private var erContraLpR = 0.0
    private var erContraLpA = 0.27
    private var tmpErL = 0.0
    private var tmpErR = 0.0
    private var tmpFdnL = 0.0
    private var tmpFdnR = 0.0

    // Gentle BS2B headphone low-frequency crossfeed (<700 Hz, -11 dB; strictly Side-only so 0 dB mono coloration)
    private var bs2bLpState = 0.0
    private var bs2bLpA = 0.0875
    private var bs2bFadeSm = 0.0

    var xfTap0 = 12; private set
    var xfTap1 = 15; private set
    var xfTap2 = 10; private set

    // Orthogonal Scene Respiration envelope (modulates spatial stage only; never touches centered vocal midOut)
    private var sceneResp = 0.0
    private var respAtk = 0.00015
    private var respRel = 0.00004
    private var respEnvA = 0.0005
    private var respSideEnv = 0.0
    private var respMidEnv = 1e-6
    // Ultra-slow 0.035 Hz diffuse ambience micro-drift (coupled 2D quadrature oscillator) & 2.5 s scene-coupled ER depth (Next/Custom only)
    private var ambDriftSin = 0.0; private var ambDriftCos = 1.0
    private var ambDriftSinInc = sin(2.0 * PI * 0.035 / 48000.0)
    private var ambDriftCosInc = cos(2.0 * PI * 0.035 / 48000.0)
    private var ambDriftRenormCnt = 0
    private var erArcAlpha = 0.0000083
    private var erDepthModSm = 1.0
    // [BOOST+ Piste 1] Dynamic Stage Bloom on orchestral climaxes outside dialogue (+10..15% Plan 3 diffuse & aerial dome)
    private var stageBloomSm = 0.0
    private var stageBloomAtk = 0.000013
    private var stageBloomRel = 0.000038
    private var stageBloomDlgRel = 0.000055
    // Smoothed side presence envelope (2 ms atk / 25 ms rel) to avoid zero-crossing chopper clicks on Next/Custom
    private var sidePresEnv = 0.0
    private var sidePresAtk = 0.01036
    private var sidePresRel = 0.000833

    companion object {
        private const val INV_SQRT_8 = 0.35355339059327373
        private const val XTC_SLOT_MASK = 0x3
        private const val XTC_DIRTY_BIT = 0x4
        private val SD_COS_T = DoubleArray(256) { i -> cos(2.0 * PI * i / 256.0) }
        private val SD_SIN_T = DoubleArray(256) { i -> sin(2.0 * PI * i / 256.0) }
    }

    override fun prepare(sampleRateHz: Double) {
        val fs = sampleRateHz
        this.sampleRateHz = fs
        val neededLen = max(4096, (fs * 0.085).toInt().nextPowerOfTwo())
        if (reflBufL.size != neededLen) {
            reflBufL = FloatArray(neededLen)
            reflBufR = FloatArray(neededLen)
        }
        val haloLen = max(2048, (fs * 0.045).toInt().nextPowerOfTwo())
        if (vocHaloBuf.size != haloLen) {
            vocHaloBuf = FloatArray(haloLen)
        }
        vocHaloMask = haloLen - 1
        lastGeomSpkHalf = -1.0
        lastGeomDist = -1.0
        geomTapAlpha = 1.0 - exp(-1.0 / (fs * 0.045))
        updateGeometry(spkHalfMeters = 0.159, distMeters = 0.55)
        snapGeometryTaps()

        val l5 = DspTuning.L5_SideAndSpatial
        vocHaloTapL = (fs * l5.VOC_HALO_TAP_L_SEC).toInt().coerceIn(32, haloLen - 8)
        vocHaloTapR = (fs * l5.VOC_HALO_TAP_R_SEC).toInt().coerceIn(32, haloLen - 8)
        midEarlyTapL = (fs * l5.MID_EARLY_TAP_L_SEC).toInt().coerceIn(24, haloLen - 8)
        midEarlyTapR = (fs * l5.MID_EARLY_TAP_R_SEC).toInt().coerceIn(24, haloLen - 8)
        midEarlyLpA = 1.0 - exp(-2.0 * PI * l5.MID_EARLY_AIR_LP_HZ / fs)
        vocHaloHpA = 1.0 - exp(-2.0 * PI * l5.VOC_HALO_HP_HZ / fs)
        vocHaloLpA = 1.0 - exp(-2.0 * PI * l5.VOC_HALO_LP_HZ / fs)

        val stftN = when {
            fs > 100000.0 -> 2048
            fs >= 32000.0 -> 1024
            else -> 512
        }
        val fdnPreLen = max(2048, max((fs * 0.032).toInt(), stftN + 256).nextPowerOfTwo())
        if (fdnPreBuf.size != fdnPreLen) {
            fdnPreBuf = FloatArray(fdnPreLen)
            fdnSpecPreBuf = FloatArray(fdnPreLen)
            fdnSpecPreBufL = FloatArray(fdnPreLen)
            fdnSpecPreBufR = FloatArray(fdnPreLen)
            fdnScaleBuf = FloatArray(fdnPreLen)
        }
        fdnPreMask = fdnPreLen - 1
        fdnSpecPreMask = fdnPreLen - 1
        fdnScaleMask = fdnPreLen - 1
        fdnPreTap = max((fs * l5.FDN_PREDELAY_SEC).toInt(), stftN).coerceIn(64, fdnPreLen - 8)
        fdnAirLpA = 1.0 - exp(-2.0 * PI * l5.FDN_AIR_LP_HZ / fs)
        fdnAirLpMinA = 1.0 - exp(-2.0 * PI * l5.FDN_AIR_LP_MIN_HZ / fs)
        fdnAirLpMaxA = 1.0 - exp(-2.0 * PI * l5.FDN_AIR_LP_MAX_HZ / fs)

        // Bond #1: Deterministic 32-tap orthogonal Velvet-Noise All-Pass Decorrelator (2.5..26.0 ms, exact unit energy)
        val newVndLen = max(2048, (fs * 0.032).toInt().nextPowerOfTwo())
        if (vndBufL.size != newVndLen) {
            vndBufL = FloatArray(newVndLen)
            vndBufR = FloatArray(newVndLen)
        }
        vndLen = newVndLen
        vndMask = newVndLen - 1
        buildVelvetNoiseTaps(fs)

        tapRear1 = ((fs * 0.0190).toInt()).coerceIn(64, reflBufL.size - 8)
        tapRear2 = ((fs * 0.0290).toInt()).coerceIn(96, reflBufL.size - 8)
        tapRear3 = ((fs * 0.0205).toInt()).coerceIn(64, reflBufL.size - 8)
        tapRear4 = ((fs * 0.0315).toInt()).coerceIn(96, reflBufL.size - 8)
        tapDome1 = ((fs * 0.00370).toInt()).coerceIn(12, reflBufL.size - 8)
        tapDome2 = ((fs * 0.00382).toInt()).coerceIn(12, reflBufL.size - 8)
        tapDome3 = ((fs * 0.00690).toInt()).coerceIn(24, reflBufL.size - 8)
        tapDome4 = ((fs * 0.00705).toInt()).coerceIn(24, reflBufL.size - 8)
        rearShadowLpA = 1.0 - exp(-2.0 * PI * 2950.0 / fs)
        rearShadowLpASpk = 1.0 - exp(-2.0 * PI * 2450.0 / fs)
        domeHpA = 1.0 - exp(-2.0 * PI * 3100.0 / fs)
        domeHpASpk = 1.0 - exp(-2.0 * PI * 3800.0 / fs)
        domeHpANext = 1.0 - exp(-2.0 * PI * l5.DOME_HP_HZ_NEXT / fs)
        domeElevLoA = 1.0 - exp(-2.0 * PI * 6800.0 / fs)
        domeElevTopA = 1.0 - exp(-2.0 * PI * 11000.0 / fs)
        erAirLpA = 1.0 - exp(-2.0 * PI * l5.ER_AIR_LP_HZ / fs)

        sideXtcHp.setHighPass(fs, 200.0, 0.7071)
        sideDiffApL.setAllPass(fs, 3200.0, 0.70)
        sideDiffApR.setAllPass(fs, 4800.0, 0.70)
        sideExpShelfLo.setHighShelfAnalogMatched(fs, 380.0, 1.55, 0.80)
        sideExpShelfHi.setHighShelfAnalogMatched(fs, 1650.0, -1.55, 0.80)
        xtcSplitA = 1.0 - exp(-2.0 * PI * 850.0 / fs)
        xtcPresHpA = 1.0 - exp(-2.0 * PI * 2000.0 / fs)
        xtcPresAirA = 1.0 - exp(-2.0 * PI * 5500.0 / fs)
        xtcOffAxisAlpha = 1.0 - exp(-1.0 / (fs * l5.XTC_OFFAXIS_FADE_MS * 0.001))
        bs2bLpA = 1.0 - exp(-2.0 * PI * l5.BS2B_LP_HZ / fs)
        curRegCombHz = -1.0
        updateXtcRegularization(xtcTauS = 0.000137)
        rearBlauertContour.setPeaking(fs, 1100.0, 0.85, 2.8)
        hrtfConcha.setPeaking(fs, 2750.0, 1.35, 2.2)
        hrirBank.prepare(fs)

        val fdnLen = if (fs > 96000.0) 8192 else if (fs > 50000.0) 4096 else 2048
        if (fdnBuf0.size != fdnLen) {
            fdnBuf0 = FloatArray(fdnLen); fdnBuf1 = FloatArray(fdnLen)
            fdnBuf2 = FloatArray(fdnLen); fdnBuf3 = FloatArray(fdnLen)
            fdnBuf4 = FloatArray(fdnLen); fdnBuf5 = FloatArray(fdnLen)
            fdnBuf6 = FloatArray(fdnLen); fdnBuf7 = FloatArray(fdnLen)
        }
        fdnMask = fdnLen - 1
        val fScale = fs / 48000.0
        fdnD0 = (431.0 * fScale).toInt().coerceIn(32, fdnLen - 24)
        fdnD1 = (557.0 * fScale).toInt().coerceIn(32, fdnLen - 24)
        fdnD2 = (701.0 * fScale).toInt().coerceIn(32, fdnLen - 24)
        fdnD3 = (863.0 * fScale).toInt().coerceIn(32, fdnLen - 24)
        fdnD4 = (1051.0 * fScale).toInt().coerceIn(32, fdnLen - 24)
        fdnD5 = (1259.0 * fScale).toInt().coerceIn(32, fdnLen - 24)
        fdnD6 = (1471.0 * fScale).toInt().coerceIn(32, fdnLen - 24)
        fdnD7 = (1697.0 * fScale).toInt().coerceIn(32, fdnLen - 24)
        val fdnModInc = 2.0 * PI * l5.FDN_MOD_HZ / fs
        fdnModSinInc = sin(fdnModInc)
        fdnModCosInc = cos(fdnModInc)
        fdnModDepthSamples = (l5.FDN_MOD_DEPTH_MS * 0.001 * fs).coerceIn(1.0, 16.0)

        val xtcLen = if (fs > 96000.0) 128 else 64
        if (xtcLoBufL.size != xtcLen) {
            xtcLoBufL = FloatArray(xtcLen)
            xtcLoBufR = FloatArray(xtcLen)
        }
        xtcBufSize = xtcLen
        xtcMask = xtcLen - 1
        val firK = if (fs > 50000.0) 64 else 32
        if (xtcFirBufL.size != firK) {
            xtcFirBufL = FloatArray(firK)
            xtcFirBufR = FloatArray(firK)
            xtcFirDiag = FloatArray(firK)
            xtcFirCrossL = FloatArray(firK)
            xtcFirCrossR = FloatArray(firK)
        }
        xtcFirK = firK
        xtcFirMask = firK - 1
        xtcFirTauL = -1.0
        rebuildXtcFir2x2(0.000137, 0.000137, 0.82, 0.82, l5.XTC_HI_SHADOW_LANDSCAPE_HZ)

        val newSdK = if (fs > 50000.0) 128 else 64
        if (sdHL.size != newSdK) {
            sdBuf = FloatArray(newSdK * 2)
            sdHL = FloatArray(newSdK)
            sdHR = FloatArray(newSdK)
            sdHLPrev = FloatArray(newSdK)
            sdHRPrev = FloatArray(newSdK)
        }
        sdK = newSdK
        sdMask = newSdK - 1
        sdXfadeLen = (fs * 0.020).toInt().coerceAtLeast(1)
        sdXfadePos = sdXfadeLen
        sdD = -1.0
        sdReqD = -1.0
        roomXtcCacheValid = false
        xtcResetGen.incrementAndGet()
        rebuildXtcStereoDipole(d = 0.55, hx = 0.0, spkHalf = 0.163, calOffS = 0.0, isLand = true, s8uCal = true)

        erPanAtk = 1.0 - exp(-1.0 / (fs * 0.003))
        erPanRel = 1.0 - exp(-1.0 / (fs * 0.025))
        erPanSmA = 1.0 - exp(-1.0 / (fs * 0.005))
        erContraLpA = 1.0 - exp(-2.0 * PI * 2400.0 / fs)

        xfTap0 = (0.00024 * fs).toInt().coerceIn(1, xtcLen - 4)
        xfTap1 = (0.00031 * fs).toInt().coerceIn(1, xtcLen - 4)
        xfTap2 = (0.000205 * fs).toInt().coerceIn(1, xtcLen - 4)
        respAtk = 1.0 - exp(-1.0 / (fs * 0.140))
        respRel = 1.0 - exp(-1.0 / (fs * 0.520))
        respEnvA = 1.0 - exp(-1.0 / (fs * 0.045))
        val ambDriftInc = 2.0 * PI * l5.AMB_DRIFT_HZ / fs
        ambDriftSinInc = sin(ambDriftInc)
        ambDriftCosInc = cos(ambDriftInc)
        erArcAlpha = 1.0 - exp(-1.0 / (fs * DspTuning.L1_FloorAndVocal.SCENE_ARC_TC_SEC))
        stageBloomAtk = 1.0 - exp(-1.0 / (fs * l5.STAGE_BLOOM_RISE_TC_SEC))
        stageBloomRel = 1.0 - exp(-1.0 / (fs * l5.STAGE_BLOOM_FALL_TC_SEC))
        stageBloomDlgRel = 1.0 - exp(-1.0 / (fs * l5.STAGE_BLOOM_DLG_FALL_TC_SEC))
        sidePresAtk = 1.0 - exp(-1.0 / (fs * 0.002))
        sidePresRel = 1.0 - exp(-1.0 / (fs * 0.025))
        sideMidExpAtk = 1.0 - exp(-1.0 / (fs * 0.018))
        sideMidExpRel = 1.0 - exp(-1.0 / (fs * 0.180))

        reset()
    }

    override fun reset() {
        sideXtcHp.resetState()
        xtcRegNotchL.resetState()
        xtcRegNotchR.resetState()
        rearBlauertContour.resetState()
        hrtfConcha.resetState()
        sideDiffApL.resetState()
        sideDiffApR.resetState()
        sideExpShelfLo.resetState()
        sideExpShelfHi.resetState()
        sideMidExpSm = 0.0
        hrirBank.reset()
        reflBufL.fill(0f); reflBufR.fill(0f); reflWriteIdx = 0
        vocHaloBuf.fill(0f); vocHaloW = 0; vocHaloHpState = 0.0; vocHaloLpL = 0.0; vocHaloLpR = 0.0
        midEarlyLpL = 0.0; midEarlyLpR = 0.0
        sidePresEnv = 0.0
        fdnPreBuf.fill(0f); fdnPreW = 0
        fdnSpecPreBuf.fill(0f); fdnSpecPreBufL.fill(0f); fdnSpecPreBufR.fill(0f); fdnSpecPreW = 0
        fdnScaleBuf.fill(1f); fdnScaleW = 0; fdnAirLp = 0.0
        vndBufL.fill(0f); vndBufR.fill(0f); vndW = 0
        vndAirLpL = 0.0; vndAirLpR = 0.0; vndOutL = 0.0; vndOutR = 0.0; vndDirty = false
        rearShadowLpL = 0.0; rearShadowLpR = 0.0
        domeLpL = 0.0; domeLpR = 0.0
        domeElevLoL = 0.0; domeElevLoR = 0.0
        domeElevTopL = 0.0; domeElevTopR = 0.0
        erAirLpL = 0.0; erAirLpR = 0.0
        fdnBuf0.fill(0f); fdnBuf1.fill(0f); fdnBuf2.fill(0f); fdnBuf3.fill(0f)
        fdnBuf4.fill(0f); fdnBuf5.fill(0f); fdnBuf6.fill(0f); fdnBuf7.fill(0f)
        fdnW = 0
        fdnLp0 = 0.0; fdnLp1 = 0.0; fdnLp2 = 0.0; fdnLp3 = 0.0
        fdnLp4 = 0.0; fdnLp5 = 0.0; fdnLp6 = 0.0; fdnLp7 = 0.0
        fdnDiffX1 = 0.0; fdnDiffY1 = 0.0
        fdnModSin = 0.0; fdnModCos = 1.0; fdnModRenormCnt = 0
        xtcLoBufL.fill(0f); xtcLoBufR.fill(0f); xtcLoLpL = 0.0; xtcLoLpR = 0.0
        curXtcTapLoFL = -1.0; curXtcTapLoFR = -1.0; xtcSplitLpState = 0.0
        xtcW = 0
        xtcFirBufL.fill(0f); xtcFirBufR.fill(0f); xtcFirW = 0
        sdBuf.fill(0f); sdW = 0; sdActiveDirty = false
        sdXfadePos = sdXfadeLen
        sdXtcHiFadeSm = 1.0
        sdReqD = sdD; sdReqHx = sdHx; sdReqSpk = sdSpk; sdReqCal = sdCal
        sdReqLand = sdLand; sdReqS8uCal = sdS8uCal; sdReqLive = sdLive; sdReqRoomVer = sdRoomVer
        xtcResetGen.incrementAndGet()
        erPanEnvL = 0.0; erPanEnvR = 0.0; erPanSm = 0.0
        erContraLpL = 0.0; erContraLpR = 0.0
        tmpErL = 0.0; tmpErR = 0.0; tmpFdnL = 0.0; tmpFdnR = 0.0
        curXtcTapFL = -1.0; curXtcTapFR = -1.0
        xtcLoRecLpState = 0.0
        xtcPresHpLp1 = 0.0; xtcPresHpLp2 = 0.0
        xtcPresAirLp1 = 0.0; xtcPresAirLp2 = 0.0
        xtcOffAxisFade = 1.0
        bs2bLpState = 0.0; bs2bFadeSm = 0.0
        sceneResp = 0.0; respSideEnv = 0.0; respMidEnv = 1e-6
        ambDriftSin = 0.0; ambDriftCos = 1.0; ambDriftRenormCnt = 0; erDepthModSm = 1.0
        stageBloomSm = 0.0
        snapGeometryTaps()
    }

    private fun snapGeometryTaps() {
        curTapL1 = tapL1.toDouble(); curTapL2 = tapL2.toDouble(); curTapL3 = tapL3.toDouble()
        curTapR1 = tapR1.toDouble(); curTapR2 = tapR2.toDouble(); curTapR3 = tapR3.toDouble()
        curLegacyTapL1 = legacyTapL1.toDouble(); curLegacyTapL2 = legacyTapL2.toDouble(); curLegacyTapL3 = legacyTapL3.toDouble()
        curLegacyTapR1 = legacyTapR1.toDouble(); curLegacyTapR2 = legacyTapR2.toDouble(); curLegacyTapR3 = legacyTapR3.toDouble()
    }

    private fun readInterp(buf: FloatArray, mask: Int, tapF: Double): Double {
        val ti = tapF.toInt()
        val fr = tapF - ti
        val a = buf[(reflWriteIdx - ti) and mask].toDouble()
        val b = buf[(reflWriteIdx - ti - 1) and mask].toDouble()
        return a + (b - a) * fr
    }

    /** Starts the dedicated lock-free 3-slot SPSC worker thread for off-audio-thread XTC Stereo-Dipole solves. */
    fun startXtcWorker() {
        if (!xtcWorkerRunning.compareAndSet(false, true)) return
        val t = Thread({
            while (xtcWorkerRunning.get()) {
                if ((xtcMailboxIn.get() and XTC_DIRTY_BIT) != 0) {
                    val claimed = xtcMailboxIn.getAndSet(xtcWorkerReqSlot)
                    xtcWorkerReqSlot = claimed and XTC_SLOT_MASK
                    if ((claimed and XTC_DIRTY_BIT) == 0) continue
                    val req = xtcReqSlots[xtcWorkerReqSlot]
                    val out = xtcOutSlots[xtcWorkerOutSlot]
                    val kTaps = req.kTaps
                    val sym = computeStereoDipoleInto(
                        fs = req.fs,
                        kTaps = kTaps,
                        d = req.d,
                        hx = req.hx,
                        spkHalf = req.spk,
                        calOffS = req.calOffS,
                        isLand = req.isLand,
                        s8uCal = req.s8uCal,
                        liveTracked = req.liveTracked,
                        roomRegActive = req.roomActive,
                        roomBandCount = req.roomBandCount,
                        roomRegBands = req.roomBands,
                        rAuto = wSdReL,
                        pCross = wSdImL,
                        aVec = wSdReR,
                        aNew = wSdImR,
                        hTmp = wSdHTmp,
                        outHL = out.hL,
                        outHR = out.hR,
                    )
                    out.kTaps = kTaps
                    out.sym = sym
                    out.resetGen = req.resetGen
                    out.d = req.d
                    out.hx = req.hx
                    out.spk = req.spk
                    out.calOffS = req.calOffS
                    out.land = if (req.isLand) 1 else 0
                    out.s8u = if (req.s8uCal) 1 else 0
                    out.live = if (req.liveTracked) 1 else 0
                    out.roomVer = req.roomVer
                    val prevOut = xtcMailboxOut.getAndSet(xtcWorkerOutSlot or XTC_DIRTY_BIT)
                    xtcWorkerOutSlot = prevOut and XTC_SLOT_MASK
                } else {
                    LockSupport.parkNanos(2_000_000L)
                }
            }
        }, "Aura-XTC-Solver")
        t.isDaemon = true
        t.priority = Thread.NORM_PRIORITY - 1
        xtcWorkerThread = t
        t.start()
    }

    /** Cleanly stops the off-audio-thread XTC Stereo-Dipole worker thread. */
    fun shutdownXtcWorker() {
        xtcWorkerRunning.set(false)
        val t = xtcWorkerThread
        xtcWorkerThread = null
        if (t != null) {
            LockSupport.unpark(t)
            try {
                t.join(150L)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
    }

    /**
     * Couples the 6 asymmetric early reflection taps dynamically to calibrated speaker half-spacing
     * and viewing distance so the virtual room scales naturally with physical listening geometry.
     */
    fun updateGeometry(spkHalfMeters: Double, distMeters: Double) {
        val spk = spkHalfMeters.coerceIn(0.065, 0.22)
        val dist = distMeters.coerceIn(0.30, 1.10)
        if (abs(spk - lastGeomSpkHalf) < 0.001 && abs(dist - lastGeomDist) < 0.005) return
        lastGeomSpkHalf = spk
        lastGeomDist = dist

        val l5 = DspTuning.L5_SideAndSpatial
        val fs = sampleRateHz
        val maxTap = reflBufL.size - 8
        // Distance scales virtual room depth (0.78x at 30 cm -> 1.32x at 110 cm); speaker width tunes L/R asymmetry
        val depthScale = (0.78 + 0.68 * ((dist - 0.30) / 0.80)).coerceIn(0.75, 1.35)
        val widthAsym = (1.14 + 0.45 * ((spk - 0.065) / 0.155)).coerceIn(1.12, 1.24)
        // Haas-separated out-of-tablet early reflections (used exclusively on Next/Custom)
        tapL1 = ((fs * l5.ER_TAP1_SEC * depthScale).toInt()).coerceIn(16, maxTap)
        tapL2 = ((fs * l5.ER_TAP2_SEC * depthScale).toInt()).coerceIn(32, maxTap)
        tapL3 = ((fs * l5.ER_TAP3_SEC * depthScale).toInt()).coerceIn(64, maxTap)
        tapR1 = ((fs * l5.ER_TAP1_SEC * depthScale * widthAsym).toInt()).coerceIn(16, maxTap)
        tapR2 = ((fs * l5.ER_TAP2_SEC * depthScale * widthAsym).toInt()).coerceIn(32, maxTap)
        tapR3 = ((fs * l5.ER_TAP3_SEC * depthScale * widthAsym).toInt()).coerceIn(64, maxTap)
        // Frozen legacy taps preserving exact 0.0 drift on V66 / CURRENT golden references
        legacyTapL1 = ((fs * 0.0043 * depthScale).toInt()).coerceIn(16, maxTap)
        legacyTapL2 = ((fs * 0.0079 * depthScale).toInt()).coerceIn(32, maxTap)
        legacyTapL3 = ((fs * 0.0127 * depthScale).toInt()).coerceIn(64, maxTap)
        legacyTapR1 = ((fs * 0.0043 * depthScale * widthAsym).toInt()).coerceIn(16, maxTap)
        legacyTapR2 = ((fs * 0.0079 * depthScale * widthAsym).toInt()).coerceIn(32, maxTap)
        legacyTapR3 = ((fs * 0.0127 * depthScale * widthAsym).toInt()).coerceIn(64, maxTap)
    }

    /**
     * Regularizes the XTC dipole feedback path at the natural comb frequency `f_comb = 1 / (2 * tau)`
     * so cancellation avoids metallic ringing without shrinking the sweet spot.
     * Slews notch center frequency smoothly in bounded increments so rapid live distance sweeps stay click-free.
     */
    fun updateXtcRegularization(xtcTauS: Double) {
        val combHz = (1.0 / (2.0 * xtcTauS.coerceIn(0.00007, 0.00042))).coerceIn(1100.0, 6500.0)
        targetRegCombHz = combHz
        val nextHz = if (curRegCombHz < 0.0) {
            combHz
        } else {
            val delta = combHz - curRegCombHz
            if (abs(delta) < 40.0) return
            curRegCombHz + delta.coerceIn(-60.0, 60.0)
        }
        curRegCombHz = nextHz
        val l5 = DspTuning.L5_SideAndSpatial
        xtcRegNotchL.setPeakingAnalogMatched(sampleRateHz, nextHz, l5.XTC_COMB_NOTCH_Q, l5.XTC_COMB_NOTCH_DB)
        xtcRegNotchR.setPeakingAnalogMatched(sampleRateHz, nextHz, l5.XTC_COMB_NOTCH_Q, l5.XTC_COMB_NOTCH_DB)
    }

    internal fun firDiagTap(idx: Int): Double = xtcFirDiag[idx].toDouble()
    internal fun firCrossLTap(idx: Int): Double = xtcFirCrossL[idx].toDouble()
    internal fun firTapCount(): Int = xtcFirK
    internal fun sdTapCount(): Int = sdK
    internal fun sdTapL(idx: Int): Double = sdHL[idx].toDouble()
    internal fun sdTapR(idx: Int): Double = sdHR[idx].toDouble()
    internal fun isRoomXtcRegularizationActive(): Boolean = sdRoomRegActive
    internal fun vndTapCount(): Int = 32
    internal fun vndTapL(idx: Int): Int = vndTapL[idx]
    internal fun vndTapR(idx: Int): Int = vndTapR[idx]
    internal fun vndGainL(idx: Int): Double = vndGainL[idx]
    internal fun vndGainR(idx: Int): Double = vndGainR[idx]

    /** Builds 32 deterministic, collision-free, Walsh-orthogonal unit-energy velvet-noise taps over 2.5..26.0 ms. */
    private fun buildVelvetNoiseTaps(fs: Double) {
        val startSmp = fs * 0.0025
        val cellSmp = (fs * 0.0235) / 32.0
        val maxTap = vndMask - 2
        var seedL = 0x5A17D3E1L
        var seedR = 0x2C9F4B73L
        var sumSqL = 0.0
        var sumSqR = 0.0
        for (i in 0 until 32) {
            seedL = seedL * 6364136223846793005L + 1442695040888963407L
            val uL = ((seedL ushr 33) and 0x7FFFFFFFL).toDouble() / 2147483648.0
            seedR = seedR * 6364136223846793005L + 1442695040888963407L
            val uR = ((seedR ushr 33) and 0x7FFFFFFFL).toDouble() / 2147483648.0
            val tL = (startSmp + (i + 0.12 + 0.76 * uL) * cellSmp).toInt().coerceIn(2, maxTap)
            var tR = (startSmp + (i + 0.12 + 0.76 * uR) * cellSmp).toInt().coerceIn(2, maxTap)
            if (tR == tL) tR = if (tR + 3 <= maxTap) tR + 3 else tR - 3
            val sL = if ((i and 1) == 0) 1.0 else -1.0
            val sR = if (((i shr 1) and 1) == 0) 1.0 else -1.0
            val gL = exp(-(tL / fs) / 0.014)
            val gR = exp(-(tR / fs) / 0.014)
            vndTapL[i] = tL
            vndTapR[i] = tR
            vndGainL[i] = sL * gL
            vndGainR[i] = sR * gR
            sumSqL += gL * gL
            sumSqR += gR * gR
        }
        val invL = 1.0 / sqrt(sumSqL)
        val invR = 1.0 / sqrt(sumSqR)
        for (i in 0 until 32) {
            vndGainL[i] *= invL
            vndGainR[i] *= invR
        }
    }

    /** Zero-alloc 32-tap orthogonal Velvet-Noise All-Pass convolution (4x unrolled, air-damped). */
    private fun processVelvetNoiseDecorrelator(inL: Double, inR: Double, dynFdnAirA: Double) {
        vndDirty = true
        vndAirLpL += dynFdnAirA * (inL - vndAirLpL)
        vndAirLpR += dynFdnAirA * (inR - vndAirLpR)
        if (vndAirLpL > -1e-20 && vndAirLpL < 1e-20) vndAirLpL = 0.0
        if (vndAirLpR > -1e-20 && vndAirLpR < 1e-20) vndAirLpR = 0.0
        val w = vndW
        val m = vndMask
        val bL = vndBufL
        val bR = vndBufR
        bL[w] = vndAirLpL.toFloat()
        bR[w] = vndAirLpR.toFloat()
        val tL = vndTapL; val gL = vndGainL
        val tR = vndTapR; val gR = vndGainR
        var sL0 = 0.0; var sL1 = 0.0; var sR0 = 0.0; var sR1 = 0.0
        var i = 0
        while (i < 32) {
            sL0 += gL[i] * bL[(w - tL[i]) and m] + gL[i + 1] * bL[(w - tL[i + 1]) and m]
            sL1 += gL[i + 2] * bL[(w - tL[i + 2]) and m] + gL[i + 3] * bL[(w - tL[i + 3]) and m]
            sR0 += gR[i] * bR[(w - tR[i]) and m] + gR[i + 1] * bR[(w - tR[i + 1]) and m]
            sR1 += gR[i + 2] * bR[(w - tR[i + 2]) and m] + gR[i + 3] * bR[(w - tR[i + 3]) and m]
            i += 4
        }
        vndW = (w + 1) and m
        vndOutL = sL0 + sL1
        vndOutR = sR0 + sR1
    }

    private fun clearVelvetNoiseStateIfDirty() {
        if (vndDirty) {
            vndBufL.fill(0f); vndBufR.fill(0f); vndW = 0
            fdnSpecPreBufL.fill(0f); fdnSpecPreBufR.fill(0f)
            vndAirLpL = 0.0; vndAirLpR = 0.0
            vndOutL = 0.0; vndOutR = 0.0
            vndDirty = false
        }
    }

    /**
     * Reuses the already-measured Room Auto-EQ bands to compute a per-frequency Tikhonov regularization
     * profile `beta_room(f)` for the Wiener-Hopf Stereo-Dipole XTC solver:
     * - 0.00e+0 bit-exact bypass when uncalibrated or [roomEqEnabled] is false.
     * - Smoothly relaxes XTC gain strictly at measured early-reflection comb notches or strong L/R wall asymmetry.
     */
    fun configureRoomXtcRegularization(
        roomEqEnabled: Boolean,
        leftBandsDb: List<Float>,
        rightBandsDb: List<Float>,
    ) {
        if (roomXtcCacheValid && roomEqEnabled == lastRoomXtcEnabled &&
            leftBandsDb === lastRoomXtcLeftRef && rightBandsDb === lastRoomXtcRightRef
        ) {
            return
        }
        val cnt = if (leftBandsDb.size == 9) 9 else if (leftBandsDb.size == 5) 5 else 0
        if (!roomEqEnabled || cnt == 0) {
            if (sdRoomRegActive) {
                sdRoomRegBands.fill(0.0)
                sdRoomRegActive = false
                sdRoomRegVersion++
            }
            lastRoomXtcEnabled = roomEqEnabled
            lastRoomXtcLeftRef = leftBandsDb
            lastRoomXtcRightRef = rightBandsDb
            roomXtcCacheValid = true
            return
        }
        val useR = if (rightBandsDb.size == cnt) rightBandsDb else leftBandsDb
        var changed = (cnt != sdRoomBandCount)
        var anyActive = false
        for (i in 0 until cnt) {
            val l = leftBandsDb[i].toDouble().let { if (it.isFinite()) it.coerceIn(-4.0, 4.0) else 0.0 }
            val r = useR[i].toDouble().let { if (it.isFinite()) it.coerceIn(-4.0, 4.0) else 0.0 }
            val magDb = 0.5 * (abs(l) + abs(r))
            val asymDb = abs(l - r)
            val magNorm = ((magDb - 1.0) / 3.0).coerceIn(0.0, 1.0)
            val asymNorm = ((asymDb - 0.6) / 2.4).coerceIn(0.0, 1.0)
            val anom = 0.65 * magNorm + 0.35 * asymNorm
            val reg = 0.085 * anom * anom
            if (reg > 1e-5) anyActive = true
            if (abs(reg - sdRoomRegBands[i]) > 1e-4) changed = true
            sdRoomRegBands[i] = reg
        }
        for (i in cnt until 9) {
            if (sdRoomRegBands[i] != 0.0) changed = true
            sdRoomRegBands[i] = 0.0
        }
        sdRoomBandCount = cnt
        if (anyActive != sdRoomRegActive) changed = true
        sdRoomRegActive = anyActive
        if (changed) sdRoomRegVersion++
        lastRoomXtcEnabled = roomEqEnabled
        lastRoomXtcLeftRef = leftBandsDb
        lastRoomXtcRightRef = rightBandsDb
        roomXtcCacheValid = true
    }

    private fun evalRoomRegAtHz(
        fHz: Double,
        roomRegActive: Boolean,
        roomBandCount: Int,
        roomRegBands: DoubleArray,
    ): Double {
        if (!roomRegActive || fHz < 120.0 || fHz > 4200.0) return 0.0
        val freqs = if (roomBandCount == 9) sdRoomFreqs9 else sdRoomFreqs5
        val last = roomBandCount - 1
        if (fHz <= freqs[0]) return roomRegBands[0]
        if (fHz >= freqs[last]) return roomRegBands[last]
        var idx = 0
        while (idx < last - 1 && fHz > freqs[idx + 1]) idx++
        val f0 = freqs[idx]
        val f1 = freqs[idx + 1]
        val t = (ln(fHz / f0) / ln(f1 / f0)).coerceIn(0.0, 1.0)
        return roomRegBands[idx] * (1.0 - t) + roomRegBands[idx + 1] * t
    }

    /**
     * Bond #2: Builds causal minimum-phase regularized 2x2 FIR XTC delta taps (`H_inv - I`)
     * with Woodworth low-frequency diffraction and comb-frequency Tikhonov damping. Zero allocations.
     */
    fun rebuildXtcFir2x2(tauL: Double, tauR: Double, gL: Double, gR: Double, shadowFcHz: Double) {
        rebuildXtcFir2x2(tauL, tauR, gL, gR, gL, gR, shadowFcHz)
    }

    /**
     * Bond #2: Builds causal minimum-phase regularized 2x2 FIR XTC delta taps (`H_inv - I`)
     * with Woodworth low-frequency diffraction, spherical head-shadow frequency blending
     * (symmetric < 550 Hz, asymmetric > 1.4 kHz), and comb-frequency Tikhonov damping. Zero allocations.
     */
    fun rebuildXtcFir2x2(
        tauL: Double,
        tauR: Double,
        gLoL: Double,
        gLoR: Double,
        gHiL: Double,
        gHiR: Double,
        shadowFcHz: Double,
    ) {
        val fs = sampleRateHz
        val m = 128
        val halfM = 64
        val kTaps = xtcFirK
        val tauAvg = 0.5 * (tauL + tauR)
        val fComb = 1.0 / max(1e-5, tauL + tauR)
        val twoPi = 2.0 * PI
        val invFc = 1.0 / max(400.0, shadowFcHz)
        for (k in 0..halfM) {
            val f = k.toDouble() * fs / m
            val wh = f / 250.0
            val hpDen = 1.0 + wh * wh
            val hpRe = (wh * wh) / hpDen
            val hpIm = wh / hpDen
            val wl = f * invFc
            val lpDen = 1.0 + wl * wl
            val lpRe = 1.0 / lpDen
            val lpIm = -wl / lpDen
            val hbRe = hpRe * lpRe - hpIm * lpIm
            val hbIm = hpRe * lpIm + hpIm * lpRe
            val wood = 1.0 + 0.12 * (1.0 - smoothStep(450.0, 1400.0, f))
            val phL = -twoPi * f * tauL * wood
            val phR = -twoPi * f * tauR * wood
            val df = (f - fComb) / (0.30 * fComb)
            val rho = 0.78 * (1.0 - 0.18 * exp(-0.5 * df * df))
            val cL = cos(phL); val sL = sin(phL)
            val cR = cos(phR); val sR = sin(phR)
            val kLRe = rho * gHiL * (hbRe * cL - hbIm * sL)
            val kLIm = rho * gHiL * (hbRe * sL + hbIm * cL)
            val kRRe = rho * gHiR * (hbRe * cR - hbIm * sR)
            val kRIm = rho * gHiR * (hbRe * sR + hbIm * cR)
            val pRe = kLRe * kRRe - kLIm * kRIm
            val pIm = kLRe * kRIm + kLIm * kRRe
            val dRe = 1.0 - pRe
            val dIm = -pIm
            val mag2 = dRe * dRe + dIm * dIm + 1e-12
            val iRe = dRe / mag2
            val iIm = -dIm / mag2
            xtcFirReD[k] = pRe * iRe - pIm * iIm
            xtcFirImD[k] = pRe * iIm + pIm * iRe
            xtcFirReL[k] = -(kLRe * iRe - kLIm * iIm)
            xtcFirImL[k] = -(kLRe * iIm + kLIm * iRe)
            xtcFirReR[k] = -(kRRe * iRe - kRIm * iIm)
            xtcFirImR[k] = -(kRRe * iIm + kRIm * iRe)
        }
        val invM = 1.0 / m
        val taperStart = kTaps - 6
        for (n in 0 until kTaps) {
            val nyq = if ((n and 1) == 0) 1.0 else -1.0
            var sD = xtcFirReD[0] + nyq * xtcFirReD[halfM]
            var sL = xtcFirReL[0] + nyq * xtcFirReL[halfM]
            var sR = xtcFirReR[0] + nyq * xtcFirReR[halfM]
            val wBase = twoPi * n * invM
            for (k in 1 until halfM) {
                val ang = wBase * k
                val c = cos(ang); val s = sin(ang)
                sD += 2.0 * (xtcFirReD[k] * c - xtcFirImD[k] * s)
                sL += 2.0 * (xtcFirReL[k] * c - xtcFirImL[k] * s)
                sR += 2.0 * (xtcFirReR[k] * c - xtcFirImR[k] * s)
            }
            val win = if (n < taperStart) 1.0 else 0.5 + 0.5 * cos(PI * (n - taperStart) / 6.0)
            val sc = invM * win
            xtcFirDiag[n] = (sD * sc).toFloat()
            xtcFirCrossL[n] = (sL * sc).toFloat()
            xtcFirCrossR[n] = (sR * sc).toFloat()
        }
        xtcFirTauL = tauL
        xtcFirTauR = tauR
        xtcFirGL = gLoL
        xtcFirGR = gLoR
        xtcFirGHiL = gHiL
        xtcFirFc = shadowFcHz
    }

    /**
     * Exact causal Wiener-Hopf Stereo-Dipole 2x2 FIR (Kirkeby-Nelson + constant-energy coloration control)
     * solved via Levinson-Durbin (`64` taps <=50 kHz, `128` taps >50 kHz; zero allocations in render loop).
     * Exact acoustic parity with WebView `_buildXtcStereoDipole`, plus Tab S8 Ultra side-firing baffle diffraction
     * and live-head-tracked off-axis regularization tightening when `liveTracked = true`.
     * Direct calls (prepare() / unit tests) write straight to [sdHL]/[sdHR] deterministically.
     */
    internal fun rebuildXtcStereoDipole(
        d: Double,
        hx: Double,
        spkHalf: Double,
        calOffS: Double,
        isLand: Boolean,
        s8uCal: Boolean,
        liveTracked: Boolean = false,
    ) {
        sdSym = computeStereoDipoleInto(
            fs = sampleRateHz,
            kTaps = sdK,
            d = d,
            hx = hx,
            spkHalf = spkHalf,
            calOffS = calOffS,
            isLand = isLand,
            s8uCal = s8uCal,
            liveTracked = liveTracked,
            roomRegActive = sdRoomRegActive,
            roomBandCount = sdRoomBandCount,
            roomRegBands = sdRoomRegBands,
            rAuto = sdReL,
            pCross = sdImL,
            aVec = sdReR,
            aNew = sdImR,
            hTmp = sdHTmp,
            outHL = sdHL,
            outHR = sdHR,
        )
        sdXfadePos = sdXfadeLen
        sdD = d; sdHx = hx; sdSpk = spkHalf; sdCal = calOffS
        sdLand = if (isLand) 1 else 0
        sdS8uCal = if (s8uCal) 1 else 0
        sdLive = if (liveTracked) 1 else 0
        sdRoomVer = sdRoomRegVersion
        sdReqD = sdD; sdReqHx = sdHx; sdReqSpk = sdSpk; sdReqCal = sdCal
        sdReqLand = sdLand; sdReqS8uCal = sdS8uCal; sdReqLive = sdLive; sdReqRoomVer = sdRoomVer
    }

    /**
     * Thread-safe, zero-allocation Wiener-Hopf Stereo-Dipole FIR solver using caller-owned scratch arrays.
     * Returns `true` if symmetric (`outHL == outHR`).
     */
    private fun computeStereoDipoleInto(
        fs: Double,
        kTaps: Int,
        d: Double,
        hx: Double,
        spkHalf: Double,
        calOffS: Double,
        isLand: Boolean,
        s8uCal: Boolean,
        liveTracked: Boolean,
        roomRegActive: Boolean,
        roomBandCount: Int,
        roomRegBands: DoubleArray,
        rAuto: DoubleArray,
        pCross: DoubleArray,
        aVec: DoubleArray,
        aNew: DoubleArray,
        hTmp: DoubleArray,
        outHL: FloatArray,
        outHR: FloatArray,
    ): Boolean {
        val m = 256
        val halfM = 128
        val invM = 1.0 / m
        val c = 343.0
        val a = 0.0875
        val inv2w0 = a / (2.0 * c)
        val twoPi = 2.0 * PI
        val halfPi = 0.5 * PI
        val thMax = 2.6179938779914944 // 150 deg
        val tRef = d / c

        val dx0 = -spkHalf - hx
        val dx1 = spkHalf - hx
        val r0 = hypot(dx0, d)
        val r1 = hypot(dx1, d)
        val az0 = atan2(dx0, d)
        val az1 = atan2(dx1, d)

        fun mkTh(az: Double, rightEar: Boolean): Double {
            var th = abs((if (rightEar) halfPi else -halfPi) - az)
            if (th > PI) th = twoPi - th
            return th
        }
        fun lag(th: Double): Double = if (th < halfPi) -(a / c) * cos(th) else (a / c) * (th - halfPi)

        val th00 = mkTh(az0, false); val th01 = mkTh(az1, false)
        val th10 = mkTh(az0, true); val th11 = mkTh(az1, true)
        val al00 = 1.05 + 0.95 * cos(min(th00, thMax) / thMax * PI); val t00 = r0 / c + lag(th00) - tRef; val g00 = d / r0
        val al01 = 1.05 + 0.95 * cos(min(th01, thMax) / thMax * PI); val t01 = r1 / c + lag(th01) - tRef; val g01 = d / r1
        val al10 = 1.05 + 0.95 * cos(min(th10, thMax) / thMax * PI); val t10 = r0 / c + lag(th10) - tRef; val g10 = d / r0
        val al11 = 1.05 + 0.95 * cos(min(th11, thMax) / thMax * PI); val t11 = r1 / c + lag(th11) - tRef; val g11 = d / r1

        val effCalOffS = calOffS + if (s8uCal) (if (isLand) 15e-6 else 11e-6) else 0.0
        val dtL = (t01 - t00) + effCalOffS
        val dtR = (t10 - t11) + effCalOffS
        val causalL = smoothStep(-5e-6, 25e-6, dtL)
        val causalR = smoothStep(-5e-6, 25e-6, dtR)
        val calOffL = effCalOffS + max(0.0, 15e-6 - dtL)
        val calOffR = effCalOffS + max(0.0, 15e-6 - dtR)

        val fHiS = if (isLand) 1465.0 else 1280.0
        val fHiE = if (isLand) 2000.0 else 1900.0
        val regLo = if (isLand) 0.125 else 0.085
        val isSym = abs(hx) < 1e-4
        val trackTight = liveTracked && !isSym
        val regTrackScale = if (trackTight) 0.72 else 1.0
        val sepTrackBoost = if (trackTight) 1.12 else 1.0

        val cosT = SD_COS_T
        val sinT = SD_SIN_T

        fun solveChan(
            alD: Double,
            gD: Double,
            tD: Double,
            alX: Double,
            gX: Double,
            tX: Double,
            azX: Double,
            calO: Double,
            caus: Double,
            outH: FloatArray,
        ) {
            for (n in 0 until kTaps) {
                rAuto[n] = 0.0
                pCross[n] = 0.0
            }
            val sinAzX2 = sin(azX).let { it * it }
            val useSideBaffle = s8uCal && trackTight
            for (k in 0..halfM) {
                val mult = if (k == 0 || k == halfM) 1.0 else 2.0
                val f = k.toDouble() * fs * invM
                val w = twoPi * f
                val x = w * inv2w0
                val x2 = x * x
                val invDd = 1.0 / (1.0 + x2)
                val hrD = (1.0 + alD * x2) * invDd
                val hiD = (alD * x - x) * invDd
                val csD = cos(w * tD)
                val snD = -sin(w * tD)
                val hDr = gD * (hrD * csD - hiD * snD)
                val hDi = gD * (hrD * snD + hiD * csD)

                val baffleShadow = if (useSideBaffle) {
                    1.0 - 0.10 * sinAzX2 * smoothStep(850.0, 2100.0, f)
                } else {
                    1.0
                }
                val hrX = (1.0 + alX * x2) * invDd
                val hiX = (alX * x - x) * invDd
                val csX = cos(w * (tX + calO))
                val snX = -sin(w * (tX + calO))
                val hXr = gX * baffleShadow * (hrX * csX - hiX * snX)
                val hXi = gX * baffleShadow * (hrX * snX + hiX * csX)

                val q = hDr * hDr + hDi * hDi + 1e-18
                val rRe = (hXr * hDr + hXi * hDi) / q
                val rIm = (hXi * hDr - hXr * hDi) / q
                val aRe = 0.5 * (1.0 - rRe)
                val aIm = -0.5 * rIm
                val a2 = aRe * aRe + aIm * aIm

                val wLoIn = smoothStep(245.0, 390.0, f)
                val wHiOut = smoothStep(fHiS, fHiE, f)
                val wSep = caus * wLoIn * (1.0 - wHiOut) * sepTrackBoost
                val roomReg = if (roomRegActive) {
                    evalRoomRegAtHz(f, roomRegActive, roomBandCount, roomRegBands) * wLoIn * (1.0 - wHiOut)
                } else {
                    0.0
                }
                val wReg = (0.0020 * wSep + regLo * (1.0 - smoothStep(230.0, 660.0, f))) * regTrackScale +
                    0.24 * (1.0 - wLoIn) + 0.72 * wHiOut + roomReg
                val wCol = 0.009 * wSep + 0.85 * smoothStep(1750.0, 2220.0, f)
                val mAk = mult * ((wSep + wCol) * a2 + wReg)
                val mBr = mult * wSep * (aRe * rRe + aIm * rIm)
                val mBi = mult * wSep * (aRe * rIm - aIm * rRe)

                var idx = 0
                for (n in 0 until kTaps) {
                    val cs = cosT[idx]
                    val sn = sinT[idx]
                    rAuto[n] += mAk * cs
                    pCross[n] += mBr * cs - mBi * sn
                    idx = (idx + k) and 255
                }
            }
            for (n in 0 until kTaps) {
                rAuto[n] *= invM
                pCross[n] *= invM
            }
            var e = if (rAuto[0] > 1e-12) rAuto[0] else 1e-12
            hTmp[0] = pCross[0] / e
            aVec[0] = 1.0
            for (ord in 1 until kTaps) {
                var num = 0.0
                for (j in 0 until ord) num += aVec[j] * rAuto[ord - j]
                val km = (-num / e).coerceIn(-0.999, 0.999)
                aNew[0] = 1.0
                for (j in 1 until ord) aNew[j] = aVec[j] + km * aVec[ord - j]
                aNew[ord] = km
                for (j in 0..ord) aVec[j] = aNew[j]
                e *= (1.0 - km * km)
                if (e < 1e-12) e = 1e-12
                var err = pCross[ord]
                for (j in 0 until ord) err -= hTmp[j] * rAuto[ord - j]
                val hm = err / e
                for (j in 0 until ord) hTmp[j] += hm * aVec[ord - j]
                hTmp[ord] = hm
            }
            for (n in 0 until kTaps) outH[n] = hTmp[n].toFloat()
        }

        solveChan(al00, g00, t00, al01, g01, t01, az1, calOffL, causalL, outHL)
        if (isSym) {
            outHL.copyInto(outHR, 0, 0, kTaps)
        } else {
            solveChan(al11, g11, t11, al10, g10, t10, az0, calOffR, causalR, outHR)
        }
        return isSym
    }

    override fun process(frame: DspFrame) {
        val isNextOrCustom = frame.isNextOrCustom
        val vocGate = frame.vocGateSmooth
        val sideOut = frame.sideOut
        val dlgPriorityMul = frame.dlgPriorityMul
        val mask = reflBufL.size - 1
        val l5 = DspTuning.L5_SideAndSpatial
        val l1b = DspTuning.L1b_Heritage

        // 0. Orthogonal Scene Respiration envelope (0=OFF, 1=NATURAL, 2=SPECTACULAR) + musical depth cue
        respSideEnv += respEnvA * (abs(sideOut) - respSideEnv)
        respMidEnv += respEnvA * (abs(frame.midOut) - respMidEnv)
        val sideRatio = (respSideEnv / (respMidEnv + respSideEnv + 1e-6)).coerceIn(0.0, 1.0)
        val musicDepthOpen = if (isNextOrCustom) {
            max((1.0 - vocGate) * smoothStep(0.04, 0.26, sideRatio), frame.musicPureScore * 0.90)
        } else {
            0.0
        }
        val respMode = if (isNextOrCustom) frame.sceneRespirationMode else 0
        if (respMode > 0) {
            val wideDrive = smoothStep(0.10, 0.42, sideRatio)
            val impactDrive = if (frame.isImpact) 1.0 else smoothStep(1.02, 1.25, frame.impactBoost)
            val calmSpeech = smoothStep(0.35, 0.78, frame.speechProb) * (1.0 - 0.70 * impactDrive)
            val rawTarget = (wideDrive * 0.72 + impactDrive * 0.42 - calmSpeech * 0.75).coerceIn(-0.85, 1.0)
            sceneResp += (if (rawTarget > sceneResp) respAtk else respRel) * (rawTarget - sceneResp)
        } else {
            sceneResp *= 0.995
        }
        frame.sceneRespLive = sceneResp
        val respWidthMul = when (respMode) {
            2 -> (1.0 + 0.36 * sceneResp).coerceIn(0.70, 1.40)
            1 -> (1.0 + 0.20 * sceneResp).coerceIn(0.83, 1.22)
            else -> 1.0
        }
        val respAmbMul = when (respMode) {
            2 -> (1.0 + 0.44 * sceneResp).coerceIn(0.64, 1.48)
            1 -> (1.0 + 0.28 * sceneResp).coerceIn(0.76, 1.30)
            else -> 1.0
        }
        val respXtcMul = when (respMode) {
            2 -> (1.0 + 0.26 * sceneResp).coerceIn(0.76, 1.28)
            1 -> (1.0 + 0.17 * sceneResp).coerceIn(0.84, 1.18)
            else -> 1.0
        }

        // Next 11 Heritage smooth dynamic lifts (strictly NEXT speakers only; 1.0 on V66/CURRENT/CUSTOM/HP)
        val hCrestEase = 1.0 - smoothStep(16.0, 18.5, frame.inCrestDbLive)
        val heritageWidthMul = if (frame.heritageActive) {
            1.0 + l1b.MOTION_WIDTH_LIFT * frame.hMotion * l1b.REL_GAIN_LIN * hCrestEase
        } else {
            1.0
        }
        val heritageRoomMul = if (frame.heritageActive) {
            1.0 + l1b.DEPTH_ROOM_LIFT * frame.hDepth * l1b.REL_GAIN_LIN * hCrestEase
        } else {
            1.0
        }

        // 1. Early reflections buffer write (zero bleed on pure centered mono dialogue; discrete 5.1/7.1 SL/SR/BL/BR feed rear/ER)
        val sidePresent = if (isNextOrCustom) {
            val absSide = abs(sideOut)
            sidePresEnv += (if (absSide > sidePresEnv) sidePresAtk else sidePresRel) * (absSide - sidePresEnv)
            smoothStep(0.0002, 0.0025, sidePresEnv)
        } else {
            smoothStep(0.0002, 0.0025, abs(sideOut))
        }
        val quietGate = if (isNextOrCustom) frame.quietFloorGate else 1.0
        // [LOOP 10] On-Device AI 4-Stem clean routing gates (strictly 0.0 on V66 & CURRENT)
        val l10 = DspTuning.L10_Neural4Stem
        val voicePure = if (isNextOrCustom) frame.stemVoice * (1.0 - 0.70 * frame.stemMusic) * (0.55 * frame.stemVoiceMaskMid + 0.45 * frame.stemVoicePres) else 0.0
        val sfxPure = if (isNextOrCustom) frame.stemSfx * (1.0 - 0.85 * frame.stemVoice) * (1.0 - 0.75 * frame.stemMusic) * (0.55 * frame.stemSfxMaskHi + 0.45 * frame.stemSfxCrack) else 0.0
        val sfxBodyPure = if (isNextOrCustom) frame.stemSfx * (1.0 - 0.85 * frame.stemVoice) * (1.0 - 0.75 * frame.stemMusic) * frame.stemSfxBody else 0.0
        val musicPure = if (isNextOrCustom) {
            frame.stemMusic * (1.0 - 0.85 * frame.stemVoice) * (0.50 * frame.stemMusicMaskFull + 0.25 * frame.stemMusicLoMid + 0.25 * frame.stemMusicHi) *
                smoothStep(0.08, 0.35, frame.stftOrchComplex)
        } else {
            0.0
        }
        val ambPure = if (isNextOrCustom) {
            frame.stemAmb * (1.0 - 0.80 * frame.stemVoice) * (1.0 - 0.75 * frame.stemMusic) * sidePresent * quietGate
        } else {
            0.0
        }
        val sfxEff = if (isNextOrCustom) max(sfxPure, l10.SIMULT_BLEND * frame.stemSfxSimult) else 0.0
        val ambDomeEff = if (isNextOrCustom) {
            max(ambPure * frame.stemAmbMaskDome, l10.SIMULT_BLEND * frame.stemAmbDomeSimult * sidePresent * quietGate)
        } else {
            0.0
        }
        val ambDiffEff = if (isNextOrCustom) {
            max(ambPure * frame.stemAmbMaskDiffuse, 0.55 * l10.SIMULT_BLEND * frame.stemAmbDiffSimult * sidePresent * quietGate)
        } else {
            0.0
        }
        val musicEff = if (isNextOrCustom) {
            max(musicPure, 0.50 * l10.SIMULT_BLEND * frame.stemMusicSimult * smoothStep(0.08, 0.35, frame.stftOrchComplex))
        } else {
            0.0
        }
        val effMusicBloom = max(frame.musicPureScore, 0.85 * musicEff)
        // [BOOST+ Piste 1] Dynamic Stage Bloom: progressively opens Plan 3 diffuse (+13%) & aerial dome (+14%) on rising non-dialogue music climaxes, closes gently on dialogue
        val dlgBloomBlock = vocGate * (1.0 - 0.85 * effMusicBloom)
        val sbTgt = if (isNextOrCustom) {
            smoothStep(0.24, 0.68, effMusicBloom) *
                smoothStep(0.05, 0.38, frame.sceneCrescendo) *
                (1.0 - smoothStep(0.22, 0.55, dlgBloomBlock)) *
                (1.0 - smoothStep(14.5, 17.5, frame.inCrestDbLive)) *
                sidePresent * quietGate
        } else {
            0.0
        }
        val sbAlpha = if (sbTgt > stageBloomSm) stageBloomAtk else if (dlgBloomBlock > 0.25) stageBloomDlgRel else stageBloomRel
        stageBloomSm += sbAlpha * (sbTgt - stageBloomSm)
        frame.stageBloom = if (isNextOrCustom) stageBloomSm else 0.0
        val musicBloomFree = 1.0 + l10.MUSIC_STAGE_BLOOM_BOOST * musicEff
        val stageBloomPlan3Mul = if (isNextOrCustom) (1.0 + l5.STAGE_BLOOM_PLAN3_MAX * stageBloomSm * musicBloomFree) else 1.0
        val stageBloomDomeMul = if (isNextOrCustom) (1.0 + l5.STAGE_BLOOM_DOME_MAX * stageBloomSm * musicBloomFree) else 1.0
        // 1. Directional Early Reflections buffer write & read (extracted helper -> keeps process() well below JIT 7500 B limit)
        val spkNext = isNextOrCustom && !frame.isExternalEffective
        processEarlyReflections(frame, isNextOrCustom, spkNext, sideOut, vocGate, sidePresent, mask)
        val earlyRefL = tmpErL
        val earlyRefR = tmpErR

        // 2. Blauert Rear Wrap + Discrete 5.1/6.1/7.1 Surround Bed (SL/SR/BL/BR)
        var rearSigL: Double
        var rearSigR: Double
        if (frame.rearMixSm > 1e-4) {
            val rRawL = 0.62 * reflBufL[(reflWriteIdx - tapRear1) and mask] -
                0.42 * reflBufL[(reflWriteIdx - tapRear2) and mask]
            val rRawR = 0.62 * reflBufR[(reflWriteIdx - tapRear3) and mask] -
                0.42 * reflBufR[(reflWriteIdx - tapRear4) and mask]
            val activeRearA = if (spkNext) rearShadowLpASpk else rearShadowLpA
            rearShadowLpL += activeRearA * (rRawL - rearShadowLpL)
            rearShadowLpR += activeRearA * (rRawR - rearShadowLpR)
            val rContourL = rearBlauertContour.processL(rearShadowLpL)
            val rContourR = rearBlauertContour.processR(rearShadowLpR)
            val ambRearMul = 1.0 + 0.18 * ambDiffEff
            val rScale = frame.rearMixSm * respAmbMul * stageBloomPlan3Mul * ambRearMul * quietGate * (1.0 - l5.REAR_VOC_DUCK * vocGate) * (1.0 + 0.10 * musicDepthOpen)
            rearSigL = rScale * (0.65 * rearShadowLpL + 0.35 * rContourL)
            rearSigR = rScale * (0.65 * rearShadowLpR + 0.35 * rContourR)
        } else {
            rearShadowLpL *= 0.98
            rearShadowLpR *= 0.98
            rearSigL = 0.0
            rearSigR = 0.0
        }
        if (isNextOrCustom && frame.hasDiscreteMultichannel) {
            val fcDuck = 1.0 - 0.24 * smoothStep(0.01, 0.06, abs(frame.fc))
            val surBedG = (if (frame.isStereoSpace) 0.92 else 0.78) * fcDuck
            rearSigL += surBedG * frame.surL
            rearSigR += surBedG * frame.surR
        }

        // 3. Blauert Overhead Vertical Dome (Plan 4: strictly >4.2 kHz on Next/Custom with vocal pull protection)
        val domeSigL: Double
        val domeSigR: Double
        if (frame.domeMixSm > 1e-4) {
            val dRawL = 0.68 * reflBufL[(reflWriteIdx - tapDome1) and mask] -
                0.32 * reflBufL[(reflWriteIdx - tapDome3) and mask]
            val dRawR = 0.68 * reflBufL[(reflWriteIdx - tapDome2) and mask] -
                0.32 * reflBufL[(reflWriteIdx - tapDome4) and mask]
            val activeDomeA = if (isNextOrCustom) domeHpANext else if (spkNext) domeHpASpk else domeHpA
            domeLpL += activeDomeA * (dRawL - domeLpL)
            domeLpR += activeDomeA * (dRawR - domeLpR)
            val ambDomeMul = 1.0 + l10.AMB_DOME_ROUTE_BOOST * ambDomeEff
            val dScale = frame.domeMixSm * respAmbMul * stageBloomDomeMul * ambDomeMul * quietGate * (1.0 - l5.DOME_VOC_DUCK * vocGate)
            var dHpL = dRawL - domeLpL
            var dHpR = dRawR - domeLpR
            if (isNextOrCustom) {
                domeElevLoL += domeElevLoA * (dHpL - domeElevLoL)
                domeElevLoR += domeElevLoA * (dHpR - domeElevLoR)
                domeElevTopL += domeElevTopA * (dHpL - domeElevTopL)
                domeElevTopR += domeElevTopA * (dHpR - domeElevTopR)
                dHpL += 0.58 * (domeElevTopL - domeElevLoL) - 0.22 * (dHpL - domeElevTopL)
                dHpR += 0.58 * (domeElevTopR - domeElevLoR) - 0.22 * (dHpR - domeElevTopR)
            }
            val trDriveD = ((frame.impactBoost - 1.0) * 2.2).coerceIn(0.0, 1.0)
            val trLockD = if (spkNext) (1.0 - 0.60 * trDriveD) else 1.0
            val cohDiffuseD = if (spkNext) {
                (1.0 - 0.72 * frame.stftCohObj * (1.0 - 0.55 * frame.stemAmb)).coerceIn(0.28, 1.0)
            } else {
                1.0
            }
            domeSigL = dScale * trLockD * cohDiffuseD * dHpL
            domeSigR = dScale * trLockD * cohDiffuseD * dHpR
        } else {
            domeLpL *= 0.98; domeLpR *= 0.98
            domeElevLoL *= 0.96; domeElevLoR *= 0.96
            domeElevTopL *= 0.96; domeElevTopR *= 0.96
            domeSigL = 0.0; domeSigR = 0.0
        }
        reflWriteIdx = (reflWriteIdx + 1) and mask

        // 4. Plan 3 Diffuse Background (8x8 FDN extracted -> separate fdnSigL/R for 2-stage hierarchical Gain-Sharing)
        val arcRoomMul = if (isNextOrCustom) (1.0 + 0.18 * frame.sceneCrescendo - 0.12 * frame.sceneIntimacy) else 1.0
        val effRoomMix = frame.roomMixSm * frame.autoRoomMul * respAmbMul * heritageRoomMul * arcRoomMul * stageBloomPlan3Mul * quietGate
        val fdnFade = frame.fdnCpuFade
        val sfxErMul = 1.0 + l10.SFX_LATERAL_ER_BOOST * (1.0 - 0.60 * smoothStep(0.10, 0.30, frame.stemVoice)) * sfxEff
        var rL: Double
        var rR: Double
        var fdnSigL = 0.0
        var fdnSigR = 0.0
        if (isNextOrCustom && effRoomMix > 1e-4 && fdnFade > 1e-4) {
            processFdn8x8(
                frame = frame,
                spkNext = spkNext,
                sideOut = sideOut,
                vocGate = vocGate,
                dlgPriorityMul = dlgPriorityMul,
                fdnFade = fdnFade,
                musicDepthOpen = musicDepthOpen,
                ambDiffEff = ambDiffEff,
                musicEff = musicEff,
                voicePure = voicePure,
                effMusicBloom = effMusicBloom,
            )
            val fdnWgt = (0.42 + 0.12 * musicDepthOpen) * fdnFade
            val earlyWgt = 1.0 - fdnWgt
            val depthMul = 1.0 + 0.16 * musicDepthOpen
            val roomScale = effRoomMix * dlgPriorityMul * depthMul
            rL = earlyWgt * earlyRefL * sfxErMul * roomScale
            rR = earlyWgt * earlyRefR * sfxErMul * roomScale
            fdnSigL = fdnWgt * tmpFdnL * roomScale
            fdnSigR = fdnWgt * tmpFdnR * roomScale
        } else {
            if (isNextOrCustom) {
                fdnBuf0[fdnW] = 0f; fdnBuf1[fdnW] = 0f; fdnBuf2[fdnW] = 0f; fdnBuf3[fdnW] = 0f
                fdnBuf4[fdnW] = 0f; fdnBuf5[fdnW] = 0f; fdnBuf6[fdnW] = 0f; fdnBuf7[fdnW] = 0f
                fdnLp0 *= 0.96; fdnLp1 *= 0.96; fdnLp2 *= 0.96; fdnLp3 *= 0.96
                fdnLp4 *= 0.96; fdnLp5 *= 0.96; fdnLp6 *= 0.96; fdnLp7 *= 0.96
                fdnDiffX1 *= 0.96; fdnDiffY1 *= 0.96
                clearVelvetNoiseStateIfDirty()
            }
            rL = earlyRefL * sfxErMul * effRoomMix * dlgPriorityMul
            rR = earlyRefR * sfxErMul * effRoomMix * dlgPriorityMul
        }
        fdnW = (fdnW + 1) and fdnMask

        // Ultra-slow 0.035 Hz (+/-3%) organic ambience drift on diffuse stereo field only (0.0 on mono & V66/CURRENT)
        if (isNextOrCustom) {
            val nAmbS = ambDriftSin * ambDriftCosInc + ambDriftCos * ambDriftSinInc
            val nAmbC = ambDriftCos * ambDriftCosInc - ambDriftSin * ambDriftSinInc
            ambDriftSin = nAmbS; ambDriftCos = nAmbC
            if ((++ambDriftRenormCnt and 4095) == 0) {
                val invR = 1.0 / hypot(ambDriftCos, ambDriftSin)
                ambDriftCos *= invR; ambDriftSin *= invR
            }
            val driftAmt = l5.AMB_DRIFT_DEPTH * ambDriftSin * sidePresent
            rL *= (1.0 + driftAmt)
            rR *= (1.0 - driftAmt)
            fdnSigL *= (1.0 + driftAmt)
            fdnSigR *= (1.0 - driftAmt)
        }

        // 4b. Linear figure-ground vocal halo (speakers-only, outside XTC; discrete 5.1/7.1 FC stays pure Plan 1!)
        val haloAllowed = spkNext && effRoomMix > 1e-4 && (!frame.hasDiscreteMultichannel || sidePresent > 1e-4)
        if (haloAllowed) {
            val haloSrc = if (frame.hasDiscreteMultichannel) 0.5 * (frame.frontL + frame.frontR) else frame.midOut
            vocHaloHpState += vocHaloHpA * (haloSrc - vocHaloHpState)
            val hpMid = haloSrc - vocHaloHpState
            vocHaloBuf[vocHaloW] = hpMid.toFloat()
            val hTapL = vocHaloBuf[(vocHaloW - vocHaloTapL) and vocHaloMask].toDouble()
            val hTapR = vocHaloBuf[(vocHaloW - vocHaloTapR) and vocHaloMask].toDouble()
            val hSym = 0.5 * (hTapL + hTapR)
            val rawHaloL = hSym + sidePresent * (hTapL - hSym)
            val rawHaloR = hSym + sidePresent * (-hTapR - hSym)
            vocHaloLpL += vocHaloLpA * (rawHaloL - vocHaloLpL)
            vocHaloLpR += vocHaloLpA * (rawHaloR - vocHaloLpR)
            val roomNorm = effRoomMix.coerceIn(0.0, 1.0)
            val voiceMicroErMul = 1.0 + l10.VOICE_MICRO_ER_BOOST * voicePure
            val vocDryDuck = 1.0 - 0.72 * vocGate
            val haloGain = (l5.VOC_HALO_MIX * 0.55) * (0.25 + 0.75 * vocDryDuck) * voiceMicroErMul * dlgPriorityMul * roomNorm
            val mTapL = vocHaloBuf[(vocHaloW - midEarlyTapL) and vocHaloMask].toDouble()
            val mTapR = vocHaloBuf[(vocHaloW - midEarlyTapR) and vocHaloMask].toDouble()
            midEarlyLpL += midEarlyLpA * ((0.60 * mTapL + 0.40 * mTapR) - midEarlyLpL)
            midEarlyLpR += midEarlyLpA * ((0.40 * mTapL + 0.60 * mTapR) - midEarlyLpR)
            val midEarlyFloor = (l5.MID_EARLY_FLOOR_MIN * 0.50) + (l5.MID_EARLY_FLOOR_MAX - l5.MID_EARLY_FLOOR_MIN) * 0.80 * roomNorm
            val mDirectGain = midEarlyFloor * (0.22 + 0.78 * vocDryDuck) * voiceMicroErMul * sidePresent * (effRoomMix * 1.4).coerceIn(0.0, 0.35)
            rL += haloGain * vocHaloLpL + mDirectGain * midEarlyLpL
            rR += haloGain * vocHaloLpR + mDirectGain * midEarlyLpR
        } else {
            vocHaloBuf[vocHaloW] = 0f
            vocHaloHpState *= 0.98
            vocHaloLpL *= 0.96
            vocHaloLpR *= 0.96
            midEarlyLpL *= 0.96
            midEarlyLpR *= 0.96
        }
        vocHaloW = (vocHaloW + 1) and vocHaloMask

        // 5. Stereo-Dipole 2x2 Woodworth-Kirke XTC (64 taps) on speakers in Aura Next/Custom (fallback to DualBand on tier >= 2)
        processStereoDipoleXtc(frame, sideOut, vocGate, quietGate, respXtcMul, sfxEff, sfxBodyPure)

        // 6. Width, Gentle BS2B Headphone Crossfeed & 3-Profile 64-Tap Short Binaural HRIR Engine
        val arcWidthMul = if (isNextOrCustom) (1.0 + 0.15 * frame.sceneCrescendo - 0.06 * frame.sceneIntimacy) else 1.0
        // [LOOP 10] Stem 3 (Pure Orchestra/Music) -> stereo width 100% free (crest- & voice-guarded)
        val musicWidthMul = if (isNextOrCustom) {
            1.0 + l10.MUSIC_WIDTH_FREE_BOOST * musicPure * (1.0 - smoothStep(14.5, 17.5, frame.inCrestDbLive)) * (1.0 - 0.85 * vocGate)
        } else {
            1.0
        }
        val effWidthGain = frame.widthGainSm * frame.autoWidthMul * respWidthMul * heritageWidthMul * arcWidthMul * musicWidthMul
        val widthKeep = if (effWidthGain < 1.0) effWidthGain else 1.0
        var sideBase = if (isNextOrCustom) {
            (frame.side + (sideOut - frame.sideSpatial)) * widthKeep
        } else {
            sideOut * widthKeep
        }
        val burstBloomScale = if (isNextOrCustom) l5.SIDE_BURST_BLOOM_SCALE else 0.85
        val sideBurstBloom = 1.0 + burstBloomScale * (frame.impactBoost - 1.0).coerceAtLeast(0.0) *
            (1.0 - l5.SIDE_BURST_VOC_DUCK * vocGate)
        val sideExpDelta = processAswMidSideExpander(frame, spkNext, sideOut, sidePresent, vocGate, quietGate, hCrestEase, dlgPriorityMul)
        val extraSide = sideOut * (effWidthGain - 1.0).coerceAtLeast(0.0) * dlgPriorityMul * sideBurstBloom + sideExpDelta

        // Gentle BS2B crossfeed (<700 Hz, -11 dB) on headphones in Stereo or low-immersion mode:
        // operates strictly on Side so centered mono dialogue & 1 kHz transparency stay 0.00 dB untouched
        val bs2bTarget = if (isNextOrCustom && frame.isExternalEffective && (frame.isStereoSpace || frame.immersionNorm < 0.25)) 1.0 else 0.0
        bs2bFadeSm += geomTapAlpha * (bs2bTarget - bs2bFadeSm)
        if (bs2bFadeSm > 1e-4) {
            bs2bLpState += bs2bLpA * (sideBase - bs2bLpState)
            sideBase -= bs2bFadeSm * l5.BS2B_BLEED_LIN * bs2bLpState
        } else {
            bs2bLpState *= 0.98
        }

        var hrtfAddL = 0.0
        var hrtfAddR = 0.0
        if (frame.hrtfXfGainSm > 1e-4) {
            val dryHpL = frame.midOut + sideBase + extraSide
            val dryHpR = frame.midOut - sideBase - extraSide
            hrirBank.process(dryHpL, dryHpR, frame.hrtfIdx)
            val hrirBlend = (frame.hrtfXfGainSm * 3.1).coerceIn(0.0, 1.0)
            val cL = hrtfConcha.processL(dryHpL)
            val cR = hrtfConcha.processR(dryHpR)
            hrtfAddL = hrirBlend * hrirBank.outDeltaL + frame.hrtfConchaMixSm * 0.45 * (cL - 0.35 * cR)
            hrtfAddR = hrirBlend * hrirBank.outDeltaR + frame.hrtfConchaMixSm * 0.45 * (cR - 0.35 * cL)
        } else {
            hrirBank.reset()
        }

        frame.sideBase = sideBase
        frame.extraSide = extraSide
        frame.rL = rL
        frame.rR = rR
        frame.fdnSigL = fdnSigL
        frame.fdnSigR = fdnSigR
        frame.rearSigL = rearSigL
        frame.rearSigR = rearSigR
        frame.domeSigL = domeSigL
        frame.domeSigR = domeSigR
        frame.hrtfAddL = hrtfAddL
        frame.hrtfAddR = hrtfAddR
    }

    /**
     * Chantier 2.2 extracted helper: Directional Early Reflections with live L/R pan tracking,
     * discrete 5.1/7.1 surround routing (zero FC bleed), and damped 2.4 kHz contralateral bounce.
     */
    private fun processEarlyReflections(
        frame: DspFrame,
        isNextOrCustom: Boolean,
        spkNext: Boolean,
        sideOut: Double,
        vocGate: Double,
        sidePresent: Double,
        mask: Int,
    ) {
        val l5 = DspTuning.L5_SideAndSpatial
        val midSeedMul = when {
            isNextOrCustom && frame.hasDiscreteMultichannel -> 0.0
            isNextOrCustom -> (1.0 - 0.92 * vocGate) * 0.08 * sidePresent
            else -> 0.16
        }
        val surFeedL = if (isNextOrCustom && frame.hasDiscreteMultichannel) 0.85 * frame.surL else 0.0
        val surFeedR = if (isNextOrCustom && frame.hasDiscreteMultichannel) 0.85 * frame.surR else 0.0

        if (spkNext) {
            val panSrcL = if (frame.hasDiscreteMultichannel) frame.frontL + 0.7 * frame.surL else frame.sigL
            val panSrcR = if (frame.hasDiscreteMultichannel) frame.frontR + 0.7 * frame.surR else frame.sigR
            val pwrL = panSrcL * panSrcL
            val pwrR = panSrcR * panSrcR
            erPanEnvL += (if (pwrL > erPanEnvL) erPanAtk else erPanRel) * (pwrL - erPanEnvL)
            erPanEnvR += (if (pwrR > erPanEnvR) erPanAtk else erPanRel) * (pwrR - erPanEnvR)
            val panSum = erPanEnvL + erPanEnvR
            val panInst = if (panSum > 1e-10) ((erPanEnvL - erPanEnvR) / panSum).coerceIn(-1.0, 1.0) else 0.0
            val vocErMod = 1.0 - 0.65 * vocGate
            erPanSm += erPanSmA * (panInst * vocErMod - erPanSm)
            val ep = erPanSm
            val invN = 1.0 / sqrt(1.0 + ep * ep)
            val wErL = (1.0 + ep) * invN
            val wErR = (1.0 - ep) * invN
            reflBufL[reflWriteIdx] = (sideOut * 0.80 * wErL + frame.mid * midSeedMul + surFeedL).toFloat()
            reflBufR[reflWriteIdx] = (-sideOut * 0.80 * wErR + frame.mid * midSeedMul + surFeedR).toFloat()
        } else {
            erPanEnvL *= 0.98; erPanEnvR *= 0.98; erPanSm *= 0.98
            reflBufL[reflWriteIdx] = (sideOut * 0.80 + frame.mid * midSeedMul + surFeedL).toFloat()
            reflBufR[reflWriteIdx] = (-sideOut * 0.80 + frame.mid * midSeedMul + surFeedR).toFloat()
        }

        val erDepthTgt = if (isNextOrCustom) {
            (1.0 + l5.ER_SCENE_DEPTH_SPAN * (frame.sceneCrescendo - frame.sceneIntimacy)).coerceIn(0.90, 1.10)
        } else {
            1.0
        }
        erDepthModSm += erArcAlpha * (erDepthTgt - erDepthModSm)
        val maxErTapD = (reflBufL.size - 8).toDouble()
        curTapL1 += geomTapAlpha * ((tapL1 * erDepthModSm).coerceIn(16.0, maxErTapD) - curTapL1)
        curTapL2 += geomTapAlpha * ((tapL2 * erDepthModSm).coerceIn(32.0, maxErTapD) - curTapL2)
        curTapL3 += geomTapAlpha * ((tapL3 * erDepthModSm).coerceIn(64.0, maxErTapD) - curTapL3)
        curTapR1 += geomTapAlpha * ((tapR1 * erDepthModSm).coerceIn(16.0, maxErTapD) - curTapR1)
        curTapR2 += geomTapAlpha * ((tapR2 * erDepthModSm).coerceIn(32.0, maxErTapD) - curTapR2)
        curTapR3 += geomTapAlpha * ((tapR3 * erDepthModSm).coerceIn(64.0, maxErTapD) - curTapR3)
        curLegacyTapL1 += geomTapAlpha * (legacyTapL1 - curLegacyTapL1)
        curLegacyTapL2 += geomTapAlpha * (legacyTapL2 - curLegacyTapL2)
        curLegacyTapL3 += geomTapAlpha * (legacyTapL3 - curLegacyTapL3)
        curLegacyTapR1 += geomTapAlpha * (legacyTapR1 - curLegacyTapR1)
        curLegacyTapR2 += geomTapAlpha * (legacyTapR2 - curLegacyTapR2)
        curLegacyTapR3 += geomTapAlpha * (legacyTapR3 - curLegacyTapR3)

        val rawEarlyL: Double
        val rawEarlyR: Double
        if (spkNext) {
            val ipsiL1 = readHermite4(reflBufL, reflWriteIdx, mask, curTapL1)
            val contraL2 = readHermite4(reflBufR, reflWriteIdx, mask, curTapL2)
            val ipsiL3 = readHermite4(reflBufL, reflWriteIdx, mask, curTapL3)
            val ipsiR1 = readHermite4(reflBufR, reflWriteIdx, mask, curTapR1)
            val contraR2 = readHermite4(reflBufL, reflWriteIdx, mask, curTapR2)
            val ipsiR3 = readHermite4(reflBufR, reflWriteIdx, mask, curTapR3)
            erContraLpL += erContraLpA * (contraL2 - erContraLpL)
            erContraLpR += erContraLpA * (contraR2 - erContraLpR)
            rawEarlyL = ipsiL1 * 0.56 + erContraLpL * 0.24 - ipsiL3 * 0.22
            rawEarlyR = ipsiR1 * 0.56 - erContraLpR * 0.24 + ipsiR3 * 0.22
            erAirLpL += erAirLpA * (rawEarlyL - erAirLpL)
            erAirLpR += erAirLpA * (rawEarlyR - erAirLpR)
            tmpErL = sideDiffApL.process(erAirLpL)
            tmpErR = sideDiffApR.process(erAirLpR)
        } else if (isNextOrCustom) {
            erAirLpL *= 0.98; erAirLpR *= 0.98
            erContraLpL *= 0.98; erContraLpR *= 0.98
            tmpErL = readHermite4(reflBufL, reflWriteIdx, mask, curTapL1) * 0.48 +
                readHermite4(reflBufR, reflWriteIdx, mask, curTapL2) * 0.32 -
                readHermite4(reflBufL, reflWriteIdx, mask, curTapL3) * 0.20
            tmpErR = readHermite4(reflBufR, reflWriteIdx, mask, curTapR1) * 0.48 -
                readHermite4(reflBufL, reflWriteIdx, mask, curTapR2) * 0.32 +
                readHermite4(reflBufR, reflWriteIdx, mask, curTapR3) * 0.20
        } else {
            erAirLpL *= 0.98; erAirLpR *= 0.98
            erContraLpL *= 0.98; erContraLpR *= 0.98
            tmpErL = readInterp(reflBufL, mask, curLegacyTapL1) * 0.48 +
                readInterp(reflBufR, mask, curLegacyTapL2) * 0.32 -
                readInterp(reflBufL, mask, curLegacyTapL3) * 0.20
            tmpErR = readInterp(reflBufR, mask, curLegacyTapR1) * 0.48 -
                readInterp(reflBufL, mask, curLegacyTapR2) * 0.32 +
                readInterp(reflBufR, mask, curLegacyTapR3) * 0.20
        }
    }

    /** Extracted 8x8 Sylvester-Hadamard FDN helper (zero allocations; keeps process() compact for JIT). */
    private fun processFdn8x8(
        frame: DspFrame,
        spkNext: Boolean,
        sideOut: Double,
        vocGate: Double,
        dlgPriorityMul: Double,
        fdnFade: Double,
        musicDepthOpen: Double,
        ambDiffEff: Double,
        musicEff: Double,
        voicePure: Double,
        effMusicBloom: Double,
    ) {
        val l5 = DspTuning.L5_SideAndSpatial
        val l10 = DspTuning.L10_Neural4Stem
        val surDiff = if (frame.hasDiscreteMultichannel) 0.38 * (frame.surL - frame.surR) else 0.0
        val trDriveF = ((frame.impactBoost - 1.0) * 2.2).coerceIn(0.0, 1.0)
        val trLockF = if (spkNext) (1.0 - 0.62 * trDriveF) else 1.0
        val cohDiffuseF = if (spkNext) {
            (1.0 - 0.74 * frame.stftCohObj *
                (1.0 - 0.55 * max(frame.musicPureScore, max(frame.stemAmb, frame.stemAmbDiffSimult)))).coerceIn(0.26, 1.0)
        } else {
            1.0
        }
        val dryFdnIn: Double
        val specFdnIn: Double
        var specFdnInL = 0.0
        var specFdnInR = 0.0
        val olaDelay = frame.stftOlaDelaySamples.coerceIn(0, fdnScaleMask)
        if (spkNext && (frame.stemAmbMaskDiffuse > 0.05 || frame.stemAmb > 0.05 || frame.stemMusic > 0.20)) {
            val fdnSpecBlend = (0.92 * smoothStep(0.08, 0.36, max(max(frame.stemAmb, frame.stemAmbDiffSimult), 0.70 * frame.stemMusic * (1.0 - 0.85 * frame.stemVoice)))).coerceIn(0.0, 0.92)
            val soloVoiceAtten = 1.0 - 0.72 * smoothStep(0.32, 0.72, frame.stemVoice * (1.0 - 0.70 * frame.stemMusic))
            val commonScale = soloVoiceAtten * trLockF * cohDiffuseF
            fdnScaleBuf[fdnScaleW] = commonScale.toFloat()
            val delayedScale = if (olaDelay > 0) fdnScaleBuf[(fdnScaleW - olaDelay) and fdnScaleMask].toDouble() else commonScale
            if (frame.hasDiscreteMultichannel) {
                // Discrete surround bed is already 0 ms latency -> stays aligned with sideOut inside fdnPreBuf
                dryFdnIn = ((sideOut + surDiff) * (1.0 - fdnSpecBlend) + surDiff * fdnSpecBlend) * commonScale
                specFdnIn = 0.0
            } else {
                // Align 21.3 ms STFT OLA stemAmbAudio & true stereo L/R DirAC ambience with 22.0 ms fdnPreTap
                dryFdnIn = (sideOut + surDiff) * (1.0 - fdnSpecBlend) * commonScale
                val specScale = fdnSpecBlend * delayedScale
                specFdnIn = frame.stemAmbAudio * specScale
                specFdnInL = frame.stemAmbAudioL * specScale
                specFdnInR = frame.stemAmbAudioR * specScale
            }
        } else {
            val commonScale = trLockF * cohDiffuseF
            fdnScaleBuf[fdnScaleW] = commonScale.toFloat()
            dryFdnIn = (sideOut + surDiff) * commonScale
            specFdnIn = 0.0
        }
        fdnScaleW = (fdnScaleW + 1) and fdnScaleMask
        fdnPreBuf[fdnPreW] = dryFdnIn.toFloat()
        fdnSpecPreBuf[fdnSpecPreW] = specFdnIn.toFloat()
        val useVnd = spkNext && !frame.hasDiscreteMultichannel
        val specResidualTap = (fdnPreTap - olaDelay).coerceIn(0, fdnSpecPreMask)
        val dryPreDelayed = fdnPreBuf[(fdnPreW - fdnPreTap) and fdnPreMask].toDouble()
        val preDelayed = dryPreDelayed +
            fdnSpecPreBuf[(fdnSpecPreW - specResidualTap) and fdnSpecPreMask].toDouble()
        var vndPreL = 0.0
        var vndPreR = 0.0
        if (useVnd) {
            fdnSpecPreBufL[fdnSpecPreW] = specFdnInL.toFloat()
            fdnSpecPreBufR[fdnSpecPreW] = specFdnInR.toFloat()
            val specIdx = (fdnSpecPreW - specResidualTap) and fdnSpecPreMask
            vndPreL = dryPreDelayed + fdnSpecPreBufL[specIdx].toDouble()
            vndPreR = -dryPreDelayed + fdnSpecPreBufR[specIdx].toDouble()
        }
        fdnPreW = (fdnPreW + 1) and fdnPreMask
        fdnSpecPreW = (fdnSpecPreW + 1) and fdnSpecPreMask
        val fdnAirOpen = (0.45 + 0.55 * max(frame.sceneCrescendo, effMusicBloom) -
            0.55 * max(frame.sceneIntimacy, vocGate * (1.0 - effMusicBloom))).coerceIn(0.0, 1.0)
        val dynFdnAirA = fdnAirLpMinA + fdnAirOpen * (fdnAirLpMaxA - fdnAirLpMinA)
        fdnAirLp += dynFdnAirA * (preDelayed - fdnAirLp)
        if (fdnAirLp > -1e-20 && fdnAirLp < 1e-20) fdnAirLp = 0.0
        var diffY = -0.45 * fdnAirLp + fdnDiffX1 + 0.45 * fdnDiffY1
        if (diffY > -1e-20 && diffY < 1e-20) diffY = 0.0
        fdnDiffX1 = fdnAirLp
        fdnDiffY1 = diffY
        if (useVnd) {
            processVelvetNoiseDecorrelator(vndPreL, vndPreR, dynFdnAirA)
        } else {
            clearVelvetNoiseStateIfDirty()
        }

        val nFdnS = fdnModSin * fdnModCosInc + fdnModCos * fdnModSinInc
        val nFdnC = fdnModCos * fdnModCosInc - fdnModSin * fdnModSinInc
        fdnModSin = nFdnS; fdnModCos = nFdnC
        if ((++fdnModRenormCnt and 4095) == 0) {
            val invR = 1.0 / hypot(fdnModCos, fdnModSin)
            fdnModCos *= invR; fdnModSin *= invR
        }
        val modOff = fdnModSin * fdnModDepthSamples

        val d0 = fdnBuf0[(fdnW - fdnD0) and fdnMask].toDouble()
        val d1 = fdnBuf1[(fdnW - fdnD1) and fdnMask].toDouble()
        val d2 = readHermite4(fdnBuf2, fdnW, fdnMask, fdnD2 + modOff)
        val d3 = fdnBuf3[(fdnW - fdnD3) and fdnMask].toDouble()
        val d4 = fdnBuf4[(fdnW - fdnD4) and fdnMask].toDouble()
        val d5 = readHermite4(fdnBuf5, fdnW, fdnMask, fdnD5 - modOff)
        val d6 = fdnBuf6[(fdnW - fdnD6) and fdnMask].toDouble()
        val d7 = fdnBuf7[(fdnW - fdnD7) and fdnMask].toDouble()

        val lpA = frame.fdnPollLp
        fdnLp0 += lpA * (d0 - fdnLp0); fdnLp1 += lpA * (d1 - fdnLp1)
        fdnLp2 += lpA * (d2 - fdnLp2); fdnLp3 += lpA * (d3 - fdnLp3)
        fdnLp4 += lpA * (d4 - fdnLp4); fdnLp5 += lpA * (d5 - fdnLp5)
        fdnLp6 += lpA * (d6 - fdnLp6); fdnLp7 += lpA * (d7 - fdnLp7)
        if (fdnLp0 > -1e-20 && fdnLp0 < 1e-20) fdnLp0 = 0.0
        if (fdnLp1 > -1e-20 && fdnLp1 < 1e-20) fdnLp1 = 0.0
        if (fdnLp2 > -1e-20 && fdnLp2 < 1e-20) fdnLp2 = 0.0
        if (fdnLp3 > -1e-20 && fdnLp3 < 1e-20) fdnLp3 = 0.0
        if (fdnLp4 > -1e-20 && fdnLp4 < 1e-20) fdnLp4 = 0.0
        if (fdnLp5 > -1e-20 && fdnLp5 < 1e-20) fdnLp5 = 0.0
        if (fdnLp6 > -1e-20 && fdnLp6 < 1e-20) fdnLp6 = 0.0
        if (fdnLp7 > -1e-20 && fdnLp7 < 1e-20) fdnLp7 = 0.0

        val a0 = fdnLp0 + fdnLp1; val a1 = fdnLp0 - fdnLp1
        val a2 = fdnLp2 + fdnLp3; val a3 = fdnLp2 - fdnLp3
        val a4 = fdnLp4 + fdnLp5; val a5 = fdnLp4 - fdnLp5
        val a6 = fdnLp6 + fdnLp7; val a7 = fdnLp6 - fdnLp7

        val b0 = a0 + a2; val b1 = a1 + a3; val b2 = a0 - a2; val b3 = a1 - a3
        val b4 = a4 + a6; val b5 = a5 + a7; val b6 = a4 - a6; val b7 = a5 - a7

        val h0 = b0 + b4; val h1 = b1 + b5; val h2 = b2 + b6; val h3 = b3 + b7
        val h4 = b0 - b4; val h5 = b1 - b5; val h6 = b2 - b6; val h7 = b3 - b7

        val nsHallOpen = (musicDepthOpen + 0.65 * ambDiffEff + 0.55 * musicEff).coerceIn(0.0, 1.0) * (1.0 - smoothStep(0.18, 0.55, vocGate))
        val fb = (frame.look.fdnFb * (1.18 + 0.42 * nsHallOpen) + 0.12 * nsHallOpen).coerceAtMost(l5.FDN_FB_CAP) * dlgPriorityMul * fdnFade
        val fb8 = fb * INV_SQRT_8
        fdnBuf0[fdnW] = (0.66 * diffY + h0 * fb8).toFloat()
        fdnBuf1[fdnW] = (0.54 * diffY + h1 * fb8).toFloat()
        fdnBuf2[fdnW] = (-0.54 * diffY + h2 * fb8).toFloat()
        fdnBuf3[fdnW] = (-0.66 * diffY + h3 * fb8).toFloat()
        fdnBuf4[fdnW] = (0.60 * diffY + h4 * fb8).toFloat()
        fdnBuf5[fdnW] = (-0.60 * diffY + h5 * fb8).toFloat()
        fdnBuf6[fdnW] = (0.50 * diffY + h6 * fb8).toFloat()
        fdnBuf7[fdnW] = (-0.50 * diffY + h7 * fb8).toFloat()

        val ambVocSoftGate = 1.0 - 0.52 * smoothStep(0.28, 0.72, max(voicePure, vocGate))
        val ambFdnMul = (1.0 + l10.AMB_FDN_ROUTE_BOOST * ambDiffEff) * ambVocSoftGate
        val fdnDryVocKeep = 1.0 - 0.68 * smoothStep(0.32, 0.72, voicePure)
        val fdnRawL = 0.52 * fdnDryVocKeep * (fdnLp0 + fdnLp2 + fdnLp4 + fdnLp6) * ambFdnMul
        val fdnRawR = 0.52 * fdnDryVocKeep * (fdnLp1 + fdnLp3 + fdnLp5 + fdnLp7) * ambFdnMul
        if (useVnd) {
            val vndShare = (0.35 + 0.35 * smoothStep(0.15, 0.55, max(frame.stemAmb, frame.stemAmbDiffSimult)) +
                0.15 * smoothStep(0.20, 0.55, vocGate) - 0.25 * frame.stageBloom).coerceIn(0.25, 0.72)
            val wVnd = sqrt(vndShare)
            val wFdn = sqrt(1.0 - vndShare)
            val vndScale = 0.95 * ambFdnMul * fdnDryVocKeep
            tmpFdnL = wFdn * fdnRawL + wVnd * vndOutL * vndScale
            tmpFdnR = wFdn * fdnRawR + wVnd * vndOutR * vndScale
        } else {
            tmpFdnL = fdnRawL
            tmpFdnR = fdnRawR
        }
    }

    /**
     * Chantier 2.1: Causal Woodworth-Kirke Stereo-Dipole 2x2 XTC (64 taps) on speakers in Aura Next/Custom.
     * Falls back cleanly to legacy [processDualBandXtc] when qualityTier >= 2 or outside speaker Next/Custom.
     */
    private fun processStereoDipoleXtc(
        frame: DspFrame,
        sideOut: Double,
        vocGate: Double,
        quietGate: Double,
        respXtcMul: Double,
        sfxEff: Double,
        sfxBodyPure: Double,
    ) {
        val useStereoDipole = frame.isNextOrCustom && !frame.isExternalEffective
        if (!useStereoDipole) {
            if (sdActiveDirty) {
                sdBuf.fill(0f); sdW = 0; sdActiveDirty = false
            }
            processDualBandXtc(frame, sideOut, vocGate, quietGate, respXtcMul, sfxEff, sfxBodyPure)
            return
        }

        val l5 = DspTuning.L5_SideAndSpatial
        val l10 = DspTuning.L10_Neural4Stem
        val xtcOffAxisTarget = if (frame.liveHeadActive && (!frame.liveFaceDetected || abs(frame.liveHeadXMeters) > l5.XTC_OFFAXIS_METERS)) {
            0.0
        } else {
            1.0
        }
        xtcOffAxisFade += xtcOffAxisAlpha * (xtcOffAxisTarget - xtcOffAxisFade)
        sdXtcHiFadeSm += geomTapAlpha * (frame.xtcHiCpuFade - sdXtcHiFadeSm)

        val sideForXtc = sideXtcHp.process(sideOut)
        val sfxXtcMul = 1.0 + l10.SFX_XTC_PROJ_BOOST * (1.0 - 0.60 * smoothStep(0.10, 0.30, frame.stemVoice)) * sfxEff
        val effXtcMix = (frame.xtcMixSm * frame.xtcCpuFade * respXtcMul * sfxXtcMul * quietGate).coerceAtMost(l5.XTC_EFF_MIX_CAP)

        val xtcAddL: Double
        val xtcAddR: Double
        if (effXtcMix > 1e-4) {
            sdActiveDirty = true
            // Poll off-audio-thread Stereo-Dipole worker completion only when no 20 ms crossfade is active
            if (sdXfadePos >= sdXfadeLen && (xtcMailboxOut.get() and XTC_DIRTY_BIT) != 0) {
                val claimed = xtcMailboxOut.getAndSet(xtcAudioOutSlot)
                xtcAudioOutSlot = claimed and XTC_SLOT_MASK
                val outSlot = xtcOutSlots[xtcAudioOutSlot]
                if ((claimed and XTC_DIRTY_BIT) != 0 && outSlot.kTaps == sdK && outSlot.resetGen == xtcResetGen.get()) {
                    sdHL.copyInto(sdHLPrev, 0, 0, sdK)
                    sdHR.copyInto(sdHRPrev, 0, 0, sdK)
                    sdPrevSym = sdSym
                    outSlot.hL.copyInto(sdHL, 0, 0, sdK)
                    outSlot.hR.copyInto(sdHR, 0, 0, sdK)
                    sdSym = outSlot.sym
                    sdD = outSlot.d; sdHx = outSlot.hx; sdSpk = outSlot.spk; sdCal = outSlot.calOffS
                    sdLand = outSlot.land; sdS8uCal = outSlot.s8u; sdLive = outSlot.live; sdRoomVer = outSlot.roomVer
                    sdXfadePos = 0
                }
            }

            val d = frame.distMeters.coerceIn(0.30, 1.10)
            val spk = frame.spkHalfMeters.coerceIn(0.065, 0.22)
            val isLand = frame.isLandscape
            val s8uCal = frame.deviceProfile === DeviceProfileSpec.TAB_S8_ULTRA
            val calOffS = frame.xtcCalOffsetSec.coerceIn(-60e-6, 60e-6)
            val hxRaw = frame.headOffsetMeters.coerceIn(-0.20, 0.20)
            val hasExplicitHx = abs(hxRaw) > 1e-4
            // Clamp geometric Stereo-Dipole plant offset to the causal sweet-spot (±6.5 cm) so both ear paths remain causal
            // while spherical head-shadow ILD (xtcIldLo / xtcIldHi) tracks the full ±20 cm head range smoothly.
            val hxEff = if (hasExplicitHx) {
                hxRaw.coerceIn(-0.065, 0.065)
            } else if (abs(frame.xtcTapFL - frame.xtcTapFR) > 0.25 || abs(frame.xtcIldL - frame.xtcIldR) > 0.01) {
                (((frame.xtcTapFL - frame.xtcTapFR) / sampleRateHz) * 343.0 / 0.35).coerceIn(-0.065, 0.065)
            } else {
                0.0
            }
            val landI = if (isLand) 1 else 0
            val s8uI = if (s8uCal) 1 else 0
            val liveTracked = frame.liveHeadActive && frame.liveFaceDetected
            val liveI = if (liveTracked) 1 else 0
            val paramsChanged = sdReqD < 0.0 || abs(d - sdReqD) > 0.005 || abs(hxEff - sdReqHx) > 0.002 ||
                abs(spk - sdReqSpk) > 0.002 || abs(calOffS - sdReqCal) > 2e-6 ||
                landI != sdReqLand || s8uI != sdReqS8uCal || liveI != sdReqLive || sdReqRoomVer != sdRoomRegVersion
            if (paramsChanged) {
                sdReqD = d; sdReqHx = hxEff; sdReqSpk = spk; sdReqCal = calOffS
                sdReqLand = landI; sdReqS8uCal = s8uI; sdReqLive = liveI; sdReqRoomVer = sdRoomRegVersion
                if (xtcWorkerRunning.get() && sdD >= 0.0) {
                    val req = xtcReqSlots[xtcAudioReqSlot]
                    req.fs = sampleRateHz
                    req.kTaps = sdK
                    req.d = d
                    req.hx = hxEff
                    req.spk = spk
                    req.calOffS = calOffS
                    req.isLand = isLand
                    req.s8uCal = s8uCal
                    req.liveTracked = liveTracked
                    req.roomVer = sdRoomRegVersion
                    req.roomActive = sdRoomRegActive
                    req.roomBandCount = sdRoomBandCount
                    req.resetGen = xtcResetGen.get()
                    sdRoomRegBands.copyInto(req.roomBands, 0, 0, 9)
                    val prevIn = xtcMailboxIn.getAndSet(xtcAudioReqSlot or XTC_DIRTY_BIT)
                    xtcAudioReqSlot = prevIn and XTC_SLOT_MASK
                    LockSupport.unpark(xtcWorkerThread)
                } else {
                    val hadPrev = sdD >= 0.0
                    if (hadPrev) {
                        sdHL.copyInto(sdHLPrev, 0, 0, sdK)
                        sdHR.copyInto(sdHRPrev, 0, 0, sdK)
                        sdPrevSym = sdSym
                    }
                    sdSym = computeStereoDipoleInto(
                        fs = sampleRateHz,
                        kTaps = sdK,
                        d = d,
                        hx = hxEff,
                        spkHalf = spk,
                        calOffS = calOffS,
                        isLand = isLand,
                        s8uCal = s8uCal,
                        liveTracked = liveTracked,
                        roomRegActive = sdRoomRegActive,
                        roomBandCount = sdRoomBandCount,
                        roomRegBands = sdRoomRegBands,
                        rAuto = sdReL,
                        pCross = sdImL,
                        aVec = sdReR,
                        aNew = sdImR,
                        hTmp = sdHTmp,
                        outHL = sdHL,
                        outHR = sdHR,
                    )
                    sdD = d; sdHx = hxEff; sdSpk = spk; sdCal = calOffS
                    sdLand = landI; sdS8uCal = s8uI; sdLive = liveI; sdRoomVer = sdRoomRegVersion
                    sdXfadePos = if (hadPrev) 0 else sdXfadeLen
                }
            }

            val sw = sdW
            val sm = sdMask
            val sk = sdK
            val buf = sdBuf
            val fSide = sideForXtc.toFloat()
            buf[sw] = fSide
            buf[sw + sk] = fSide
            val base = sw + sk
            val hL = sdHL
            var convL: Double
            var convR: Double
            if (sdSym) {
                var c0 = 0.0; var c1 = 0.0; var c2 = 0.0; var c3 = 0.0
                var k = 0
                while (k < sk) {
                    val b = base - k
                    c0 += hL[k] * buf[b]
                    c1 += hL[k + 1] * buf[b - 1]
                    c2 += hL[k + 2] * buf[b - 2]
                    c3 += hL[k + 3] * buf[b - 3]
                    k += 4
                }
                convL = (c0 + c1) + (c2 + c3)
                convR = convL
            } else {
                val hR = sdHR
                var cL0 = 0.0; var cL1 = 0.0
                var cR0 = 0.0; var cR1 = 0.0
                var k = 0
                while (k < sk) {
                    val b = base - k
                    val v0 = buf[b].toDouble(); val v1 = buf[b - 1].toDouble()
                    val v2 = buf[b - 2].toDouble(); val v3 = buf[b - 3].toDouble()
                    cL0 += hL[k] * v0 + hL[k + 1] * v1
                    cL1 += hL[k + 2] * v2 + hL[k + 3] * v3
                    cR0 += hR[k] * v0 + hR[k + 1] * v1
                    cR1 += hR[k + 2] * v2 + hR[k + 3] * v3
                    k += 4
                }
                convL = cL0 + cL1
                convR = cR0 + cR1
            }
            if (sdXfadePos < sdXfadeLen) {
                val hLP = sdHLPrev
                var prevL: Double
                var prevR: Double
                if (sdPrevSym) {
                    var p0 = 0.0; var p1 = 0.0; var p2 = 0.0; var p3 = 0.0
                    var k = 0
                    while (k < sk) {
                        val b = base - k
                        p0 += hLP[k] * buf[b]
                        p1 += hLP[k + 1] * buf[b - 1]
                        p2 += hLP[k + 2] * buf[b - 2]
                        p3 += hLP[k + 3] * buf[b - 3]
                        k += 4
                    }
                    prevL = (p0 + p1) + (p2 + p3)
                    prevR = prevL
                } else {
                    val hRP = sdHRPrev
                    var pL0 = 0.0; var pL1 = 0.0
                    var pR0 = 0.0; var pR1 = 0.0
                    var k = 0
                    while (k < sk) {
                        val b = base - k
                        val v0 = buf[b].toDouble(); val v1 = buf[b - 1].toDouble()
                        val v2 = buf[b - 2].toDouble(); val v3 = buf[b - 3].toDouble()
                        pL0 += hLP[k] * v0 + hLP[k + 1] * v1
                        pL1 += hLP[k + 2] * v2 + hLP[k + 3] * v3
                        pR0 += hRP[k] * v0 + hRP[k + 1] * v1
                        pR1 += hRP[k + 2] * v2 + hRP[k + 3] * v3
                        k += 4
                    }
                    prevL = pL0 + pL1
                    prevR = pR0 + pR1
                }
                val xf = sdXfadePos.toDouble() / sdXfadeLen.toDouble()
                convL = prevL + xf * (convL - prevL)
                convR = prevR + xf * (convR - prevR)
                sdXfadePos++
            }
            sdW = (sw + 1) and sm

            val sdVocD = max(vocGate, 0.72 * frame.stemVoice)
            val sdVocScale = 1.0 - l5.XTC_VOC_DUCK * sdVocD
            val musicXtcEase = 1.0 - DspTuning.L9_MusicPure.XTC_HI_EASE * frame.musicPureScore
            val hiFade = sdXtcHiFadeSm * xtcOffAxisFade * musicXtcEase
            val sfxCrackBoost = 1.0 + 0.38 * sfxEff * (0.60 + 0.40 * frame.stemSfxCrack)
            // Bond #1 Hybrid XTC: relax dipole slightly on pure diffuse ambience, focus subtly on coherent lateral SFX
            val pureDiffEase = 1.0 - 0.18 * smoothStep(0.35, 0.65, frame.stemAmb) *
                (1.0 - smoothStep(0.15, 0.30, frame.stftCohObj)) *
                (1.0 - smoothStep(0.05, 0.15, sfxEff))
            val cohSfxLift = 1.0 + 0.08 * smoothStep(0.20, 0.55, sfxEff) * smoothStep(0.35, 0.70, frame.stftCohObj)
            val sdDrive = (effXtcMix * 1.45).coerceAtMost(1.0) * sdVocScale * xtcOffAxisFade *
                (1.0 + 0.14 * sfxBodyPure) * pureDiffEase * cohSfxLift

            // Clean HF ILD presence relay (2.0-5.5 kHz, zero comb dip, tempered gain + DirAC azimuth micro-steering)
            xtcPresHpLp1 += xtcPresHpA * (sideForXtc - xtcPresHpLp1)
            val hp1 = sideForXtc - xtcPresHpLp1
            xtcPresHpLp2 += xtcPresHpA * (hp1 - xtcPresHpLp2)
            val hp2 = hp1 - xtcPresHpLp2
            xtcPresAirLp1 += xtcPresAirA * (hp2 - xtcPresAirLp1)
            xtcPresAirLp2 += xtcPresAirA * (xtcPresAirLp1 - xtcPresAirLp2)
            val hiHeadScale = if (hasExplicitHx) 1.0 + 0.65 * smoothStep(0.03, 0.14, abs(hxRaw)) else 1.0
            val sysCompatHiProjMul = if (frame.systemDspCompat) 0.40 else 1.0
            val hiProj = 1.55 * sysCompatHiProjMul * hiHeadScale * effXtcMix * sfxCrackBoost * sdVocScale * hiFade * pureDiffEase * xtcPresAirLp2
            val azSteer = (frame.stftObjAzimuth * 0.16 * (1.0 - vocGate)).coerceIn(-0.16, 0.16)

            val ildMulL = if (!hasExplicitHx && abs(frame.xtcIldL - frame.xtcIldR) > 0.01) frame.xtcIldL else 1.0
            val ildMulR = if (!hasExplicitHx && abs(frame.xtcIldL - frame.xtcIldR) > 0.01) frame.xtcIldR else 1.0
            val rawXtcL = sdDrive * convL * ildMulL + hiProj * frame.xtcIldHiL * (1.0 + azSteer)
            val rawXtcR = -sdDrive * convR * ildMulR - hiProj * frame.xtcIldHiR * (1.0 - azSteer)
            val xtcPeak = max(abs(rawXtcL), abs(rawXtcR))
            if (xtcPeak > 1e-12) {
                val satScale = (l5.XTC_OUT_SAT_KNEE * tanh(xtcPeak / l5.XTC_OUT_SAT_KNEE)) / xtcPeak
                xtcAddL = rawXtcL * satScale
                xtcAddR = rawXtcR * satScale
            } else {
                xtcAddL = 0.0
                xtcAddR = 0.0
            }
        } else {
            if (sdActiveDirty) {
                sdBuf[sdW] = 0f
                sdBuf[sdW + sdK] = 0f
                sdW = (sdW + 1) and sdMask
            }
            xtcPresHpLp1 *= 0.98; xtcPresHpLp2 *= 0.98
            xtcPresAirLp1 *= 0.98; xtcPresAirLp2 *= 0.98
            xtcAddL = 0.0
            xtcAddR = 0.0
        }
        frame.xtcAddL = xtcAddL
        frame.xtcAddR = xtcAddR
        frame.xtcAdd = 0.5 * (xtcAddL - xtcAddR)
    }

    /**
     * Section 5 extracted helper (keeps [process] well below HotSpot's 8 KB HugeMethodLimit for JIT).
     * Dual-Band Holographic Off-Screen Stereo-Dipole XTC on >200 Hz Side (speakers-only in Aura Next):
     * - Band 1 (200-950 Hz): Woodworth 1.12x diffraction delay (Hermite 4-point) + gentle low-freq ILD
     * - Band 2 (950-6000 Hz): Geometric ITD (Hermite 4-point) + head-shadow + comb-notch + off-axis 400 ms auto-recede
     */
    private fun processDualBandXtc(
        frame: DspFrame,
        sideOut: Double,
        vocGate: Double,
        quietGate: Double,
        respXtcMul: Double,
        sfxEff: Double,
        sfxBodyPure: Double,
    ) {
        val l5 = DspTuning.L5_SideAndSpatial
        val l10 = DspTuning.L10_Neural4Stem
        val xtcOffAxisTarget = if (frame.liveHeadActive && (!frame.liveFaceDetected || abs(frame.liveHeadXMeters) > l5.XTC_OFFAXIS_METERS)) {
            0.0
        } else {
            1.0
        }
        xtcOffAxisFade += xtcOffAxisAlpha * (xtcOffAxisTarget - xtcOffAxisFade)

        val sideForXtc = sideXtcHp.process(sideOut)
        xtcSplitLpState += xtcSplitA * (sideForXtc - xtcSplitLpState)
        val sideLo = xtcSplitLpState
        val sideHi = sideForXtc - sideLo
        // [LOOP 10] Stem 2 (Pure/Simultaneous SFX) -> aggressive off-screen Dual-Band XTC projection (0% voice/orchestra touch)
        val sfxXtcMul = 1.0 + l10.SFX_XTC_PROJ_BOOST * (1.0 - 0.60 * smoothStep(0.10, 0.30, frame.stemVoice)) * sfxEff
        val effXtcMix = (frame.xtcMixSm * frame.xtcCpuFade * respXtcMul * sfxXtcMul * quietGate).coerceAtMost(l5.XTC_EFF_MIX_CAP)
        val xtcAddL: Double
        val xtcAddR: Double
        if (effXtcMix > 1e-4) {
            val vocScale = 1.0 - l5.XTC_VOC_DUCK * vocGate

            // --- Band 1: Low-Mid Diffraction Dipole (200-850 Hz, Woodworth 1.12x ITD + dip recovery) ---
            val tgtTapLoFL = if (frame.xtcTapLoFL > 0.5) frame.xtcTapLoFL else (frame.xtcTapF * 1.12).coerceAtMost((xtcBufSize - 4).toDouble())
            val tgtTapLoFR = if (frame.xtcTapLoFR > 0.5) frame.xtcTapLoFR else (frame.xtcTapF * 1.12).coerceAtMost((xtcBufSize - 4).toDouble())
            if (curXtcTapLoFL < 0.0) {
                curXtcTapLoFL = tgtTapLoFL
                curXtcTapLoFR = tgtTapLoFR
            } else {
                curXtcTapLoFL += geomTapAlpha * (tgtTapLoFL - curXtcTapLoFL)
                curXtcTapLoFR += geomTapAlpha * (tgtTapLoFR - curXtcTapLoFR)
            }
            val dLoL = readHermite4(xtcLoBufL, xtcW, xtcMask, curXtcTapLoFL)
            val dLoR = readHermite4(xtcLoBufR, xtcW, xtcMask, curXtcTapLoFR)
            xtcLoLpL += frame.xtcLoLpA * (dLoL - xtcLoLpL)
            xtcLoLpR += frame.xtcLoLpA * (dLoR - xtcLoLpR)

            val gLo = (effXtcMix * (1.0 + 0.14 * sfxBodyPure) * l5.XTC_LO_GAIN_SCALE).coerceAtMost(l5.XTC_LO_GAIN_CAP) * vocScale
            val satLoL = l5.XTC_BAND_SAT_KNEE * tanh((gLo * frame.xtcIldLoL * xtcLoLpL) / l5.XTC_BAND_SAT_KNEE)
            val satLoR = l5.XTC_BAND_SAT_KNEE * tanh((gLo * frame.xtcIldLoR * xtcLoLpR) / l5.XTC_BAND_SAT_KNEE)
            xtcLoBufL[xtcW] = (sideLo + satLoL).toFloat()
            xtcLoBufR[xtcW] = (-sideLo + satLoR).toFloat()
            xtcLoRecLpState += xtcSplitA * (sideLo - xtcLoRecLpState)
            val loRecover = 0.25 * effXtcMix * vocScale * xtcLoRecLpState
            val bandLoL = satLoL + loRecover * frame.xtcIldLoL
            val bandLoR = satLoR - loRecover * frame.xtcIldLoR

            // --- Band 2: Bond #2 Causal Regularized 2x2 FIR XTC (> 850 Hz, zero-alloc) ---
            val tgtTapFL = if (frame.xtcTapFL > 0.5) frame.xtcTapFL else frame.xtcTapF
            val tgtTapFR = if (frame.xtcTapFR > 0.5) frame.xtcTapFR else frame.xtcTapF
            if (curXtcTapFL < 0.0) {
                curXtcTapFL = tgtTapFL
                curXtcTapFR = tgtTapFR
            } else {
                curXtcTapFL += geomTapAlpha * (tgtTapFL - curXtcTapFL)
                curXtcTapFR += geomTapAlpha * (tgtTapFR - curXtcTapFR)
            }
            val tauL = (curXtcTapFL / sampleRateHz).coerceIn(0.00007, 0.00042)
            val tauR = (curXtcTapFR / sampleRateHz).coerceIn(0.00007, 0.00042)
            val gHiL = (0.82 * frame.xtcIldHiL).coerceIn(0.55, 0.92)
            val gHiR = (0.82 * frame.xtcIldHiR).coerceIn(0.55, 0.92)
            val shadowFc = if (frame.isLandscape) l5.XTC_HI_SHADOW_LANDSCAPE_HZ else l5.XTC_HI_SHADOW_PORTRAIT_HZ
            if (abs(tauL - xtcFirTauL) > 3e-6 || abs(tauR - xtcFirTauR) > 3e-6 ||
                abs(gHiL - xtcFirGL) > 0.015 || abs(shadowFc - xtcFirFc) > 80.0
            ) {
                rebuildXtcFir2x2(tauL, tauR, gHiL, gHiR, shadowFc)
            }

            val fw = xtcFirW
            val fm = xtcFirMask
            val fK = xtcFirK
            xtcFirBufL[fw] = sideHi.toFloat()
            xtcFirBufR[fw] = (-sideHi).toFloat()
            var firL = 0.0
            var firR = 0.0
            for (k in 0 until fK) {
                val idx = (fw - k) and fm
                val xL = xtcFirBufL[idx].toDouble()
                val xR = xtcFirBufR[idx].toDouble()
                firL += xtcFirDiag[k] * xL + xtcFirCrossL[k] * xR
                firR += xtcFirCrossR[k] * xL + xtcFirDiag[k] * xR
            }

            val musicXtcEase = 1.0 - DspTuning.L9_MusicPure.XTC_HI_EASE * frame.musicPureScore
            val hiFade = frame.xtcHiCpuFade * xtcOffAxisFade * musicXtcEase
            val sfxCrackBoost = 1.0 + 0.42 * sfxEff * (0.60 + 0.40 * frame.stemSfxCrack)

            // Zero-phase-centered 2.0-5.5 kHz presence projection (fills f_comb dip, zero 1.4 kHz buildup)
            xtcPresHpLp1 += xtcPresHpA * (sideHi - xtcPresHpLp1)
            val hp1 = sideHi - xtcPresHpLp1
            xtcPresHpLp2 += xtcPresHpA * (hp1 - xtcPresHpLp2)
            val hp2 = hp1 - xtcPresHpLp2
            xtcPresAirLp1 += xtcPresAirA * (hp2 - xtcPresAirLp1)
            xtcPresAirLp2 += xtcPresAirA * (xtcPresAirLp1 - xtcPresAirLp2)
            val hiProj = 1.85 * effXtcMix * sfxCrackBoost * vocScale * hiFade * xtcPresAirLp2
            val xGain = 0.90 * effXtcMix * vocScale * hiFade * sfxCrackBoost
            val bandHiL = xGain * firL + hiProj * frame.xtcIldHiL
            val bandHiR = xGain * firR - hiProj * frame.xtcIldHiR

            val rawXtcL = bandLoL + bandHiL
            val rawXtcR = bandLoR + bandHiR
            val xtcPeak = max(abs(rawXtcL), abs(rawXtcR))
            if (xtcPeak > 1e-12) {
                val satScale = (l5.XTC_OUT_SAT_KNEE * tanh(xtcPeak / l5.XTC_OUT_SAT_KNEE)) / xtcPeak
                xtcAddL = rawXtcL * satScale
                xtcAddR = rawXtcR * satScale
            } else {
                xtcAddL = 0.0
                xtcAddR = 0.0
            }
        } else {
            xtcLoBufL[xtcW] = 0f
            xtcLoBufR[xtcW] = 0f
            xtcLoLpL *= 0.98
            xtcLoLpR *= 0.98
            xtcLoRecLpState *= 0.98
            xtcFirBufL[xtcFirW] = 0f
            xtcFirBufR[xtcFirW] = 0f
            xtcPresHpLp1 *= 0.98
            xtcPresHpLp2 *= 0.98
            xtcPresAirLp1 *= 0.98
            xtcPresAirLp2 *= 0.98
            xtcAddL = 0.0
            xtcAddR = 0.0
        }
        xtcW = (xtcW + 1) and xtcMask
        xtcFirW = (xtcFirW + 1) and xtcFirMask
        frame.xtcAddL = xtcAddL
        frame.xtcAddR = xtcAddR
        frame.xtcAdd = 0.5 * (xtcAddL - xtcAddR)
    }

    /** Gated ASW mid-side expander (380 Hz–1.65 kHz, +1.55 dB) applied strictly downstream on extraSide. */
    private fun processAswMidSideExpander(
        frame: DspFrame,
        spkNext: Boolean,
        sideOut: Double,
        sidePresent: Double,
        vocGate: Double,
        quietGate: Double,
        hCrestEase: Double,
        dlgPriorityMul: Double,
    ): Double {
        val expEligible = spkNext && !frame.isStereoSpace && !frame.heritageActive
        val vocEff = max(vocGate, frame.stemVoice)
        val vocClear = 1.0 - smoothStep(0.18, 0.50, vocEff)
        val expTarget = if (expEligible) sidePresent * vocClear * quietGate * hCrestEase * dlgPriorityMul else 0.0
        val expAlpha = if (expTarget < sideMidExpSm) sideMidExpAtk else sideMidExpRel
        sideMidExpSm += expAlpha * (expTarget - sideMidExpSm)
        if (!expEligible && sideMidExpSm < 1e-6) sideMidExpSm = 0.0
        return if (sideMidExpSm > 1e-5) {
            val shaped = sideExpShelfHi.process(sideExpShelfLo.process(sideOut))
            (shaped - sideOut) * sideMidExpSm
        } else {
            sideExpShelfLo.resetState()
            sideExpShelfHi.resetState()
            0.0
        }
    }

    private fun Int.nextPowerOfTwo(): Int {
        var v = max(1, this - 1)
        v = v or (v shr 1)
        v = v or (v shr 2)
        v = v or (v shr 4)
        v = v or (v shr 8)
        v = v or (v shr 16)
        return v + 1
    }
}
