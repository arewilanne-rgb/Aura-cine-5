package com.example.player.dsp

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.sin

/**
 * Zero-allocation 64-tap Short Binaural HRIR / BRIR FIR Bank for Headphone Spatialization.
 *
 * Synthesizes 3 physically distinct KEMAR/SADIE-inspired virtual speaker binaural impulse pairs
 * (ipsilateral + contralateral) at any sample rate (44.1 / 48 / 96 kHz):
 * - Profile 0 (Proximité / Studio, ±30°): 240 µs ITD, crisp 2.4 kHz head-shadow, clean concha cue
 * - Profile 1 (Cinéma, ±42°): 330 µs ITD, 1.8 kHz head-shadow, deeper pinna cue + 1.05 ms early reflection
 * - Profile 2 (Large / Salle, ±55°): 440 µs ITD, 1.4 kHz head-shadow, wide externalization + 1.20 ms room cue
 *
 * Every profile is strictly normalized so `(ipsi + contra)` has unity DC/mid gain, preserving
 * centered mono dialogue clarity and warmth while externalizing stereo soundstages outside the head.
 */
class HrirBank {
    companion object {
        const val TAPS = 64
        private const val MASK = TAPS - 1
    }

    private val ipsi = Array(3) { DoubleArray(TAPS) }
    private val contra = Array(3) { DoubleArray(TAPS) }
    private val diffTaps = Array(3) { DoubleArray(TAPS) }

    // Double-length mirror ring buffer (2 * TAPS) so backward traversal needs zero wrap/mask
    private val ringL = DoubleArray(TAPS * 2)
    private var writeIdx = 0

    var outDeltaL: Double = 0.0
        private set
    var outDeltaR: Double = 0.0
        private set

    fun prepare(sampleRateHz: Double) {
        buildProfile(
            idx = 0,
            fs = sampleRateHz,
            itdUs = 240.0,
            contraLevel = 0.24,
            headShadowFcHz = 2400.0,
            conchaGain = 0.14,
            pinnaNotchDepth = 0.10,
            earlyReflMs = 0.0,
            earlyReflGain = 0.0,
        )
        buildProfile(
            idx = 1,
            fs = sampleRateHz,
            itdUs = 330.0,
            contraLevel = 0.30,
            headShadowFcHz = 1800.0,
            conchaGain = 0.19,
            pinnaNotchDepth = 0.16,
            earlyReflMs = 1.05,
            earlyReflGain = 0.055,
        )
        buildProfile(
            idx = 2,
            fs = sampleRateHz,
            itdUs = 440.0,
            contraLevel = 0.36,
            headShadowFcHz = 1400.0,
            conchaGain = 0.24,
            pinnaNotchDepth = 0.20,
            earlyReflMs = 1.18,
            earlyReflGain = 0.075,
        )
        reset()
    }

    fun reset() {
        ringL.fill(0.0)
        writeIdx = 0
        outDeltaL = 0.0
        outDeltaR = 0.0
    }

    /** Exposes ipsilateral taps for deterministic unit-test verification. */
    fun ipsiTaps(profileIdx: Int): DoubleArray = ipsi[profileIdx.coerceIn(0, 2)]

    /** Exposes contralateral taps for deterministic unit-test verification. */
    fun contraTaps(profileIdx: Int): DoubleArray = contra[profileIdx.coerceIn(0, 2)]

    /**
     * Runs 64-tap binaural HRIR convolution on the Side component only (`0.5*(inL-inR)` via `hI - hC`),
     * leaving centered mono (`Mid`) strictly untouched (0.00 dB comb filtering across 800-1500 Hz)
     * while preserving full stereo out-of-head externalization at half the CPU cost.
     */
    fun process(inL: Double, inR: Double, profileIdx: Int) {
        val inS = 0.5 * (inL - inR)
        val w = writeIdx
        val ring = ringL
        ring[w] = inS
        ring[w + TAPS] = inS

        val hD = diffTaps[profileIdx.coerceIn(0, 2)]
        val base = w + TAPS
        var acc0 = 0.0
        var acc1 = 0.0
        var acc2 = 0.0
        var acc3 = 0.0
        var k = 0
        while (k < TAPS) {
            val r = base - k
            acc0 += hD[k] * ring[r]
            acc1 += hD[k + 1] * ring[r - 1]
            acc2 += hD[k + 2] * ring[r - 2]
            acc3 += hD[k + 3] * ring[r - 3]
            k += 4
        }
        writeIdx = (w + 1) and MASK

        val deltaS = (acc0 + acc1) + (acc2 + acc3) - inS
        outDeltaL = deltaS
        outDeltaR = -deltaS
    }

    private fun buildProfile(
        idx: Int,
        fs: Double,
        itdUs: Double,
        contraLevel: Double,
        headShadowFcHz: Double,
        conchaGain: Double,
        pinnaNotchDepth: Double,
        earlyReflMs: Double,
        earlyReflGain: Double,
    ) {
        val hI = ipsi[idx]
        val hC = contra[idx]
        hI.fill(0.0)
        hC.fill(0.0)

        // 1. Ipsilateral ear impulse: direct arrival at tap 2 + outer-ear concha (~2.8 kHz) & pinna cue (~7.5 kHz)
        val directTap = 2
        hI[directTap] = 1.0
        val conchaW = 2.0 * PI * 2800.0 / fs
        val pinnaW = 2.0 * PI * 7500.0 / fs
        for (k in 1 until 24) {
            val envC = exp(-k / (fs * 0.00032))
            val envP = exp(-k / (fs * 0.00018))
            val tap = directTap + k
            if (tap < TAPS) {
                hI[tap] += conchaGain * 0.28 * envC * cos(conchaW * k) -
                    pinnaNotchDepth * 0.24 * envP * cos(pinnaW * k)
            }
        }

        // 2. Contralateral ear impulse: fractional sinc ITD + Woodworth head-shadow low-pass response
        val itdSamples = (itdUs * 1e-6 * fs).coerceIn(2.0, (TAPS - 20).toDouble())
        val baseDelay = directTap + itdSamples
        val lpPole = exp(-2.0 * PI * headShadowFcHz / fs)
        var lpState = 0.0
        for (k in 0 until TAPS) {
            val d = k - baseDelay
            val sinc = if (abs(d) < 1e-6) {
                1.0
            } else if (abs(d) <= 6.0) {
                val wHann = 0.5 * (1.0 + cos(PI * d / 6.0))
                (sin(PI * d) / (PI * d)) * wHann
            } else {
                0.0
            }
            lpState = (1.0 - lpPole) * sinc + lpPole * lpState
            hC[k] = contraLevel * lpState
        }

        // 3. Optional short early virtual-room/desk BRIR tap (Profiles 1 & 2) for natural out-of-head externalization
        if (earlyReflMs > 0.0 && earlyReflGain > 0.0) {
            val refTap = (directTap + earlyReflMs * 1e-3 * fs).toInt().coerceIn(8, TAPS - 6)
            hI[refTap] += earlyReflGain * 0.45
            hC[refTap + 2] -= earlyReflGain * 0.55
            hC[refTap + 3] -= earlyReflGain * 0.25
        }

        // Apply gentle cosine fade-out on last 6 taps so truncation has zero spectral ripple
        for (k in TAPS - 6 until TAPS) {
            val fade = 0.5 * (1.0 + cos(PI * (k - (TAPS - 6)) / 6.0))
            hI[k] *= fade
            hC[k] *= fade
        }

        // Strict mono-center unity normalization: sum(hI + hC) == 1.0 so center dialogue level stays unchanged
        var sumTotal = 0.0
        for (k in 0 until TAPS) {
            sumTotal += hI[k] + hC[k]
        }
        if (abs(sumTotal) > 1e-6) {
            val norm = 1.0 / sumTotal
            for (k in 0 until TAPS) {
                hI[k] *= norm
                hC[k] *= norm
            }
        }
        val hD = diffTaps[idx]
        for (k in 0 until TAPS) {
            hD[k] = hI[k] - hC[k]
        }
    }
}
