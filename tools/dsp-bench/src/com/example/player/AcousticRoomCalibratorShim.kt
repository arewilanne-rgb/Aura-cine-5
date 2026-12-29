package com.example.player

/**
 * dsp-bench shim: the real AcousticRoomCalibrator is Android/coroutines-bound and cannot
 * compile on the JVM. Only the EQ-center constants used by dsp.Limiter are needed;
 * keep them verbatim in sync with the real file.
 */
object AcousticRoomCalibrator {
    val ROOM_EQ_CENTERS_HZ: DoubleArray = doubleArrayOf(140.0, 320.0, 750.0, 1800.0, 4200.0)
    val ROOM_EQ_CENTERS_HZ_9: DoubleArray = doubleArrayOf(
        125.0, 220.0, 400.0, 720.0, 1300.0, 2300.0, 4000.0, 6800.0, 10500.0
    )
}
